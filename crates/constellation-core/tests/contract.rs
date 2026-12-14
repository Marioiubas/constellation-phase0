//! Contract tests for the frozen core surface (graph IR, reference oracle,
//! net-margin admission rule).

use constellation_core::admission::{AdmissionPolicy, DecisionReason, OffloadCandidate};
use constellation_core::reference::{allclose, run_graph, test_data};
use constellation_core::{GraphBuilder, HostTensors, Prediction, Shape};

#[test]
fn graph_builds_and_reference_runs() {
    let mut g = GraphBuilder::new();
    let a = g.input("a", Shape::matrix(4, 3)).unwrap();
    let b = g.input("b", Shape::matrix(3, 5)).unwrap();
    let c = g.matmul(a, b).unwrap();
    let r = g.relu(c).unwrap();
    let s = g.softmax_rows(r).unwrap();
    let t = g.reduce_sum(s).unwrap();
    g.output(t).unwrap();
    let graph = g.build().unwrap();
    let json = graph.to_json().unwrap();
    let back = constellation_core::Graph::from_json(&json).unwrap();
    assert_eq!(graph, back);
    let mut inputs = HostTensors::new();
    inputs.insert(a, test_data(12, 1));
    inputs.insert(b, test_data(15, 2));
    let out = run_graph(&graph, &inputs).unwrap();
    // softmax rows each sum to 1 -> total = rows
    assert!(allclose(&out[&t], &[4.0], 1e-5, 1e-5));
}

#[test]
fn shape_errors_are_reported() {
    let mut g = GraphBuilder::new();
    let a = g.input("a", Shape::matrix(2, 3)).unwrap();
    let b = g.input("b", Shape::matrix(2, 3)).unwrap();
    assert!(g.matmul(a, b).is_err());
    assert!(g.add(a, b).is_ok());
}

fn p(mean: f64, std: f64) -> Prediction {
    Prediction {
        mean,
        std,
        samples: 10,
    }
}

#[test]
fn net_margin_rule_declines_when_transfer_dominates() {
    let policy = AdmissionPolicy::default();
    // tiny op: saves 5 us, transfer costs 40 us
    let tiny = OffloadCandidate {
        t_saved: p(5e-6, 1e-6),
        t_secondary: p(2e-6, 1e-6),
        t_transfer: p(40e-6, 5e-6),
        t_sync: p(10e-6, 2e-6),
        t_redundant: p(0.0, 0.0),
    };
    let d = policy.evaluate(&tiny, false);
    assert!(!d.admitted);
    assert_eq!(d.reason, DecisionReason::BelowDelta);
    // big win: saves 50 ms
    let big = OffloadCandidate {
        t_saved: p(50e-3, 2e-3),
        t_secondary: p(5e-3, 1e-3),
        t_transfer: p(2e-3, 0.3e-3),
        t_sync: p(20e-6, 5e-6),
        t_redundant: p(0.0, 0.0),
    };
    assert!(policy.evaluate(&big, false).admitted);
}

#[test]
fn hysteresis_never_admits_at_or_below_delta() {
    let policy = AdmissionPolicy::default();
    let edge = OffloadCandidate {
        t_saved: p(policy.delta + policy.enter_margin / 2.0, 0.0),
        ..Default::default()
    };
    assert_eq!(
        policy.evaluate(&edge, false).reason,
        DecisionReason::Hysteresis
    );
    assert!(policy.evaluate(&edge, true).admitted);
    let at = OffloadCandidate {
        t_saved: p(policy.delta, 0.0),
        ..Default::default()
    };
    assert!(!policy.evaluate(&at, true).admitted);
}

// ---- design-review additions -------------------------------------------

use constellation_core::device::{Launch, Submission};
use constellation_core::fault::{FaultMode, FaultSpec, FaultyDevice};
use constellation_core::testing::RefDevice;
use constellation_core::{
    Backend, BackendKind, BackendRegistry, Device, DeviceInfo, DeviceKind, Error, Generation, Op,
    Result as CstResult,
};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

#[test]
fn residual_graph_keeps_only_needed_nodes() {
    let mut g = GraphBuilder::new();
    let a = g.input("a", Shape::vector(8)).unwrap();
    let b = g.input("b", Shape::vector(8)).unwrap();
    let s = g.add(a, b).unwrap(); // n0
    let r = g.relu(s).unwrap(); // n1
    let m = g.mul(r, b).unwrap(); // n2
    g.output(m).unwrap();
    let graph = g.build().unwrap();
    let avail: BTreeSet<_> = [r].into_iter().collect();
    let (res, map) = graph.residual(&avail).unwrap();
    assert_eq!(res.nodes.len(), 1);
    assert_eq!(
        map.original_node(constellation_core::NodeId(0)),
        Some(constellation_core::NodeId(2))
    );
    assert_eq!(res.inputs.len(), 2); // r and b
    let mut inputs = HostTensors::new();
    inputs.insert(a, test_data(8, 1));
    inputs.insert(b, test_data(8, 2));
    let full = run_graph(&graph, &inputs).unwrap();
    let mid = run_graph(
        &{
            let mut gg = graph.clone();
            gg.outputs = vec![r];
            gg
        },
        &inputs,
    )
    .unwrap();
    let mut rin = HostTensors::new();
    rin.insert(map.residual_tensor(r).unwrap(), mid[&r].clone());
    rin.insert(map.residual_tensor(b).unwrap(), inputs[&b].clone());
    let out = run_graph(&res, &rin).unwrap();
    assert_eq!(out[&map.residual_tensor(m).unwrap()], full[&m]);
}

#[test]
fn oversized_tensors_are_rejected() {
    let mut g = GraphBuilder::new();
    assert!(g.input("big", Shape::matrix(1 << 17, 1 << 16)).is_err());
}

fn launch_add(dev: &dyn Device, n: u32) -> (Submission, constellation_core::BufferHandle) {
    let bytes = n as u64 * 4;
    let (x, y, o) = (
        dev.alloc(bytes).unwrap(),
        dev.alloc(bytes).unwrap(),
        dev.alloc(bytes).unwrap(),
    );
    let ones = vec![1.0f32; n as usize];
    let raw = constellation_core::device::helpers::f32_bytes(&ones);
    dev.write(x, 0, raw).unwrap();
    dev.write(y, 0, raw).unwrap();
    let sub = Submission {
        generation: Generation(0),
        launches: vec![Launch {
            op: Op::Add,
            dims: constellation_core::Dims { m: 1, n, k: 1 },
            inputs: vec![x, y],
            output: o,
        }],
    };
    (sub, o)
}

#[test]
fn ref_device_runs_and_times_out() {
    let dev = RefDevice::new("ref", DeviceKind::Cpu, Duration::from_millis(200));
    let (sub, o) = launch_add(&dev, 16);
    let t = dev.submit(sub).unwrap();
    assert!(matches!(
        dev.wait(t, Duration::from_millis(10)),
        Err(Error::Timeout { .. })
    ));
    let c = dev.wait(t, Duration::from_secs(5)).unwrap();
    assert!(c.is_ok());
    let mut out = vec![0.0f32; 16];
    dev.read(
        o,
        0,
        constellation_core::device::helpers::f32_bytes_mut(&mut out),
    )
    .unwrap();
    assert!(out.iter().all(|&v| v == 2.0));
}

#[test]
fn hang_times_out_first_then_yields_stale_completion() {
    let inner = RefDevice::new("ref", DeviceKind::Cpu, Duration::ZERO).arc();
    let faulty = FaultyDevice::wrap_typed(
        inner,
        FaultSpec {
            after_submissions: 0,
            mode: FaultMode::Hang,
        },
    );
    let (sub, _) = launch_add(faulty.as_ref(), 4);
    let t = faulty.submit(sub).unwrap();
    assert!(matches!(
        faulty.wait(t, Duration::from_millis(5)),
        Err(Error::Timeout { .. })
    ));
    let late = faulty.wait(t, Duration::from_secs(5)).unwrap();
    assert_eq!(late.generation, Generation(0));
    let mut guard = constellation_core::GenerationGuard::default();
    guard.quarantine(constellation_core::DeviceId(0));
    assert!(matches!(
        guard.check(constellation_core::DeviceId(0), &late),
        Err(Error::StaleGeneration { .. })
    ));
}

struct AliasBackend(BackendKind, &'static str);
impl Backend for AliasBackend {
    fn kind(&self) -> BackendKind {
        self.0
    }
    fn probe(&self) -> CstResult<Vec<Arc<dyn Device>>> {
        let _ = DeviceInfo::new(self.0, DeviceKind::DiscreteGpu, "gpu", "v", 0);
        let d = AliasDevice::new(self.0, self.1);
        Ok(vec![Arc::new(d)])
    }
}
struct AliasDevice(DeviceInfo, RefDevice);
impl AliasDevice {
    fn new(k: BackendKind, pid: &str) -> AliasDevice {
        let mut i = DeviceInfo::new(k, DeviceKind::DiscreteGpu, "gpu", "v", 0);
        i.physical_id = Some(pid.to_string());
        AliasDevice(i, RefDevice::new("x", DeviceKind::Cpu, Duration::ZERO))
    }
}
impl Device for AliasDevice {
    fn info(&self) -> &DeviceInfo {
        &self.0
    }
    fn alloc(&self, b: u64) -> CstResult<constellation_core::BufferHandle> {
        self.1.alloc(b)
    }
    fn free(&self, b: constellation_core::BufferHandle) -> CstResult<()> {
        self.1.free(b)
    }
    fn write(&self, b: constellation_core::BufferHandle, o: u64, d: &[u8]) -> CstResult<()> {
        self.1.write(b, o, d)
    }
    fn read(&self, b: constellation_core::BufferHandle, o: u64, d: &mut [u8]) -> CstResult<()> {
        self.1.read(b, o, d)
    }
    fn submit(&self, w: Submission) -> CstResult<constellation_core::Ticket> {
        self.1.submit(w)
    }
    fn wait(
        &self,
        t: constellation_core::Ticket,
        d: Duration,
    ) -> CstResult<constellation_core::Completion> {
        self.1.wait(t, d)
    }
    fn synchronize(&self) -> CstResult<()> {
        Ok(())
    }
}

#[test]
fn one_physical_gpu_is_scheduled_once() {
    let reg = BackendRegistry::new()
        .with(Box::new(AliasBackend(
            BackendKind::Vulkan,
            "pci:0000:01:00.0",
        )))
        .with(Box::new(AliasBackend(
            BackendKind::Cuda,
            "pci:0000:01:00.0",
        )))
        .with(Box::new(AliasBackend(
            BackendKind::D3d12,
            "pci:0000:02:00.0",
        )));
    let (slots, status) = reg.probe_all(None);
    assert_eq!(slots.len(), 2);
    assert_eq!(slots[0].device.info().backend, BackendKind::Cuda);
    let vk = status
        .iter()
        .find(|s| s.kind == BackendKind::Vulkan)
        .unwrap();
    assert_eq!(vk.devices, 0);
    assert!(vk.detail.contains("alias of cuda"));
}

#[test]
fn tolerance_scales_with_problem_size() {
    let a = vec![1.0f32; 4096];
    let (_, small) = constellation_core::reference::tolerance(
        &Op::ReduceSum,
        constellation_core::Dims { m: 1, n: 16, k: 1 },
        &[&a[..16]],
    );
    let (_, big) = constellation_core::reference::tolerance(
        &Op::ReduceSum,
        constellation_core::Dims {
            m: 1,
            n: 4096,
            k: 1,
        },
        &[&a],
    );
    assert!(big > small);
}
