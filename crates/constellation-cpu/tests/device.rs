//! Device-contract tests for CPU and virtual CPU devices, all executed on
//! the host CPU through the `Device` trait.

use constellation_core::device::helpers::{f32_bytes, f32_bytes_mut};
use constellation_core::op::{Dims, Op, OpKind};
use constellation_core::reference::{self, input_lens, output_len, test_data, tolerance};
use constellation_core::{
    Backend, BackendKind, BufferHandle, Device, DeviceKind, Error, Generation, GraphBuilder,
    Launch, Shape, Submission,
};
use constellation_cpu::{CpuBackend, CpuConfig, CpuDevice, CpuDeviceOptions, VirtualFleet};
use std::sync::Arc;
use std::time::{Duration, Instant};

const LONG: Duration = Duration::from_secs(60);

fn upload(d: &dyn Device, v: &[f32]) -> BufferHandle {
    let b = d.alloc(v.len() as u64 * 4).unwrap();
    d.write(b, 0, f32_bytes(v)).unwrap();
    b
}

fn download(d: &dyn Device, b: BufferHandle, n: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; n];
    d.read(b, 0, f32_bytes_mut(&mut v)).unwrap();
    v
}

fn sub(launches: Vec<Launch>) -> Submission {
    Submission {
        generation: Generation(7),
        launches,
    }
}

fn op_of(kind: OpKind) -> Op {
    match kind {
        OpKind::Fill => Op::Fill { value: 1.5 },
        OpKind::Scale => Op::Scale { alpha: -0.5 },
        OpKind::Saxpy => Op::Saxpy { alpha: 2.0 },
        OpKind::Copy => Op::Copy,
        OpKind::Add => Op::Add,
        OpKind::Mul => Op::Mul,
        OpKind::Relu => Op::Relu,
        OpKind::Matmul => Op::Matmul,
        OpKind::ReduceSum => Op::ReduceSum,
        OpKind::SoftmaxRows => Op::SoftmaxRows,
    }
}

fn dims_of(kind: OpKind) -> Dims {
    match kind {
        OpKind::Matmul => Dims {
            m: 64,
            n: 48,
            k: 512,
        },
        OpKind::SoftmaxRows => Dims {
            m: 128,
            n: 100,
            k: 1,
        },
        OpKind::ReduceSum => Dims {
            m: 1,
            n: 1 << 20,
            k: 1,
        },
        _ => Dims {
            m: 1,
            n: 100_003,
            k: 1,
        },
    }
}

/// Run one launch on `dev` and compare with the oracle.
fn run_and_check(dev: &dyn Device, op: Op, d: Dims) {
    let ins: Vec<Vec<f32>> = input_lens(&op, d)
        .iter()
        .enumerate()
        .map(|(i, &n)| test_data(n, 100 + i as u64))
        .collect();
    let bufs: Vec<BufferHandle> = ins.iter().map(|v| upload(dev, v)).collect();
    let out = dev.alloc(output_len(&op, d) as u64 * 4).unwrap();
    let t = dev
        .submit(sub(vec![Launch {
            op,
            dims: d,
            inputs: bufs.clone(),
            output: out,
        }]))
        .unwrap();
    let c = dev.wait(t, LONG).unwrap();
    assert!(c.is_ok(), "{:?}", c.status);
    assert_eq!(c.generation, Generation(7));
    assert!(c.device_time.is_some());
    let got = download(dev, out, output_len(&op, d));
    let refs: Vec<&[f32]> = ins.iter().map(|v| v.as_slice()).collect();
    let mut want = vec![0.0; output_len(&op, d)];
    reference::execute(&op, d, &refs, &mut want).unwrap();
    let (rtol, atol) = tolerance(&op, d, &refs);
    assert!(
        reference::allclose(&got, &want, rtol, atol),
        "{} on {}: {:?}",
        op.kind().name(),
        dev.info().name,
        reference::first_mismatch(&got, &want, rtol, atol)
    );
    for b in bufs.into_iter().chain([out]) {
        dev.free(b).unwrap();
    }
}

#[test]
fn backend_probe_reports_real_and_virtual_devices() {
    let cfg = CpuConfig::parse("slow:3,6x").unwrap();
    let devs = CpuBackend::with_config(cfg).probe().unwrap();
    assert_eq!(devs.len(), 3);
    let real = devs[0].info();
    assert_eq!(real.backend, BackendKind::Cpu);
    assert_eq!(real.kind, DeviceKind::Cpu);
    assert!(real.caps.async_submit);
    assert!(real.unified_memory);
    assert!(
        real.physical_id.is_none(),
        "CPU devices are never alias-merged"
    );
    assert!(OpKind::ALL.iter().all(|&k| devs[0].supports(k)));
    assert_eq!(devs[1].info().kind, DeviceKind::Virtual);
    assert_eq!(devs[1].info().name, "slow");
    assert_eq!(devs[2].info().name, "vcpu1");
    assert_ne!(devs[1].info().stable_key(), devs[2].info().stable_key());
    assert!(devs[1].info().caps.peak_gflops_hint > devs[2].info().caps.peak_gflops_hint);
    println!(
        "{}",
        CpuBackend::with_config(CpuConfig::parse("2").unwrap()).describe()
    );
}

#[test]
fn empty_configuration_is_unavailable_not_panic() {
    let cfg = CpuConfig {
        real_device: false,
        ..Default::default()
    };
    match CpuBackend::with_config(cfg).probe() {
        Err(Error::Unavailable { backend, .. }) => assert_eq!(backend, BackendKind::Cpu),
        other => panic!("expected Unavailable, got {:?}", other.map(|v| v.len())),
    }
}

#[test]
fn config_parsing() {
    assert!(CpuConfig::parse("").unwrap().virtual_devices.is_empty());
    let c = CpuConfig::parse(" a:2 , 4x ,b:0.5").unwrap();
    let names: Vec<_> = c.virtual_devices.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(names, ["a", "vcpu1", "b"]);
    assert_eq!(c.virtual_devices[2].slowdown, 1.0, "clamped to >= 1");
    assert!(matches!(
        CpuConfig::parse("x:fast"),
        Err(Error::InvalidArgument(_))
    ));
}

#[test]
fn every_op_runs_on_real_and_virtual_devices() {
    let real = CpuDevice::new(CpuDeviceOptions::real(0));
    let virt = CpuDevice::new(CpuDeviceOptions::virtual_device("v", 1.5));
    for kind in OpKind::ALL {
        run_and_check(&real, op_of(kind), dims_of(kind));
        run_and_check(&virt, op_of(kind), dims_of(kind));
    }
    assert_eq!(real.allocated_bytes(), 0);
}

#[test]
fn submit_is_prompt_and_wait_times_out_then_completes() {
    let dev = CpuDevice::new(
        CpuDeviceOptions::virtual_device("lag", 1.0).with_latency(Duration::from_millis(300)),
    );
    let b = dev.alloc(16).unwrap();
    let t0 = Instant::now();
    let t = dev
        .submit(sub(vec![Launch {
            op: Op::Fill { value: 3.0 },
            dims: Dims { m: 1, n: 4, k: 1 },
            inputs: vec![],
            output: b,
        }]))
        .unwrap();
    assert!(t0.elapsed() < Duration::from_millis(100), "submit blocked");
    match dev.wait(t, Duration::from_millis(20)) {
        Err(Error::Timeout { .. }) => {}
        other => panic!("expected timeout, got {other:?}"),
    }
    dev.abandon(t);
    let c = dev.wait(t, LONG).expect("late completion still delivered");
    assert!(c.is_ok());
    assert!(c.host_time >= 0.3);
    assert_eq!(download(&dev, b, 4), vec![3.0; 4]);
    assert!(matches!(
        dev.wait(constellation_core::Ticket(999), LONG),
        Err(Error::InvalidArgument(_))
    ));
}

#[test]
fn virtual_slowdown_and_latency_are_reflected_in_device_time() {
    let d = Dims {
        m: 96,
        n: 96,
        k: 256,
    };
    let time_on = |dev: &CpuDevice| {
        let a = upload(dev, &test_data(96 * 256, 1));
        let b = upload(dev, &test_data(256 * 96, 2));
        let o = dev.alloc(96 * 96 * 4).unwrap();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let l = Launch {
                op: Op::Matmul,
                dims: d,
                inputs: vec![a, b],
                output: o,
            };
            let t = dev.submit(sub(vec![l])).unwrap();
            best = best.min(dev.wait(t, LONG).unwrap().duration());
        }
        best
    };
    let fast = CpuDevice::new(CpuDeviceOptions::virtual_device("x1", 1.0));
    let slow = CpuDevice::new(CpuDeviceOptions::virtual_device("x4", 4.0));
    let lat = CpuDevice::new(
        CpuDeviceOptions::virtual_device("lat", 1.0).with_latency(Duration::from_millis(30)),
    );
    let (tf, ts, tl) = (time_on(&fast), time_on(&slow), time_on(&lat));
    println!("fast {tf:.6}s slow(4x) {ts:.6}s latency(+30ms) {tl:.6}s");
    assert!(ts > 2.5 * tf, "4x device only {:.2}x slower", ts / tf);
    assert!(tl >= 0.030, "latency not applied: {tl}");
}

#[test]
fn virtual_fleet_factory_builds_dissimilar_devices() {
    let fleet = VirtualFleet::new(3)
        .slowdowns(2.0, 3.0)
        .latency(Duration::from_micros(50))
        .threads(2);
    let opts = fleet.options();
    assert_eq!(
        opts.iter().map(|o| o.slowdown).collect::<Vec<_>>(),
        [2.0, 5.0, 8.0]
    );
    let devs = fleet.build();
    assert_eq!(devs.len(), 3);
    for (i, d) in devs.iter().enumerate() {
        assert_eq!(d.info().kind, DeviceKind::Virtual);
        assert_eq!(d.info().name, format!("vcpu{i}"));
        run_and_check(
            d.as_ref(),
            Op::Add,
            Dims {
                m: 1,
                n: 1000,
                k: 1,
            },
        );
    }
}

#[test]
fn memory_limit_reports_out_of_memory() {
    let dev = CpuDevice::new(CpuDeviceOptions::virtual_device("tiny", 1.0).with_memory_limit(1024));
    let a = dev.alloc(1000).unwrap();
    match dev.alloc(100) {
        Err(e @ Error::OutOfMemory { .. }) => assert!(e.is_resource_exhaustion()),
        other => panic!("expected OOM, got {other:?}"),
    }
    dev.free(a).unwrap();
    dev.alloc(1024).unwrap();
    assert_eq!(dev.allocated_bytes(), 1024);
}

#[test]
fn invalid_use_is_an_error_never_a_panic() {
    let dev = CpuDevice::new(CpuDeviceOptions::real(2));
    let b = dev.alloc(8).unwrap();
    assert!(matches!(
        dev.free(BufferHandle(4242)),
        Err(Error::InvalidArgument(_))
    ));
    assert!(dev.write(b, 4, &[0u8; 8]).is_err());
    assert!(dev.read(b, u64::MAX, &mut [0u8; 1]).is_err());
    assert!(dev.read(BufferHandle(4242), 0, &mut [0u8; 1]).is_err());
    // Output too small: the completion fails, the device stays usable.
    let t = dev
        .submit(sub(vec![Launch {
            op: Op::Fill { value: 1.0 },
            dims: Dims { m: 1, n: 100, k: 1 },
            inputs: vec![],
            output: b,
        }]))
        .unwrap();
    assert!(!dev.wait(t, LONG).unwrap().is_ok());
    // Missing inputs.
    let t = dev
        .submit(sub(vec![Launch {
            op: Op::Add,
            dims: Dims { m: 1, n: 2, k: 1 },
            inputs: vec![b],
            output: b,
        }]))
        .unwrap();
    assert!(!dev.wait(t, LONG).unwrap().is_ok());
    run_and_check(&dev, Op::Relu, Dims { m: 1, n: 10, k: 1 });
}

#[test]
fn in_place_and_aliased_inputs_are_correct() {
    let dev = CpuDevice::new(CpuDeviceOptions::real(4));
    let x = test_data(70_000, 5);
    let b = upload(&dev, &x);
    let d = Dims {
        m: 1,
        n: x.len() as u32,
        k: 1,
    };
    // b = b + b (both inputs alias the output), then b = relu(b).
    let launches = vec![
        Launch {
            op: Op::Add,
            dims: d,
            inputs: vec![b, b],
            output: b,
        },
        Launch {
            op: Op::Relu,
            dims: d,
            inputs: vec![b],
            output: b,
        },
    ];
    let t = dev.submit(sub(launches)).unwrap();
    assert!(dev.wait(t, LONG).unwrap().is_ok());
    let want: Vec<f32> = x.iter().map(|v| (v + v).max(0.0)).collect();
    assert_eq!(download(&dev, b, x.len()), want);
}

#[test]
fn queue_is_in_order_and_synchronize_drains() {
    let dev = CpuDevice::new(
        CpuDeviceOptions::virtual_device("q", 1.0).with_latency(Duration::from_millis(5)),
    );
    let b = dev.alloc(4).unwrap();
    let mut tickets = Vec::new();
    for i in 0..20 {
        let l = Launch {
            op: Op::Fill { value: i as f32 },
            dims: Dims { m: 1, n: 1, k: 1 },
            inputs: vec![],
            output: b,
        };
        tickets.push(dev.submit(sub(vec![l])).unwrap());
    }
    dev.synchronize().unwrap();
    assert_eq!(download(&dev, b, 1), vec![19.0]);
    for t in tickets {
        assert!(dev.wait(t, Duration::ZERO).unwrap().is_ok());
    }
}

#[test]
fn concurrent_submitters_and_host_io_do_not_interfere() {
    let dev: Arc<dyn Device> = CpuDevice::new(CpuDeviceOptions::real(0)).arc();
    // A long, slow-ish matmul in flight must not block reads of other buffers.
    let a = upload(dev.as_ref(), &test_data(256 * 512, 1));
    let bm = upload(dev.as_ref(), &test_data(512 * 256, 2));
    let o = dev.alloc(256 * 256 * 4).unwrap();
    let side = upload(dev.as_ref(), &[9.0; 4]);
    let big = dev
        .submit(sub(vec![Launch {
            op: Op::Matmul,
            dims: Dims {
                m: 256,
                n: 256,
                k: 512,
            },
            inputs: vec![a, bm],
            output: o,
        }]))
        .unwrap();
    assert_eq!(download(dev.as_ref(), side, 4), vec![9.0; 4]);
    let handles: Vec<_> = (0..4)
        .map(|i| {
            let dev = Arc::clone(&dev);
            std::thread::spawn(move || {
                for j in 0..10 {
                    let n = 1000 + i * 10 + j;
                    run_and_check(
                        dev.as_ref(),
                        Op::Saxpy { alpha: 0.5 },
                        Dims { m: 1, n, k: 1 },
                    );
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert!(dev.wait(big, LONG).unwrap().is_ok());
}

#[test]
fn cross_device_chain_equals_reference_graph() {
    // x -> matmul(W) on the real CPU, explicit host-staged move, relu + reduce
    // on a throttled virtual device; compare with reference::run_graph.
    let mut g = GraphBuilder::new();
    let x = g.input("x", Shape::matrix(32, 64)).unwrap();
    let w = g.input("w", Shape::matrix(64, 16)).unwrap();
    let h = g.matmul(x, w).unwrap();
    let r = g.relu(h).unwrap();
    let s = g.reduce_sum(r).unwrap();
    g.output(s).unwrap();
    let graph = g.build().unwrap();
    let xv = test_data(32 * 64, 11);
    let wv = test_data(64 * 16, 12);
    let inputs = [(x, xv.clone()), (w, wv.clone())].into_iter().collect();
    let want = reference::run_graph(&graph, &inputs).unwrap();

    let cpu = CpuDevice::new(CpuDeviceOptions::real(0));
    let virt = CpuDevice::new(CpuDeviceOptions::virtual_device("v", 2.0));
    let (xb, wb) = (upload(&cpu, &xv), upload(&cpu, &wv));
    let hb = cpu.alloc(32 * 16 * 4).unwrap();
    let md = Dims {
        m: 32,
        n: 16,
        k: 64,
    };
    let t = cpu
        .submit(sub(vec![Launch {
            op: Op::Matmul,
            dims: md,
            inputs: vec![xb, wb],
            output: hb,
        }]))
        .unwrap();
    assert!(cpu.wait(t, LONG).unwrap().is_ok());
    let staged = download(&cpu, hb, 32 * 16);
    let hv = upload(&virt, &staged);
    let rb = virt.alloc(32 * 16 * 4).unwrap();
    let sb = virt.alloc(4).unwrap();
    let ed = Dims {
        m: 1,
        n: 32 * 16,
        k: 1,
    };
    let t = virt
        .submit(sub(vec![
            Launch {
                op: Op::Relu,
                dims: ed,
                inputs: vec![hv],
                output: rb,
            },
            Launch {
                op: Op::ReduceSum,
                dims: ed,
                inputs: vec![rb],
                output: sb,
            },
        ]))
        .unwrap();
    assert!(virt.wait(t, LONG).unwrap().is_ok());
    let got = download(&virt, sb, 1);
    assert!(
        (got[0] - want[&s][0]).abs() <= 1e-4 * want[&s][0].abs().max(1.0),
        "{got:?} vs {:?}",
        want[&s]
    );
}
