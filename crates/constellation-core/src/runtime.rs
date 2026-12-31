//! High-level entry point used by the FFI, Python, CLI and ComputeMesh
//! layers: probe backends, build topology, calibrate, plan, run.
//!
//! Thread safety: a `Runtime` is `Send + Sync` and usable from many threads.
//! Runs are serialized (the executor lock is held for a whole run).
//! GLOBAL LOCK ORDER, never violated: executor -> cost -> scheduler ->
//! topology. Any method needing a later lock while holding none takes it
//! directly; a method needing an earlier lock first releases later ones.

use crate::calibrate::{CalibrationFailure, CalibrationOptions, CalibrationReport};
use crate::clock_state::ClockState;
use crate::cost::{CalibratedCostModel, CostModel, PredictionErrorReport};
use crate::device::{Completion, Device};
use crate::error::{Error, Result};
use crate::executor::{ExecutionResult, Executor, ExecutorConfig, HostTensors};
use crate::graph::Graph;
use crate::registry::{BackendRegistry, BackendStatus, DEFAULT_PREFERENCE, DeviceSlot};
use crate::scheduler::{Plan, ScheduleMode, Scheduler, SchedulerConfig};
use crate::topology::Topology;
use crate::types::{BackendKind, DeviceId, NodeId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, RwLock};
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct RuntimeConfig {
    /// Probe only these backends (all registered when `None`).
    pub only_backends: Option<Vec<BackendKind>>,
    pub scheduler: SchedulerConfig,
    pub executor: ExecutorConfig,
    /// Run quick calibration during `Runtime::new`.
    pub calibrate_on_start: bool,
    /// Machine label for the topology (defaults to the hostname).
    pub host_name: Option<String>,
    /// Alias preference for de-duplicating one physical GPU seen through
    /// several backends (`None` = `registry::DEFAULT_PREFERENCE`).
    #[serde(default)]
    pub backend_preference: Option<Vec<BackendKind>>,
}

/// Per-run overrides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct RunOptions {
    pub mode: Option<ScheduleMode>,
    pub pinned: BTreeMap<NodeId, DeviceId>,
    /// Restrict to these devices.
    pub devices: Option<Vec<DeviceId>>,
    /// Override `ExecutorConfig::timeout` for this run.
    #[serde(default)]
    pub timeout: Option<Duration>,
}

pub struct Runtime {
    devices: Vec<DeviceSlot>,
    status: Vec<BackendStatus>,
    topology: RwLock<Topology>,
    cost: Mutex<Box<dyn CostModel>>,
    scheduler: Mutex<Scheduler>,
    executor: Mutex<Executor>,
    config: RuntimeConfig,
}

fn lock<T: ?Sized>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn hostname() -> String {
    std::env::var("HOSTNAME")
        .ok()
        .or_else(|| {
            std::process::Command::new("hostname")
                .output()
                .ok()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "localhost".into())
}

impl Runtime {
    /// Probe all registered backends. Errors with `NoDevices` if nothing is
    /// usable; unavailable backends are listed in `backend_status`.
    pub fn new(registry: &BackendRegistry, config: RuntimeConfig) -> Result<Runtime> {
        let pref = config
            .backend_preference
            .clone()
            .unwrap_or_else(|| DEFAULT_PREFERENCE.to_vec());
        let (slots, status) = registry.probe_all_with(config.only_backends.as_deref(), &pref);
        let devices = slots.into_iter().map(|s| s.device).collect();
        Runtime::from_devices(devices, status, config)
    }

    /// Build from explicit devices (tests: fault-injected or virtual
    /// devices). Ids are assigned in order.
    pub fn from_devices(
        devices: Vec<Arc<dyn Device>>,
        status: Vec<BackendStatus>,
        config: RuntimeConfig,
    ) -> Result<Runtime> {
        if devices.is_empty() {
            return Err(Error::NoDevices(
                status
                    .iter()
                    .map(|s| format!("{}: {}", s.kind, s.detail))
                    .collect::<Vec<_>>()
                    .join("; "),
            ));
        }
        let slots: Vec<DeviceSlot> = devices
            .into_iter()
            .enumerate()
            .map(|(i, device)| DeviceSlot {
                id: DeviceId(i as u32),
                device,
            })
            .collect();
        let infos: Vec<_> = slots
            .iter()
            .map(|s| (s.id, s.device.info().clone()))
            .collect();
        let host = config.host_name.clone().unwrap_or_else(hostname);
        let topology = Topology::seeded(&host, &infos);
        let mut cost = CalibratedCostModel::new();
        for (id, info) in &infos {
            cost.seed_device(*id, info);
        }
        let rt = Runtime {
            devices: slots,
            status,
            topology: RwLock::new(topology),
            cost: Mutex::new(Box::new(cost)),
            scheduler: Mutex::new(Scheduler::new(config.scheduler.clone())),
            executor: Mutex::new(Executor::new(config.executor.clone())),
            config,
        };
        if rt.config.calibrate_on_start {
            rt.calibrate(&CalibrationOptions::quick())?;
        }
        Ok(rt)
    }

    pub fn devices(&self) -> &[DeviceSlot] {
        &self.devices
    }

    pub fn device(&self, id: DeviceId) -> Option<&DeviceSlot> {
        self.devices.iter().find(|s| s.id == id)
    }

    pub fn backend_status(&self) -> &[BackendStatus] {
        &self.status
    }

    pub fn config(&self) -> &RuntimeConfig {
        &self.config
    }

    /// Snapshot of the current topology (with calibrated links if run).
    pub fn topology(&self) -> Topology {
        self.topology
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Replace the cost model (e.g. a deserialized calibration).
    pub fn set_cost_model(&self, model: Box<dyn CostModel>) {
        *lock(&self.cost) = model;
    }

    pub fn cost_report(&self) -> PredictionErrorReport {
        lock(&self.cost).error_report()
    }

    /// Devices currently quarantined by the executor (blocks while a run
    /// is in progress).
    pub fn quarantined(&self) -> Vec<DeviceId> {
        lock(&self.executor).guard.quarantined()
    }

    /// Lift a device's quarantine (operator action / successful re-probe).
    /// Its generation is NOT rolled back, so late completions from the
    /// failed generation stay stale.
    ///
    /// Memory that earlier work left behind is freed first. If the device
    /// fails at that, it is back in quarantine and its error is returned;
    /// calling again is safe. Another device that fails meanwhile is
    /// quarantined as well, which only [`Runtime::quarantined`] shows.
    pub fn restore(&self, device: DeviceId) -> Result<()> {
        if self.device(device).is_none() {
            return Err(Error::InvalidArgument(format!("unknown device {device}")));
        }
        let mut exec = lock(&self.executor);
        exec.guard.restore(device);
        // Free buffers whose abandoned work has come back since.
        let t = exec.config.drain_timeout;
        let (_, late) = exec.clear_up(t);
        match late.into_iter().find(|(f, _)| f.device == device) {
            Some((_, e)) => Err(e),
            None => Ok(()),
        }
    }

    /// Check a completion against the runtime's own generation guard
    /// (`Err(StaleGeneration)` for results of a retired generation).
    pub fn check_completion(&self, device: DeviceId, c: &Completion) -> Result<()> {
        lock(&self.executor).guard.check(device, c)
    }

    /// Calibrate every non-quarantined device. A device whose calibration
    /// fails is recorded in `report.failures` (and quarantined when the
    /// error is a device fault); the other devices are still calibrated.
    pub fn calibrate(&self, opts: &CalibrationOptions) -> Result<CalibrationReport> {
        let t0 = std::time::Instant::now();
        // executor lock taken and released BEFORE cost/topology (lock order).
        let quarantined = self.quarantined();
        let mut report = CalibrationReport::default();
        let mut faulted = Vec::new();
        {
            let mut cost = lock(&self.cost);
            let mut topo = self.topology.write().unwrap_or_else(|e| e.into_inner());
            for slot in &self.devices {
                if quarantined.contains(&slot.id) {
                    continue;
                }
                match crate::calibrate::calibrate_device(slot, &mut topo, cost.as_mut(), opts) {
                    Ok(c) => report.devices.push(c),
                    Err(e) => {
                        let fault = e.is_device_fault();
                        if fault {
                            faulted.push(slot.id);
                        }
                        report.failures.push(CalibrationFailure {
                            device: slot.id,
                            error: e.to_string(),
                            quarantined: fault,
                        });
                    }
                }
            }
        }
        // cost/topology released: the executor lock may be taken again.
        if !faulted.is_empty() {
            let mut exec = lock(&self.executor);
            for d in faulted {
                exec.guard.quarantine(d);
            }
        }
        report.wall_time = t0.elapsed().as_secs_f64();
        Ok(report)
    }

    fn usable(&self, quarantined: &[DeviceId], restrict: Option<&[DeviceId]>) -> Vec<DeviceId> {
        self.devices
            .iter()
            .map(|s| s.id)
            .filter(|id| !quarantined.contains(id))
            .filter(|id| restrict.is_none_or(|r| r.contains(id)))
            .collect()
    }

    fn plan_inner(
        sched: &mut Scheduler,
        cost: &dyn CostModel,
        topo: &Topology,
        graph: &Graph,
        opts: &RunOptions,
        usable: &[DeviceId],
    ) -> Result<Plan> {
        graph.validate()?;
        if usable.is_empty() {
            return Err(Error::NoDevices(
                "every device is quarantined or excluded".into(),
            ));
        }
        let saved = sched.config.clone();
        if let Some(m) = &opts.mode {
            sched.config.mode = m.clone();
        }
        sched
            .config
            .pinned
            .extend(opts.pinned.iter().map(|(k, v)| (*k, *v)));
        let r = sched.plan(graph, topo, cost, usable);
        sched.config = saved;
        r
    }

    /// Plan without executing.
    pub fn plan(&self, graph: &Graph, opts: &RunOptions) -> Result<Plan> {
        let usable = self.usable(&self.quarantined(), opts.devices.as_deref());
        let cost = lock(&self.cost);
        let mut sched = lock(&self.scheduler);
        let topo = self.topology();
        Self::plan_inner(&mut sched, cost.as_ref(), &topo, graph, opts, &usable)
    }

    /// [`Runtime::plan`] with the cost model's clock state hidden: the
    /// placement a state-blind model would choose (for comparisons).
    pub fn plan_state_blind(&self, graph: &Graph, opts: &RunOptions) -> Result<Plan> {
        let usable = self.usable(&self.quarantined(), opts.devices.as_deref());
        let cost = lock(&self.cost);
        let blind = crate::cost::StateBlind(cost.as_ref());
        let mut sched = lock(&self.scheduler);
        let topo = self.topology();
        Self::plan_inner(&mut sched, &blind, &topo, graph, opts, &usable)
    }

    /// Keep `device` busy for `dur` (see [`crate::calibrate::heat`]) and
    /// account it in the cost model's clock state. Returns the launches.
    pub fn heat(&self, device: DeviceId, dur: Duration) -> Result<u32> {
        let slot = self
            .device(device)
            .ok_or_else(|| Error::InvalidArgument(format!("unknown device {device}")))?;
        let mut cost = lock(&self.cost);
        crate::calibrate::heat_device(slot, cost.as_mut(), dur)
    }

    /// Heat several devices concurrently for `dur` (devices not listed
    /// stay idle) and account the busy time. The cost lock is NOT held while
    /// the devices run.
    pub fn heat_devices(&self, devices: &[DeviceId], dur: Duration) -> Result<()> {
        let slots: Vec<&DeviceSlot> = devices
            .iter()
            .map(|d| {
                self.device(*d)
                    .ok_or_else(|| Error::InvalidArgument(format!("unknown device {d}")))
            })
            .collect::<Result<_>>()?;
        let done = crate::calibrate::heat_concurrently(&slots, dur)?;
        let mut cost = lock(&self.cost);
        for (d, n, busy, end) in done {
            if n > 0 {
                cost.note_busy(d, busy, end);
            }
        }
        Ok(())
    }

    /// Forget admission hysteresis (see [`Scheduler::reset_hysteresis`]).
    pub fn reset_hysteresis(&self) {
        lock(&self.scheduler).reset_hysteresis();
    }

    /// The device's clock state now, per the cost model (None when the
    /// model does not track it).
    pub fn clock_state(&self, device: DeviceId) -> Option<ClockState> {
        let cost = lock(&self.cost);
        let hp = cost.heat_params_of(device);
        cost.device_heat(device, crate::clock_state::now())
            .map(|h| h.state(&hp))
    }

    /// The device's heat integrator now (None when not tracked).
    pub fn device_heat(&self, device: DeviceId) -> Option<crate::clock_state::Heat> {
        lock(&self.cost).device_heat(device, crate::clock_state::now())
    }

    /// Override a device's clock-state integrator parameters.
    pub fn set_heat_params(&self, device: DeviceId, params: crate::clock_state::HeatParams) {
        lock(&self.cost).set_heat_params(device, params);
    }

    /// Compute prediction for one op: in `state`, or state-blind (None).
    pub fn predict_compute(
        &self,
        device: DeviceId,
        op: &crate::op::Op,
        dims: crate::op::Dims,
        state: Option<ClockState>,
    ) -> crate::cost::Prediction {
        let cost = lock(&self.cost);
        match state {
            Some(st) => cost.predict_compute_in(device, op, dims, st),
            None => cost.predict_compute(device, op, dims),
        }
    }

    /// Plan and execute with default options.
    pub fn run(&self, graph: &Graph, inputs: &HostTensors) -> Result<ExecutionResult> {
        self.run_with(graph, inputs, &RunOptions::default())
    }

    /// Plan and execute.
    pub fn run_with(
        &self,
        graph: &Graph,
        inputs: &HostTensors,
        opts: &RunOptions,
    ) -> Result<ExecutionResult> {
        let mut exec = lock(&self.executor);
        let usable = self.usable(&exec.guard.quarantined(), opts.devices.as_deref());
        let mut cost = lock(&self.cost);
        let mut sched = lock(&self.scheduler);
        let topo = self.topology();
        let plan = Self::plan_inner(&mut sched, cost.as_ref(), &topo, graph, opts, &usable)?;
        let memory = crate::memory::plan_memory(graph, &plan)?;
        let saved_timeout = exec.config.timeout;
        if let Some(t) = opts.timeout {
            exec.config.timeout = t;
        }
        // The executor only ever sees (and replans over) the usable slots, so
        // RunOptions::devices restrictions survive fault recovery.
        let slots: Vec<DeviceSlot> = self
            .devices
            .iter()
            .filter(|s| usable.contains(&s.id))
            .cloned()
            .collect();
        let r = exec.execute(
            &slots,
            &topo,
            cost.as_mut(),
            &mut sched,
            graph,
            plan,
            &memory,
            inputs,
        );
        exec.config.timeout = saved_timeout;
        r
    }
}

/// Build a [`HostTensors`] map from `(input name, data)` pairs.
pub fn inputs_by_name(graph: &Graph, named: &[(&str, Vec<f32>)]) -> Result<HostTensors> {
    let mut m = HostTensors::new();
    for (name, data) in named {
        let t = graph
            .input_by_name(name)
            .ok_or_else(|| Error::InvalidArgument(format!("no graph input named {name}")))?;
        m.insert(t, data.clone());
    }
    Ok(m)
}
