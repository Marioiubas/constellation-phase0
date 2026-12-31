//! Outer execution loop: attempts, quarantine + residual replanning,
//! draining of abandoned tickets, and the execution report.

use super::attempt::Attempt;
use super::leftovers::Leftovers;
use super::{
    DeviceSummary, ExecutionReport, ExecutionResult, ExecutorConfig, FaultEvent, GenerationGuard,
    HostTensors, NodeTiming, TransferTiming,
};
use crate::cost::{CostModel, Prediction};
use crate::device::Device;
use crate::error::{Error, Result};
use crate::graph::Graph;
use crate::memory::MemoryPlan;
use crate::registry::DeviceSlot;
use crate::residual::ResidualMap;
use crate::scheduler::{Location, Plan, ScheduleMode, Scheduler};
use crate::topology::Topology;
use crate::types::{BufferHandle, DeviceId, Generation, NodeId, Seconds, TensorId, Ticket};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;

/// Why an attempt stopped.
#[derive(Debug)]
pub(crate) enum Stop {
    /// A device fault (`sticky`: quarantine) or OOM (`!sticky`: exclude).
    Fault {
        device: DeviceId,
        error: Error,
        sticky: bool,
    },
    /// Not recoverable by moving work (bad input, internal error).
    Fatal(Error),
}

/// Map a device call error to a fault or a fatal stop.
pub(crate) fn classify(d: DeviceId, e: Error) -> Stop {
    if e.is_resource_exhaustion() {
        Stop::Fault {
            device: d,
            error: e,
            sticky: false,
        }
    } else if e.is_device_fault() {
        Stop::Fault {
            device: d,
            error: e,
            sticky: true,
        }
    } else {
        Stop::Fatal(e)
    }
}

/// Map an error of `Device::wait` itself (not of the launch it waited for).
/// The launch stays queued and nobody knows whether it still runs, so even
/// an `OutOfMemory` counts as a device fault here. Taking it for a full
/// device would wait for the same launch for ever.
pub(crate) fn wait_fault(d: DeviceId, e: Error) -> Stop {
    if e.is_resource_exhaustion() {
        Stop::Fault {
            device: d,
            error: e,
            sticky: true,
        }
    } else {
        classify(d, e)
    }
}

/// True when a failed `wait` or `free` leaves open whether the device still
/// uses the memory, so its buffers have to be kept and tried again. Other
/// errors mean that the ticket or buffer is unknown: nothing is left.
pub(crate) fn may_hold_memory(e: &Error) -> bool {
    e.is_device_fault() || e.is_resource_exhaustion()
}

/// True when an error of `wait` for ABANDONED work says that the device
/// failed. A timeout does not: the work is merely not back yet, which is why
/// it was abandoned. Counting it would keep a device with one lost launch
/// from ever being restored. `OutOfMemory` does, as in [`wait_fault`].
pub(crate) fn late_wait_failed(e: &Error) -> bool {
    may_hold_memory(e) && !matches!(e, Error::Timeout { .. })
}

/// Quarantine the devices that failed while old work or memory was cleared
/// up. One that is in quarantine already is left alone: that is no news.
pub(crate) fn quarantine_late(
    guard: &mut GenerationGuard,
    failed: Vec<(DeviceId, Error)>,
) -> Vec<(FaultEvent, Error)> {
    let mut news = Vec::new();
    for (device, error) in failed {
        if guard.is_quarantined(device) {
            continue;
        }
        let (old_generation, new_generation) = guard.quarantine(device);
        let event = FaultEvent {
            device,
            old_generation,
            new_generation,
            error: error.to_string(),
            reexecuted: Vec::new(),
            sticky: true,
        };
        news.push((event, error));
    }
    news
}

#[derive(Debug, Default, Clone)]
pub(crate) struct DevStats {
    pub nodes: u32,
    pub busy: Seconds,
    pub predicted_busy: Seconds,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub peak_bytes: u64,
}

/// Run-wide state shared by every attempt.
pub(crate) struct Ctx<'a> {
    pub devices: BTreeMap<DeviceId, Arc<dyn Device>>,
    pub topo: &'a Topology,
    pub cfg: &'a ExecutorConfig,
    pub guard: &'a mut GenerationGuard,
    pub cost: &'a mut dyn CostModel,
    /// Host copies keyed by ORIGINAL tensor id (inputs, staged, salvaged,
    /// downloaded outputs).
    pub host: HashMapT,
    pub nodes: Vec<NodeTiming>,
    pub transfers: Vec<TransferTiming>,
    pub abandoned: Vec<(DeviceId, Ticket)>,
    pub deferred: Vec<(DeviceId, BufferHandle)>,
    pub stats: BTreeMap<DeviceId, DevStats>,
    pub stale_rejected: u32,
}

/// A residual attempt's graph, plan, memory plan and id maps.
type Residual = (Graph, Plan, MemoryPlan, Vec<TensorId>, Vec<NodeId>);

pub(crate) type HashMapT = std::collections::HashMap<TensorId, Vec<f32>>;

impl Ctx<'_> {
    pub fn dev(&self, d: DeviceId) -> Result<Arc<dyn Device>> {
        self.devices
            .get(&d)
            .cloned()
            .ok_or_else(|| Error::InvalidArgument(format!("{d} is not usable in this run")))
    }

    pub fn record_node(
        &mut self,
        node: NodeId,
        device: DeviceId,
        generation: Generation,
        predicted: Prediction,
        actual: Seconds,
        attempt: u32,
    ) {
        let st = self.stats.entry(device).or_default();
        st.nodes += 1;
        st.busy += actual;
        self.nodes.push(NodeTiming {
            node,
            device,
            generation,
            predicted,
            actual,
            attempt,
        });
    }

    /// Record (and observe) a priced move.
    pub fn record_move(
        &mut self,
        tensor: TensorId,
        from: Location,
        to: Location,
        bytes: u64,
        actual: Seconds,
    ) {
        let predicted = self.cost.predict_move(self.topo, from, to, bytes).mean;
        self.cost.observe_move(from, to, bytes, predicted, actual);
        if let Location::Device(d) = from {
            self.stats.entry(d).or_default().bytes_out += bytes;
        }
        if let Location::Device(d) = to {
            self.stats.entry(d).or_default().bytes_in += bytes;
        }
        self.transfers.push(TransferTiming {
            tensor,
            from,
            to,
            bytes,
            predicted,
            actual,
        });
    }
}

fn check_inputs(graph: &Graph, inputs: &HostTensors) -> Result<()> {
    for &t in &graph.inputs {
        let td = graph.tensor(t);
        let v = inputs
            .get(&t)
            .ok_or_else(|| Error::InvalidArgument(format!("missing input {}", td.name)))?;
        if v.len() as u64 != td.shape.numel() {
            return Err(Error::InvalidArgument(format!(
                "input {}: {} elements, expected {}",
                td.name,
                v.len(),
                td.shape.numel()
            )));
        }
    }
    Ok(())
}

/// Replan the residual graph over the remaining devices.
fn replan(
    sched: &mut Scheduler,
    graph: &Graph,
    topo: &Topology,
    cost: &dyn CostModel,
    remaining: &[DeviceId],
) -> Result<(Plan, MemoryPlan)> {
    let saved = sched.config.clone();
    sched.config.pinned.clear();
    if let ScheduleMode::SingleDevice(d) = sched.config.mode
        && !remaining.contains(&d)
    {
        sched.config.mode = ScheduleMode::Auto;
    }
    let r = sched.plan(graph, topo, cost, remaining);
    sched.config = saved;
    let plan = r?;
    let mem = crate::memory::plan_memory(graph, &plan)?;
    Ok((plan, mem))
}

pub(crate) struct Args<'a> {
    pub devices: &'a [DeviceSlot],
    pub topo: &'a Topology,
    pub cost: &'a mut dyn CostModel,
    pub scheduler: &'a mut Scheduler,
    pub graph: &'a Graph,
    pub plan: Plan,
    pub memory: &'a MemoryPlan,
    pub inputs: &'a HostTensors,
    /// Devices that failed while earlier work was cleared up, just before
    /// this run. They are in quarantine and the run must not use them.
    pub late: Vec<FaultEvent>,
}

pub(crate) fn execute(
    cfg: &ExecutorConfig,
    guard: &mut GenerationGuard,
    leftovers: &mut Leftovers,
    a: Args<'_>,
) -> Result<ExecutionResult> {
    let t0 = Instant::now();
    let graph = a.graph;
    graph.validate()?;
    check_inputs(graph, a.inputs)?;
    if a.plan.graph_fingerprint != graph.fingerprint() {
        return Err(Error::InvalidArgument(
            "plan was made for another graph".into(),
        ));
    }
    a.memory.verify()?;
    let devices: BTreeMap<DeviceId, Arc<dyn Device>> = a
        .devices
        .iter()
        .map(|s| (s.id, Arc::clone(&s.device)))
        .collect();
    for d in a.plan.devices_used() {
        if !devices.contains_key(&d) {
            return Err(Error::InvalidArgument(format!("plan uses {d}, not usable")));
        }
    }
    let mut ctx = Ctx {
        devices,
        topo: a.topo,
        cfg,
        guard,
        cost: a.cost,
        host: graph
            .inputs
            .iter()
            .map(|t| (*t, a.inputs[t].clone()))
            .collect(),
        nodes: Vec::new(),
        transfers: Vec::new(),
        abandoned: Vec::new(),
        deferred: Vec::new(),
        stats: BTreeMap::new(),
        stale_rejected: 0,
    };
    let mut report = ExecutionReport {
        plan: a.plan.clone(),
        replans: Vec::new(),
        replan_maps: Vec::new(),
        wall_time: 0.0,
        nodes: Vec::new(),
        transfers: Vec::new(),
        devices: Vec::new(),
        faults: a.late,
        stale_rejected: 0,
        abandoned: 0,
        peak_bytes: a.memory.peak_bytes(),
        naive_bytes: a.memory.naive_bytes(),
    };
    let outcome = run_loop(&mut ctx, a.scheduler, graph, a.plan, a.memory, &mut report);
    drain(&mut ctx, leftovers, &mut report);
    report.wall_time = t0.elapsed().as_secs_f64();
    report.stale_rejected = ctx.stale_rejected;
    report.abandoned = ctx.abandoned.len() as u32;
    report.nodes = std::mem::take(&mut ctx.nodes);
    report.transfers = std::mem::take(&mut ctx.transfers);
    report.devices = a
        .devices
        .iter()
        .map(|s| {
            let st = ctx.stats.get(&s.id).cloned().unwrap_or_default();
            DeviceSummary {
                device: s.id,
                name: s.device.info().name.clone(),
                backend: s.device.info().backend,
                nodes: st.nodes,
                busy: st.busy,
                predicted_busy: st.predicted_busy,
                bytes_in: st.bytes_in,
                bytes_out: st.bytes_out,
                peak_bytes: st.peak_bytes,
                quarantined: ctx.guard.is_quarantined(s.id),
            }
        })
        .collect();
    outcome?;
    let outputs = graph
        .outputs
        .iter()
        .map(|t| {
            ctx.host
                .get(t)
                .cloned()
                .map(|v| (*t, v))
                .ok_or_else(|| Error::Internal(format!("output {t} missing")))
        })
        .collect::<Result<HostTensors>>()?;
    Ok(ExecutionResult { outputs, report })
}

fn run_loop(
    ctx: &mut Ctx,
    sched: &mut Scheduler,
    original: &Graph,
    plan: Plan,
    memory: &MemoryPlan,
    report: &mut ExecutionReport,
) -> Result<()> {
    let ident_t: Vec<TensorId> = original.tensors.iter().map(|t| t.id).collect();
    let ident_n: Vec<NodeId> = original.nodes.iter().map(|n| n.id).collect();
    let mut owned: Option<Residual> = None;
    let mut recoveries = 0u32;
    // Devices that failed before the run began. If the plan uses one, plan
    // again without it. Nothing has run yet, so this is not a recovery.
    let mut excluded: BTreeSet<DeviceId> = report.faults.iter().map(|f| f.device).collect();
    let used = plan.devices_used();
    if let Some(f) = report.faults.iter().find(|f| used.contains(&f.device)) {
        let why = f.error.clone();
        let rest = original.residual(&ctx.host.keys().copied().collect())?;
        owned = Some(plan_rest(ctx, sched, rest, &excluded, report, why)?);
    }
    loop {
        let mut attempt = match &owned {
            None => Attempt::new(original, &plan, memory, ident_t.clone(), ident_n.clone(), 0),
            Some((g, p, m, ot, on)) => Attempt::new(g, p, m, ot.clone(), on.clone(), recoveries),
        };
        let stop = match attempt.run(ctx) {
            Ok(()) => {
                // Outputs are on the host; a device that faults while its
                // queue is drained here is still quarantined.
                let (met, fatal) = split_fatal(attempt.release(ctx, &BTreeSet::new()));
                record_faults(ctx, report, met, &mut excluded);
                return fatal.map_or(Ok(()), Err);
            }
            Err(s) => s,
        };
        let mut faults = match stop {
            Stop::Fatal(e) => {
                // release() drains in-flight work before freeing anything;
                // devices that fault during that drain are quarantined.
                // The original fatal error wins over one met while draining.
                let (met, _) = split_fatal(attempt.release(ctx, &BTreeSet::new()));
                record_faults(ctx, report, met, &mut excluded);
                return Err(e);
            }
            f @ Stop::Fault { .. } => vec![f],
        };
        let salvage_err = attempt.salvage(ctx, original, &mut faults);
        drop(attempt);
        recoveries += 1;
        let first_err = record_faults(ctx, report, faults, &mut excluded);
        if let Some(e) = salvage_err {
            // Faults seen so far are recorded (and quarantined) above.
            return Err(e);
        }
        if recoveries > ctx.cfg.max_recoveries {
            return Err(first_err.unwrap_or_else(|| Error::Internal("too many recoveries".into())));
        }
        let avail: BTreeSet<TensorId> = ctx.host.keys().copied().collect();
        let (rg, map) = original.residual(&avail)?;
        let reexec: Vec<NodeId> = rg
            .nodes
            .iter()
            .filter_map(|n| map.original_node(n.id))
            .collect();
        if let Some(ev) = report.faults.last_mut() {
            ev.reexecuted = reexec;
        }
        if rg.nodes.is_empty() {
            return Ok(());
        }
        let why = first_err.map(|e| e.to_string()).unwrap_or_default();
        owned = Some(plan_rest(ctx, sched, (rg, map), &excluded, report, why)?);
    }
}

/// Plan the residual graph over the devices of this run that are not
/// `excluded`, and note the new plan in the report. `why` is the error that
/// made it necessary.
fn plan_rest(
    ctx: &Ctx,
    sched: &mut Scheduler,
    (rg, map): (Graph, ResidualMap),
    excluded: &BTreeSet<DeviceId>,
    report: &mut ExecutionReport,
    why: String,
) -> Result<Residual> {
    let remaining: Vec<DeviceId> = ctx
        .devices
        .keys()
        .copied()
        .filter(|d| !excluded.contains(d))
        .collect();
    if remaining.is_empty() {
        return Err(Error::NoDevices(format!(
            "every usable device faulted: {why}"
        )));
    }
    let (p, m) = replan(sched, &rg, ctx.topo, &*ctx.cost, &remaining)?;
    let mut ot = vec![TensorId(0); rg.tensors.len()];
    for (o, r) in &map.tensor {
        ot[r.0 as usize] = *o;
    }
    let on: Vec<NodeId> = rg
        .nodes
        .iter()
        .map(|n| map.original_node(n.id).unwrap_or(n.id))
        .collect();
    report.replans.push(p.clone());
    report.replan_maps.push(map);
    Ok((rg, p, m, ot, on))
}

/// Separate device faults from the first fatal error in `stops`.
fn split_fatal(stops: Vec<Stop>) -> (Vec<Stop>, Option<Error>) {
    let mut fatal = None;
    let faults = stops
        .into_iter()
        .filter_map(|s| match s {
            Stop::Fatal(e) => {
                fatal.get_or_insert(e);
                None
            }
            f => Some(f),
        })
        .collect();
    (faults, fatal)
}

/// Quarantine (sticky) or exclude (OOM) every faulted device not yet
/// excluded and record a [`FaultEvent`]. Returns the first new error.
fn record_faults(
    ctx: &mut Ctx,
    report: &mut ExecutionReport,
    faults: Vec<Stop>,
    excluded: &mut BTreeSet<DeviceId>,
) -> Option<Error> {
    let mut first_err = None;
    for f in faults {
        let Stop::Fault {
            device,
            error,
            sticky,
        } = f
        else {
            continue;
        };
        if !excluded.insert(device) {
            continue;
        }
        let (old, new) = if sticky {
            ctx.guard.quarantine(device)
        } else {
            let g = ctx.guard.current(device);
            (g, g)
        };
        first_err.get_or_insert(error.clone());
        report.faults.push(FaultEvent {
            device,
            old_generation: old,
            new_generation: new,
            error: error.to_string(),
            reexecuted: Vec::new(),
            sticky,
        });
    }
    first_err
}

/// Wait for every abandoned ticket once (late completions are checked
/// against the guard and rejected), then release deferred buffers of
/// devices whose abandoned work has all come back. Tickets still
/// outstanding and their device's buffers move to `leftovers` (retried at
/// the next run and on restore) instead of being leaked, and so do a
/// buffer whose `free` fails on the device and that device's later ones.
/// A device that fails here and is not in quarantine yet is quarantined and
/// reported. If the run has an out-of-memory event for it, that event now
/// names the device fault.
fn drain(ctx: &mut Ctx, leftovers: &mut Leftovers, report: &mut ExecutionReport) {
    let mut failed = Vec::new();
    let mut outstanding: BTreeSet<DeviceId> = BTreeSet::new();
    for (d, t) in ctx.abandoned.clone() {
        let Ok(dev) = ctx.dev(d) else { continue };
        if outstanding.contains(&d) {
            leftovers.abandoned.push((dev, d, t));
            continue;
        }
        match dev.wait(t, ctx.cfg.drain_timeout) {
            Ok(c) => {
                if let Err(Error::StaleGeneration { .. }) = ctx.guard.check(d, &c) {
                    ctx.stale_rejected += 1;
                }
            }
            // Still running (or the device is lost): keep its buffers.
            Err(e) if may_hold_memory(&e) => {
                outstanding.insert(d);
                leftovers.abandoned.push((dev, d, t));
                if late_wait_failed(&e) {
                    failed.push((d, e));
                }
            }
            // Unknown ticket: nothing left in flight for it.
            Err(_) => {}
        }
    }
    let deferred = std::mem::take(&mut ctx.deferred);
    for (d, b) in deferred {
        let Ok(dev) = ctx.dev(d) else { continue };
        if outstanding.contains(&d) {
            leftovers.deferred.push((dev, d, b));
        } else if let Err(e) = dev.free(b)
            && may_hold_memory(&e)
        {
            outstanding.insert(d);
            leftovers.deferred.push((dev, d, b));
            if e.is_device_fault() {
                failed.push((d, e));
            }
        }
    }
    for (event, _) in quarantine_late(ctx.guard, failed) {
        match report.faults.iter_mut().find(|f| f.device == event.device) {
            Some(f) => {
                let reexecuted = std::mem::take(&mut f.reexecuted);
                *f = FaultEvent {
                    reexecuted,
                    ..event
                };
            }
            None => report.faults.push(event),
        }
    }
}
