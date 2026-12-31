//! Executor: runs a [`Plan`] across devices with explicit transfers,
//! generation-tagged completions, timeouts, quarantine and fallback.
//!
//! Required behaviour of `Executor::execute` (contract, see ARCHITECTURE.md
//! section 10):
//! * Allocate device slots per the [`MemoryPlan`]; upload graph inputs
//!   (priced moves `Host -> Device`).
//! * Per used device, work follows `plan.dispatch_order`; cross-device
//!   dependencies wait on the completions/transfers they need. Every
//!   submission carries the device's current generation from the
//!   [`GenerationGuard`]. A node whose time is fed to `observe_compute` is
//!   submitted as exactly ONE launch per submission.
//! * Cross-device transfers are explicit: `read` on the source (after its
//!   producer completed) into host staging, then `write` on the
//!   destination. Every move is priced with `cost.predict_move` and
//!   observed with `cost.observe_move` (host legs included).
//! * Slot release fences: each slot tracks the set of tickets and outbound
//!   reads that consume its current tensor. Before any `write` into the
//!   slot or any launch that rebinds it to a new tensor, the executor waits
//!   for that whole set (A6 at run time, not only in the plan).
//! * `wait` uses `config.timeout`. On `Timeout`, a `Failed` completion or an
//!   `is_device_fault()` error: `guard.quarantine(device)` (sticky across
//!   runs until `Runtime::restore`), `device.abandon(t)` for its in-flight
//!   tickets (recorded as abandoned), move its buffers to a deferred-free
//!   list (never `synchronize`/`write` a quarantined device, and `free` only
//!   when none of its work is outstanding), download
//!   every still-needed surviving tensor to the host, build
//!   `graph.residual(available)`, plan + `plan_memory` it with the device
//!   excluded, map ids back through the [`ResidualMap`] and continue. At most
//!   `config.max_recoveries` recoveries per run.
//! * `is_resource_exhaustion()` (OOM): same recovery, but the device is only
//!   excluded for the rest of this run (not quarantined; `FaultEvent.sticky
//!   = false`), however often it happens. Only when `wait` itself returns
//!   it, so that the launch's state is unknown, is it a device fault.
//! * A device fault from `free` quarantines the device; the buffer is kept
//!   and freed later. The same holds while work left over from earlier is
//!   cleared up: at the end of a run, at the start of the next one (which is
//!   then planned again without the device) and on restore.
//! * Before returning (success or error), drain abandoned tickets with
//!   `wait(t, config.drain_timeout)`; pass each late completion through
//!   `guard.check`; count `StaleGeneration` in `stale_rejected`. Late
//!   results are never copied into outputs.
//! * Download graph outputs; free all slots of healthy devices -- only
//!   after their in-flight queues drained (a device whose drain fails gets
//!   its tickets abandoned and its buffers deferred). Abandoned work still
//!   outstanding at return is kept across runs and reclaimed later.
//! * A copy is valid only once its producer's completion was checked Ok;
//!   salvage never downloads a failed (or after-failure) launch's output.

use crate::cost::{CostModel, Prediction};
use crate::device::Completion;
use crate::error::{Error, Result};
use crate::graph::Graph;
use crate::memory::MemoryPlan;
use crate::registry::DeviceSlot;
use crate::residual::ResidualMap;
use crate::scheduler::{Location, Plan, Scheduler};
use crate::topology::Topology;
use crate::types::{BackendKind, DeviceId, Generation, NodeId, Seconds, TensorId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

#[path = "executor_attempt.rs"]
mod attempt;
#[path = "executor_leftovers.rs"]
mod leftovers;
#[path = "executor_run.rs"]
mod run;

/// Host-side tensor data keyed by tensor id.
pub type HostTensors = BTreeMap<TensorId, Vec<f32>>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutorConfig {
    /// Per-submission completion deadline.
    pub timeout: Duration,
    /// Maximum quarantine-and-replan cycles per run.
    pub max_recoveries: u32,
    /// Per-ticket wait used when draining abandoned tickets before
    /// `execute` returns (late completions are checked and rejected).
    #[serde(default = "default_drain")]
    pub drain_timeout: Duration,
}

fn default_drain() -> Duration {
    Duration::from_secs(2)
}

impl Default for ExecutorConfig {
    fn default() -> Self {
        ExecutorConfig {
            timeout: Duration::from_secs(10),
            max_recoveries: 2,
            drain_timeout: default_drain(),
        }
    }
}

/// Per-device generation and quarantine state; persists across runs.
#[derive(Debug, Clone, Default)]
pub struct GenerationGuard {
    current: BTreeMap<DeviceId, Generation>,
    quarantined: BTreeSet<DeviceId>,
}

impl GenerationGuard {
    pub fn current(&self, d: DeviceId) -> Generation {
        self.current.get(&d).copied().unwrap_or_default()
    }
    pub fn is_quarantined(&self, d: DeviceId) -> bool {
        self.quarantined.contains(&d)
    }
    pub fn quarantined(&self) -> Vec<DeviceId> {
        self.quarantined.iter().copied().collect()
    }
    /// Retire the device's current generation and quarantine it. Returns
    /// (old, new) generation.
    pub fn quarantine(&mut self, d: DeviceId) -> (Generation, Generation) {
        let old = self.current(d);
        let new = old.next();
        self.current.insert(d, new);
        self.quarantined.insert(d);
        (old, new)
    }
    /// Lift quarantine (operator action / successful re-probe). The
    /// generation is NOT rolled back.
    pub fn restore(&mut self, d: DeviceId) {
        self.quarantined.remove(&d);
    }
    /// Accept a completion only if it carries the device's current
    /// generation and the device is not quarantined.
    pub fn check(&self, d: DeviceId, c: &Completion) -> Result<()> {
        let cur = self.current(d);
        if c.generation != cur {
            return Err(Error::StaleGeneration {
                current: cur,
                got: c.generation,
            });
        }
        if self.is_quarantined(d) {
            return Err(Error::Quarantined(d));
        }
        Ok(())
    }
}

/// Per-node timing. `node` is always an ORIGINAL-graph id (residual ids are
/// mapped back).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeTiming {
    pub node: NodeId,
    pub device: DeviceId,
    pub generation: Generation,
    pub predicted: Prediction,
    pub actual: Seconds,
    /// 0 for the first execution, >0 when re-executed after a fault.
    pub attempt: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransferTiming {
    pub tensor: TensorId,
    pub from: Location,
    pub to: Location,
    pub bytes: u64,
    pub predicted: Seconds,
    pub actual: Seconds,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceSummary {
    pub device: DeviceId,
    pub name: String,
    pub backend: BackendKind,
    pub nodes: u32,
    pub busy: Seconds,
    pub predicted_busy: Seconds,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub peak_bytes: u64,
    pub quarantined: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaultEvent {
    pub device: DeviceId,
    pub old_generation: Generation,
    pub new_generation: Generation,
    pub error: String,
    /// Nodes (original-graph ids) re-executed on the remaining devices.
    /// Empty when the device failed before the run began or after its last
    /// node: nothing had to run again.
    pub reexecuted: Vec<NodeId>,
    /// True when the device was quarantined in the persistent guard
    /// (device fault); false for a per-run exclusion (OOM).
    pub sticky: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionReport {
    /// The plan as first scheduled.
    pub plan: Plan,
    /// Replacement plans after faults, in order, expressed in
    /// RESIDUAL-graph ids; `replan_maps[i]` maps them to the original graph.
    pub replans: Vec<Plan>,
    pub replan_maps: Vec<ResidualMap>,
    pub wall_time: Seconds,
    pub nodes: Vec<NodeTiming>,
    pub transfers: Vec<TransferTiming>,
    pub devices: Vec<DeviceSummary>,
    pub faults: Vec<FaultEvent>,
    /// Completions rejected because their generation was retired.
    pub stale_rejected: u32,
    /// Tickets abandoned at quarantine (drained before returning).
    pub abandoned: u32,
    pub peak_bytes: u64,
    pub naive_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionResult {
    /// Graph outputs (and only those).
    pub outputs: HostTensors,
    pub report: ExecutionReport,
}

#[derive(Debug, Default)]
pub struct Executor {
    pub config: ExecutorConfig,
    pub guard: GenerationGuard,
    /// Abandoned tickets / deferred buffers still outstanding after a run.
    leftovers: leftovers::Leftovers,
}

impl Executor {
    pub fn new(config: ExecutorConfig) -> Executor {
        Executor {
            config,
            guard: GenerationGuard::default(),
            leftovers: leftovers::Leftovers::default(),
        }
    }

    /// Number of (abandoned tickets, deferred buffers) still outstanding
    /// from earlier runs.
    pub fn outstanding(&self) -> (usize, usize) {
        (
            self.leftovers.abandoned.len(),
            self.leftovers.deferred.len(),
        )
    }

    /// Retry draining work left over from earlier runs (late completions of
    /// abandoned tickets) and free the buffers it no longer uses. Called at
    /// the start of every run and by `Runtime::restore`. A device that fails
    /// meanwhile is quarantined (see `guard`). Returns the number of buffers
    /// freed.
    pub fn reclaim(&mut self, timeout: Duration) -> usize {
        self.clear_up(timeout).0
    }

    /// [`Executor::reclaim`] that also returns the devices it quarantined.
    pub(crate) fn clear_up(&mut self, timeout: Duration) -> (usize, Vec<(FaultEvent, Error)>) {
        if self.leftovers.is_empty() {
            return (0, Vec::new());
        }
        let (freed, failed) = self.leftovers.retry(timeout);
        (freed, run::quarantine_late(&mut self.guard, failed))
    }

    /// Execute `plan`. `devices` are the ONLY slots this run may use (the
    /// runtime passes the usable, non-quarantined, caller-allowed set);
    /// replans after a fault choose among `devices` minus faulted ones.
    /// `scheduler` is used to replan. A device that fails while earlier work
    /// is cleared up first is reported and not used, even if `plan` does.
    #[allow(clippy::too_many_arguments)]
    pub fn execute(
        &mut self,
        devices: &[DeviceSlot],
        topo: &Topology,
        cost: &mut dyn CostModel,
        scheduler: &mut Scheduler,
        graph: &Graph,
        plan: Plan,
        memory: &MemoryPlan,
        inputs: &HostTensors,
    ) -> Result<ExecutionResult> {
        let (_, late) = self.clear_up(Duration::from_millis(10));
        run::execute(
            &self.config,
            &mut self.guard,
            &mut self.leftovers,
            run::Args {
                devices,
                topo,
                cost,
                scheduler,
                graph,
                plan,
                memory,
                inputs,
                late: late.into_iter().map(|(event, _)| event).collect(),
            },
        )
    }
}
