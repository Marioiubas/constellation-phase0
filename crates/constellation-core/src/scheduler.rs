//! Device scheduler: assignment-aware critical-path list scheduling (HEFT)
//! over the graph DAG, gated by the net-margin admission rule.
//!
//! Algorithm (to implement in `heft`):
//! 1. For each node and each eligible device (supports the op, not excluded),
//!    predicted compute = `cost.predict_compute`. Upward rank
//!    `rank_u(v) = mean_d(w(v,d)) + max_{s in succ(v)} (mean move(v->s) + rank_u(s))`.
//! 2. Visit nodes by decreasing rank_u (ties: lower NodeId); place each on
//!    the device minimising its earliest finish time, where EFT includes the
//!    explicit move of every input tensor not yet resident on that device
//!    (graph inputs come from `Location::Host`), the device's per-submission
//!    sync cost, and the device's queue availability. Pinned nodes skip the
//!    choice. ALL moves are priced with `cost.predict_move` (never
//!    `Topology::upload_time`), so host legs carry uncertainty.
//! 3. Output: placements, every transfer (uploads, device->device,
//!    downloads of graph outputs) with predicted times, a global
//!    `dispatch_order` that is a topological order, and the predicted
//!    makespan (critical path incl. transfers).
//!
//! `plan` = baseline (best single device, all nodes; fastest predicted
//! makespan among devices supporting every op) vs HEFT plan, then the
//! admission rule decides; a declined heterogeneous plan falls back to the
//! baseline. Hysteresis state is keyed by `(Graph::fingerprint, sorted
//! usable device set)`, so it resets when the device set changes.
//!
//! Net-margin decomposition (`offload_candidate`) MUST satisfy, within
//! 1e-12 s:  `net_mean == baseline.makespan.mean - hetero.makespan.mean`.
//! Walk the hetero critical path; every interval on it is exactly one of:
//! primary compute (subtracted from baseline to form `t_saved`), secondary
//! compute (`t_secondary`), cross-device/host move (`t_transfer`), per-
//! submission sync, queue wait or idle slack (`t_sync`), or redundant work:
//! re-upload of one graph input to more than one device, or recomputed
//! nodes (`t_redundant`). If HEFT duplicated nothing, `t_redundant` covers
//! only the extra uploads. The primary is the baseline device.
//!
//! `ScheduleMode::ForceHeterogeneous` must use at least two devices when two
//! eligible devices exist: if HEFT puts everything on one device, pin the
//! heaviest node of the heaviest independent branch (no path to/from the
//! rest of the branch set) to the best second device and recompute. A graph
//! with no independent branches (a chain) is pinned at its heaviest node.
//! With only one eligible device the decision is `SingleDevice`.

use crate::admission::{AdmissionDecision, AdmissionPolicy, DecisionReason};
use crate::cost::{CostModel, Prediction};
use crate::error::{Error, Result};
use crate::graph::Graph;
use crate::topology::Topology;
use crate::types::{DeviceId, NodeId, Seconds, TensorId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

#[path = "scheduler_heft.rs"]
mod heft;
#[path = "scheduler_sim.rs"]
mod sim;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ScheduleMode {
    /// Baseline vs HEFT, decided by the admission rule (production).
    #[default]
    Auto,
    /// Everything on one device (reference runs, declined offloads).
    SingleDevice(DeviceId),
    /// The HEFT plan unconditionally (decision recorded as `Forced`).
    ForceHeterogeneous,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SchedulerConfig {
    pub policy: AdmissionPolicy,
    pub mode: ScheduleMode,
    /// Nodes that must run on a given device.
    pub pinned: BTreeMap<NodeId, DeviceId>,
    /// Devices not to use (e.g. quarantined).
    pub exclude: Vec<DeviceId>,
}

pub use crate::topology::Location;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodePlacement {
    pub node: NodeId,
    pub device: DeviceId,
    pub predicted: Prediction,
    pub est_start: Seconds,
    pub est_finish: Seconds,
    /// Clock state the compute prediction assumed (None: state-blind).
    #[serde(default)]
    pub clock: Option<crate::clock_state::ClockState>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedTransfer {
    pub tensor: TensorId,
    pub from: Location,
    pub to: Location,
    pub bytes: u64,
    pub predicted: Prediction,
    pub est_start: Seconds,
    pub est_finish: Seconds,
}

impl PlannedTransfer {
    /// True for device->device moves (not uploads/downloads).
    pub fn is_cross_device(&self) -> bool {
        matches!((self.from, self.to), (Location::Device(a), Location::Device(b)) if a != b)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Baseline {
    pub device: DeviceId,
    pub makespan: Prediction,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub graph_fingerprint: u64,
    /// Indexed by `NodeId.0`.
    pub placements: Vec<NodePlacement>,
    pub transfers: Vec<PlannedTransfer>,
    /// Global topological dispatch order the executor follows.
    pub dispatch_order: Vec<NodeId>,
    pub makespan: Prediction,
    pub baseline: Baseline,
    pub decision: AdmissionDecision,
}

impl Plan {
    pub fn device_of(&self, n: NodeId) -> DeviceId {
        self.placements[n.0 as usize].device
    }
    /// Distinct devices used, ascending.
    pub fn devices_used(&self) -> Vec<DeviceId> {
        let mut v: Vec<DeviceId> = self.placements.iter().map(|p| p.device).collect();
        v.sort();
        v.dedup();
        v
    }
    pub fn is_heterogeneous(&self) -> bool {
        self.devices_used().len() > 1
    }
    pub fn cross_device_transfers(&self) -> impl Iterator<Item = &PlannedTransfer> {
        self.transfers.iter().filter(|t| t.is_cross_device())
    }
}

/// Stateful scheduler (holds hysteresis state across runs).
#[derive(Debug, Clone, Default)]
pub struct Scheduler {
    pub config: SchedulerConfig,
    /// Graphs whose plan is currently admitted. Declined ones are not kept:
    /// absent means declined, and a long-lived process may see many graphs.
    admitted: HashSet<(u64, Vec<DeviceId>)>,
}

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Scheduler {
        Scheduler {
            config,
            admitted: HashSet::new(),
        }
    }

    /// Forget every graph's admission history (hysteresis), so the next
    /// decision is made fresh. Used by experiments comparing decisions.
    pub fn reset_hysteresis(&mut self) {
        self.admitted.clear();
    }

    /// Whether the graph's heterogeneous plan is currently admitted for
    /// this usable device set (order-insensitive).
    pub fn is_admitted(&self, graph_fingerprint: u64, devices: &[DeviceId]) -> bool {
        self.admitted
            .contains(&Self::hysteresis_key(graph_fingerprint, devices))
    }

    /// Hysteresis key: fingerprint plus the sorted, deduplicated device set.
    pub fn hysteresis_key(graph_fingerprint: u64, devices: &[DeviceId]) -> (u64, Vec<DeviceId>) {
        let mut d = devices.to_vec();
        d.sort();
        d.dedup();
        (graph_fingerprint, d)
    }

    /// Produce the plan for `graph` over `devices` (minus `config.exclude`)
    /// according to `config.mode`, updating hysteresis state.
    pub fn plan(
        &mut self,
        graph: &Graph,
        topo: &Topology,
        cost: &dyn CostModel,
        devices: &[DeviceId],
    ) -> Result<Plan> {
        graph.validate()?;
        let mut usable: Vec<DeviceId> = devices
            .iter()
            .copied()
            .filter(|d| !self.config.exclude.contains(d))
            .collect();
        usable.sort();
        usable.dedup();
        if usable.is_empty() {
            return Err(Error::NoDevices(
                "every device is excluded from scheduling".into(),
            ));
        }
        let policy = self.config.policy;
        let pinned = self.config.pinned.clone();
        match self.config.mode.clone() {
            ScheduleMode::SingleDevice(d) => {
                if !usable.contains(&d) {
                    return Err(Error::NoDevices(format!("{d} is not usable")));
                }
                Self::plan_single(graph, topo, cost, d)
            }
            ScheduleMode::ForceHeterogeneous => self.plan_forced(graph, topo, cost, &usable),
            ScheduleMode::Auto => {
                if !pinned.is_empty() {
                    // Caller-forced placement: honour the pins, no gate.
                    return Self::heft(graph, topo, cost, &usable, &pinned, &policy);
                }
                let Some(base) = heft::best_single(graph, topo, cost, &usable) else {
                    // No single device runs every op: splitting is mandatory.
                    return Self::heft(graph, topo, cost, &usable, &pinned, &policy);
                };
                if usable.len() < 2 {
                    return Ok(base);
                }
                let mut hetero = Self::heft(graph, topo, cost, &usable, &pinned, &policy)?;
                let key = Self::hysteresis_key(graph.fingerprint(), &usable);
                let prev = self.admitted.contains(&key);
                let c = Self::offload_candidate(graph, &hetero, &base, cost);
                let decision = policy.evaluate(&c, prev);
                if decision.admitted {
                    self.admitted.insert(key);
                } else {
                    self.admitted.remove(&key);
                }
                if decision.admitted {
                    hetero.baseline = base.baseline.clone();
                    hetero.decision = decision;
                    Ok(hetero)
                } else {
                    let mut b = base;
                    b.decision = decision;
                    Ok(b)
                }
            }
        }
    }

    fn plan_forced(
        &mut self,
        graph: &Graph,
        topo: &Topology,
        cost: &dyn CostModel,
        usable: &[DeviceId],
    ) -> Result<Plan> {
        let policy = self.config.policy;
        let mut pinned = self.config.pinned.clone();
        let base = heft::best_single(graph, topo, cost, usable);
        if usable.len() < 2 {
            let mut p = base.ok_or_else(|| {
                Error::Unsupported("the only usable device lacks an op of the graph".into())
            })?;
            p.decision = policy.fixed(false, DecisionReason::SingleDevice);
            return Ok(p);
        }
        let mut plan = Self::heft(graph, topo, cost, usable, &pinned, &policy)?;
        if !plan.is_heterogeneous()
            && graph.nodes.len() >= 2
            && let Some((n, d)) = heft::split_choice(graph, topo, cost, &plan, usable)
        {
            let used = plan.devices_used()[0];
            pinned.insert(n, d);
            plan = Self::heft(graph, topo, cost, usable, &pinned, &policy)?;
            if !plan.is_heterogeneous() {
                // The rest followed the split node (a chain): keep the
                // others on the original device.
                for m in graph.topo_order() {
                    if m != n && heft::can_run(graph, topo, m, used) {
                        pinned.entry(m).or_insert(used);
                    }
                }
                plan = Self::heft(graph, topo, cost, usable, &pinned, &policy)?;
            }
        }
        if !plan.is_heterogeneous() {
            plan.decision = policy.fixed(false, DecisionReason::SingleDevice);
        }
        Ok(plan)
    }

    /// All nodes on `device`, transfers = input uploads + output downloads.
    pub fn plan_single(
        graph: &Graph,
        topo: &Topology,
        cost: &dyn CostModel,
        device: DeviceId,
    ) -> Result<Plan> {
        heft::single(graph, topo, cost, device)
    }

    /// Raw HEFT plan (no admission); `decision` is filled as `Forced`.
    pub fn heft(
        graph: &Graph,
        topo: &Topology,
        cost: &dyn CostModel,
        devices: &[DeviceId],
        pinned: &BTreeMap<NodeId, DeviceId>,
        policy: &AdmissionPolicy,
    ) -> Result<Plan> {
        heft::heft(graph, topo, cost, devices, pinned, policy)
    }

    /// Decompose `hetero` vs `baseline` into net-margin terms (see the
    /// module docs: the terms must add back up to the makespan difference).
    pub fn offload_candidate(
        graph: &Graph,
        hetero: &Plan,
        baseline: &Plan,
        cost: &dyn CostModel,
    ) -> crate::admission::OffloadCandidate {
        heft::offload_candidate(graph, hetero, baseline, cost)
    }
}
