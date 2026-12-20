//! List-scheduling simulator shared by the baseline, HEFT and the replanner,
//! plus critical-path reconstruction of a finished [`Plan`].
//!
//! Timing model (predicted means, seconds from plan start):
//! * graph inputs are on the host at t = 0;
//! * a tensor needed on a device where it is not resident is moved from the
//!   location that produced it (host for graph inputs), starting when the
//!   source copy is ready; every move is priced with `CostModel::predict_move`;
//! * a node starts when its device queue is free and all its inputs are
//!   resident, and occupies the queue for `predict_sync + predict_compute`;
//! * graph outputs produced on a device are downloaded to the host.
//!
//! Every start time is the maximum of its constraints, so the critical path
//! found by [`critical_path`] telescopes exactly to the makespan.

use super::{NodePlacement, Plan, PlannedTransfer};
use crate::admission::AdmissionDecision;
use crate::clock_state::{ClockState, Heat};
use crate::cost::{CostModel, Prediction};
use crate::graph::Graph;
use crate::topology::{Location, Topology};
use crate::types::{DeviceId, NodeId, Seconds, TensorId};
use std::collections::{BTreeMap, HashMap};

/// Whether `d` can run every op kind in `graph` (unknown devices: yes).
pub(crate) fn supports(topo: &Topology, d: DeviceId, kind: crate::op::OpKind) -> bool {
    topo.device(d)
        .map(|x| x.info.caps.ops.contains(kind))
        .unwrap_or(true)
}

pub(crate) fn supports_all(graph: &Graph, topo: &Topology, d: DeviceId) -> bool {
    graph.nodes.iter().all(|n| supports(topo, d, n.op.kind()))
}

/// A tentative placement of one node on one device.
pub(crate) struct Tentative {
    pub device: DeviceId,
    pub start: Seconds,
    pub finish: Seconds,
    pub compute: Prediction,
    pub moves: Vec<PlannedTransfer>,
    /// Clock state the prediction assumed (None: state-blind model).
    pub clock: Option<ClockState>,
}

pub(crate) struct Sim<'a> {
    graph: &'a Graph,
    topo: &'a Topology,
    cost: &'a dyn CostModel,
    avail: BTreeMap<DeviceId, Seconds>,
    ready: HashMap<(TensorId, Location), Seconds>,
    home: Vec<Location>,
    placements: Vec<Option<NodePlacement>>,
    transfers: Vec<PlannedTransfer>,
    order: Vec<NodeId>,
    /// Plan start on the [`crate::clock_state::now`] clock.
    t0: Seconds,
    /// Simulated per-device heat (absolute clock), advanced as nodes are
    /// committed so a long plan warms its devices up.
    heat: BTreeMap<DeviceId, Heat>,
}

impl<'a> Sim<'a> {
    pub fn new(graph: &'a Graph, topo: &'a Topology, cost: &'a dyn CostModel) -> Sim<'a> {
        let mut ready = HashMap::new();
        for &t in &graph.inputs {
            ready.insert((t, Location::Host), 0.0);
        }
        Sim {
            graph,
            topo,
            cost,
            avail: BTreeMap::new(),
            ready,
            home: vec![Location::Host; graph.tensors.len()],
            placements: vec![None; graph.nodes.len()],
            transfers: Vec::new(),
            order: Vec::new(),
            t0: crate::clock_state::now(),
            heat: BTreeMap::new(),
        }
    }

    fn heat_of(&self, d: DeviceId) -> Option<Heat> {
        self.heat
            .get(&d)
            .copied()
            .or_else(|| self.cost.device_heat(d, self.t0))
    }

    pub fn is_placed(&self, n: NodeId) -> bool {
        self.placements[n.0 as usize].is_some()
    }

    /// Ready time of tensor `t` on `d`, plus the move needed (if any).
    fn input_on(&self, t: TensorId, d: DeviceId) -> (Seconds, Option<PlannedTransfer>) {
        let dst = Location::Device(d);
        if let Some(&r) = self.ready.get(&(t, dst)) {
            return (r, None);
        }
        let src = self.home[t.0 as usize];
        let src_ready = self.ready.get(&(t, src)).copied().unwrap_or(0.0);
        let bytes = self.graph.tensor(t).bytes();
        let pred = self.cost.predict_move(self.topo, src, dst, bytes);
        let mv = PlannedTransfer {
            tensor: t,
            from: src,
            to: dst,
            bytes,
            predicted: pred,
            est_start: src_ready,
            est_finish: src_ready + pred.mean,
        };
        (mv.est_finish, Some(mv))
    }

    /// Earliest-finish placement of `n` on `d` (not committed).
    pub fn tentative(&self, n: NodeId, d: DeviceId) -> Tentative {
        let node = self.graph.node(n);
        let mut start = self.avail.get(&d).copied().unwrap_or(0.0);
        let mut moves: Vec<PlannedTransfer> = Vec::new();
        for &t in &node.inputs {
            if moves.iter().any(|m| m.tensor == t) {
                continue;
            }
            let (r, mv) = self.input_on(t, d);
            start = start.max(r);
            moves.extend(mv);
        }
        let dims = self.graph.dims(n);
        let clock = self
            .heat_of(d)
            .map(|h| h.state_at(self.t0 + start, &self.cost.heat_params_of(d)));
        let compute = match clock {
            Some(st) => self.cost.predict_compute_in(d, &node.op, dims, st),
            None => self.cost.predict_compute(d, &node.op, dims),
        };
        let sync = self.cost.predict_sync(d);
        Tentative {
            device: d,
            start,
            finish: start + sync.mean + compute.mean,
            compute,
            moves,
            clock,
        }
    }

    pub fn commit(&mut self, n: NodeId, t: Tentative) {
        for m in t.moves {
            self.ready.insert((m.tensor, m.to), m.est_finish);
            self.transfers.push(m);
        }
        self.avail.insert(t.device, t.finish);
        if let Some(h) = self.heat_of(t.device) {
            let hp = self.cost.heat_params_of(t.device);
            let h = h.busy(t.compute.mean, self.t0 + t.finish, &hp);
            self.heat.insert(t.device, h);
        }
        let out = self.graph.node(n).output;
        self.home[out.0 as usize] = Location::Device(t.device);
        self.ready
            .insert((out, Location::Device(t.device)), t.finish);
        self.placements[n.0 as usize] = Some(NodePlacement {
            node: n,
            device: t.device,
            predicted: t.compute,
            est_start: t.start,
            est_finish: t.finish,
            clock: t.clock,
        });
        self.order.push(n);
    }

    /// Add output downloads and assemble the plan (decision/baseline are
    /// filled by the caller; makespan std comes from the critical path).
    pub fn finish(mut self, decision: AdmissionDecision) -> Plan {
        let mut makespan: Seconds = 0.0;
        for p in self.placements.iter().flatten() {
            makespan = makespan.max(p.est_finish);
        }
        let mut seen = Vec::new();
        for &t in &self.graph.outputs {
            if seen.contains(&t) {
                continue;
            }
            seen.push(t);
            let src = self.home[t.0 as usize];
            if src == Location::Host {
                continue;
            }
            let start = self.ready.get(&(t, src)).copied().unwrap_or(0.0);
            let bytes = self.graph.tensor(t).bytes();
            let pred = self
                .cost
                .predict_move(self.topo, src, Location::Host, bytes);
            let mv = PlannedTransfer {
                tensor: t,
                from: src,
                to: Location::Host,
                bytes,
                predicted: pred,
                est_start: start,
                est_finish: start + pred.mean,
            };
            makespan = makespan.max(mv.est_finish);
            self.transfers.push(mv);
        }
        let placements: Vec<NodePlacement> = self.placements.into_iter().flatten().collect();
        let first = placements.first().map(|p| p.device).unwrap_or(DeviceId(0));
        let mut plan = Plan {
            graph_fingerprint: self.graph.fingerprint(),
            placements,
            transfers: self.transfers,
            dispatch_order: self.order,
            makespan: Prediction {
                mean: makespan,
                std: 0.0,
                samples: 0,
            },
            baseline: super::Baseline {
                device: first,
                makespan: Prediction::default(),
            },
            decision,
        };
        let path = critical_path(self.graph, &plan, self.cost);
        let mut std = 0.0;
        let mut samples = u32::MAX;
        for item in &path {
            let p = item.prediction(&plan, self.cost);
            std += p.std;
            samples = samples.min(p.samples);
        }
        plan.makespan.std = std;
        plan.makespan.samples = if path.is_empty() { 0 } else { samples };
        plan
    }
}

/// One interval on a plan's critical path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum PathItem {
    /// Node compute (plus its per-submission sync) on its device.
    Compute(NodeId),
    /// Index into `Plan::transfers`.
    Move(usize),
}

impl PathItem {
    /// Total predicted interval (compute + sync for nodes).
    pub fn prediction(&self, plan: &Plan, cost: &dyn CostModel) -> Prediction {
        match *self {
            PathItem::Compute(n) => {
                let p = &plan.placements[n.0 as usize];
                p.predicted.plus(cost.predict_sync(p.device))
            }
            PathItem::Move(i) => plan.transfers[i].predicted,
        }
    }
}

fn close(a: Seconds, b: Seconds) -> bool {
    (a - b).abs() <= 1e-15 + 1e-9 * b.abs().max(a.abs())
}

/// Reconstruct the critical path of `plan`, last interval first.
pub(crate) fn critical_path(graph: &Graph, plan: &Plan, cost: &dyn CostModel) -> Vec<PathItem> {
    let _ = cost;
    let end = plan.makespan.mean;
    let mut cur: Option<PathItem> = None;
    // Prefer a download finishing at the makespan, then any node.
    for (i, t) in plan.transfers.iter().enumerate() {
        if t.to == Location::Host && close(t.est_finish, end) {
            cur = Some(PathItem::Move(i));
            break;
        }
    }
    if cur.is_none() {
        cur = plan
            .placements
            .iter()
            .find(|p| close(p.est_finish, end))
            .map(|p| PathItem::Compute(p.node));
    }
    let pos: HashMap<NodeId, usize> = plan
        .dispatch_order
        .iter()
        .enumerate()
        .map(|(i, n)| (*n, i))
        .collect();
    let mut path = Vec::new();
    let mut guard = plan.placements.len() + plan.transfers.len() + 1;
    while let Some(item) = cur {
        path.push(item);
        guard -= 1;
        if guard == 0 {
            break;
        }
        cur = match item {
            PathItem::Move(i) => {
                let t = &plan.transfers[i];
                producer_of(graph, plan, t.tensor, t.from, t.est_start)
            }
            PathItem::Compute(n) => {
                let p = &plan.placements[n.0 as usize];
                if p.est_start <= 0.0 {
                    None
                } else {
                    node_pred(graph, plan, &pos, n)
                }
            }
        };
    }
    path
}

/// The event that made `tensor` ready at `loc` at time `at`.
fn producer_of(
    graph: &Graph,
    plan: &Plan,
    tensor: TensorId,
    loc: Location,
    at: Seconds,
) -> Option<PathItem> {
    if at <= 0.0 {
        return None;
    }
    if let (Some(p), Location::Device(d)) = (graph.tensor(tensor).producer, loc) {
        let pl = plan.placements.get(p.0 as usize)?;
        if pl.device == d && close(pl.est_finish, at) {
            return Some(PathItem::Compute(p));
        }
    }
    plan.transfers
        .iter()
        .position(|t| t.tensor == tensor && t.to == loc && close(t.est_finish, at))
        .map(PathItem::Move)
}

/// The binding constraint of node `n`'s start time.
fn node_pred(
    graph: &Graph,
    plan: &Plan,
    pos: &HashMap<NodeId, usize>,
    n: NodeId,
) -> Option<PathItem> {
    let p = &plan.placements[n.0 as usize];
    let loc = Location::Device(p.device);
    for &t in &graph.node(n).inputs {
        if let Some(item) = producer_of(graph, plan, t, loc, p.est_start) {
            return Some(item);
        }
    }
    // Queue predecessor on the same device.
    let my = *pos.get(&n)?;
    plan.dispatch_order[..my]
        .iter()
        .rev()
        .find(|m| plan.placements[m.0 as usize].device == p.device)
        .filter(|m| close(plan.placements[m.0 as usize].est_finish, p.est_start))
        .map(|m| PathItem::Compute(*m))
}
