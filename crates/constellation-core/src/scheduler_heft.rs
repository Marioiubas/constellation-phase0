//! HEFT, single-device plans, the ForceHeterogeneous split and the
//! net-margin decomposition. See the `scheduler` module docs for the rules.

use super::sim::{PathItem, Sim, critical_path, supports, supports_all};
use super::{Baseline, Plan};
use crate::admission::{AdmissionDecision, AdmissionPolicy, DecisionReason, OffloadCandidate};
use crate::cost::{CostModel, Prediction};
use crate::error::{Error, Result};
use crate::graph::Graph;
use crate::topology::{Location, Topology};
use crate::types::{DeviceId, NodeId, Seconds};
use std::collections::{BTreeMap, BTreeSet};

/// All nodes on `device` in index order.
pub(crate) fn single(
    graph: &Graph,
    topo: &Topology,
    cost: &dyn CostModel,
    device: DeviceId,
) -> Result<Plan> {
    for n in &graph.nodes {
        if !supports(topo, device, n.op.kind()) {
            return Err(Error::Unsupported(format!(
                "{} cannot run {} ({})",
                device,
                n.op.kind().name(),
                n.id
            )));
        }
    }
    let mut sim = Sim::new(graph, topo, cost);
    for n in graph.topo_order() {
        let t = sim.tentative(n, device);
        sim.commit(n, t);
    }
    let decision = AdmissionPolicy::default().fixed(false, DecisionReason::SingleDevice);
    let mut plan = sim.finish(decision);
    plan.baseline = Baseline {
        device,
        makespan: plan.makespan,
    };
    Ok(plan)
}

/// Best single-device plan among `devices` that support every op.
pub(crate) fn best_single(
    graph: &Graph,
    topo: &Topology,
    cost: &dyn CostModel,
    devices: &[DeviceId],
) -> Option<Plan> {
    let mut best: Option<Plan> = None;
    for &d in devices {
        if !supports_all(graph, topo, d) {
            continue;
        }
        if let Ok(p) = single(graph, topo, cost, d)
            && best
                .as_ref()
                .is_none_or(|b| p.makespan.mean < b.makespan.mean)
        {
            best = Some(p);
        }
    }
    best
}

/// Whether node `n` can run on `d`.
pub(crate) fn can_run(graph: &Graph, topo: &Topology, n: NodeId, d: DeviceId) -> bool {
    supports(topo, d, graph.node(n).op.kind())
}

fn eligible(graph: &Graph, topo: &Topology, n: NodeId, devices: &[DeviceId]) -> Vec<DeviceId> {
    let k = graph.node(n).op.kind();
    devices
        .iter()
        .copied()
        .filter(|&d| supports(topo, d, k))
        .collect()
}

/// Upward ranks: mean compute + max over successors of (mean move + rank).
fn upward_ranks(
    graph: &Graph,
    topo: &Topology,
    cost: &dyn CostModel,
    devices: &[DeviceId],
) -> Vec<Seconds> {
    let mut rank = vec![0.0; graph.nodes.len()];
    for n in graph.topo_order().into_iter().rev() {
        let node = graph.node(n);
        let el = eligible(graph, topo, n, devices);
        let dims = graph.dims(n);
        let w = if el.is_empty() {
            0.0
        } else {
            el.iter()
                .map(|&d| cost.predict_compute(d, &node.op, dims).mean + cost.predict_sync(d).mean)
                .sum::<f64>()
                / el.len() as f64
        };
        let bytes = graph.tensor(node.output).bytes();
        let mut mv = 0.0;
        let mut cnt = 0usize;
        for &a in devices {
            for &b in devices {
                if a != b {
                    mv += cost
                        .predict_move(topo, Location::Device(a), Location::Device(b), bytes)
                        .mean;
                    cnt += 1;
                }
            }
        }
        let mv = if cnt > 0 { mv / cnt as f64 } else { 0.0 };
        let succ = graph
            .successors(n)
            .iter()
            .map(|s| mv + rank[s.0 as usize])
            .fold(0.0, f64::max);
        rank[n.0 as usize] = w + succ;
    }
    rank
}

/// Raw HEFT (no admission). `decision` is `Forced`; the baseline field is
/// the best single-device plan when one exists, else the HEFT plan itself.
pub(crate) fn heft(
    graph: &Graph,
    topo: &Topology,
    cost: &dyn CostModel,
    devices: &[DeviceId],
    pinned: &BTreeMap<NodeId, DeviceId>,
    policy: &AdmissionPolicy,
) -> Result<Plan> {
    if devices.is_empty() {
        return Err(Error::NoDevices("no device to schedule on".into()));
    }
    for (n, d) in pinned {
        if n.0 as usize >= graph.nodes.len() {
            return Err(Error::InvalidArgument(format!("pinned unknown node {n}")));
        }
        if !devices.contains(d) {
            return Err(Error::InvalidArgument(format!(
                "{n} is pinned to {d}, which is not usable"
            )));
        }
        if !supports(topo, *d, graph.node(*n).op.kind()) {
            return Err(Error::Unsupported(format!(
                "{n} pinned to {d}: op unsupported"
            )));
        }
    }
    let rank = upward_ranks(graph, topo, cost, devices);
    let mut sim = Sim::new(graph, topo, cost);
    let mut remaining: BTreeSet<NodeId> = graph.topo_order().into_iter().collect();
    while !remaining.is_empty() {
        // Ready nodes (all predecessors placed); highest rank, then lowest id.
        let next = remaining
            .iter()
            .copied()
            .filter(|&n| graph.predecessors(n).iter().all(|p| sim.is_placed(*p)))
            .max_by(|a, b| {
                rank[a.0 as usize]
                    .total_cmp(&rank[b.0 as usize])
                    .then(b.cmp(a))
            })
            .ok_or_else(|| Error::Internal("no ready node (cycle?)".into()))?;
        remaining.remove(&next);
        let choices = match pinned.get(&next) {
            Some(d) => vec![*d],
            None => eligible(graph, topo, next, devices),
        };
        let mut best = None;
        for d in choices {
            let t = sim.tentative(next, d);
            if best
                .as_ref()
                .is_none_or(|b: &super::sim::Tentative| t.finish < b.finish)
            {
                best = Some(t);
            }
        }
        let t = best.ok_or_else(|| {
            Error::Unsupported(format!(
                "no usable device supports {} ({next})",
                graph.node(next).op.kind().name()
            ))
        })?;
        sim.commit(next, t);
    }
    let mut plan = sim.finish(policy.fixed(true, DecisionReason::Forced));
    let base = best_single(graph, topo, cost, devices);
    plan.baseline = match &base {
        Some(b) => b.baseline.clone(),
        None => Baseline {
            device: plan
                .placements
                .first()
                .map(|p| p.device)
                .unwrap_or(devices[0]),
            makespan: plan.makespan,
        },
    };
    if let Some(b) = &base {
        let c = offload_candidate(graph, &plan, b, cost);
        plan.decision = forced_decision(policy, c);
    }
    Ok(plan)
}

/// A `Forced` decision that still records the candidate for reporting.
pub(crate) fn forced_decision(policy: &AdmissionPolicy, c: OffloadCandidate) -> AdmissionDecision {
    AdmissionDecision {
        admitted: true,
        reason: DecisionReason::Forced,
        net_mean: c.net_mean(),
        net_lcb: c.net_lcb(policy.z),
        threshold: policy.delta,
        candidate: c,
    }
}

/// Net-margin decomposition of `hetero` against `baseline` along the
/// hetero critical path (identity: net_mean == B - P).
pub(crate) fn offload_candidate(
    graph: &Graph,
    hetero: &Plan,
    baseline: &Plan,
    cost: &dyn CostModel,
) -> OffloadCandidate {
    let primary = baseline.baseline.device;
    let path = critical_path(graph, hetero, cost);
    // Receivers of each host upload, to classify redundant re-uploads.
    let mut receivers: BTreeMap<crate::types::TensorId, BTreeSet<DeviceId>> = BTreeMap::new();
    for t in &hetero.transfers {
        if let (Location::Host, Location::Device(d)) = (t.from, t.to) {
            receivers.entry(t.tensor).or_default().insert(d);
        }
    }
    let zero = Prediction {
        mean: 0.0,
        std: 0.0,
        samples: u32::MAX,
    };
    let (mut prim, mut sec, mut xfer, mut red) = (zero, zero, zero, zero);
    let mut sync_std = 0.0;
    for item in &path {
        match *item {
            PathItem::Compute(n) => {
                let p = &hetero.placements[n.0 as usize];
                if p.device == primary {
                    prim = prim.plus(p.predicted);
                } else {
                    sec = sec.plus(p.predicted);
                }
                sync_std += cost.predict_sync(p.device).std;
            }
            PathItem::Move(i) => {
                let t = &hetero.transfers[i];
                let redundant = match (t.from, t.to) {
                    (Location::Host, Location::Device(d)) => {
                        let r = &receivers[&t.tensor];
                        let keeper = if r.contains(&primary) {
                            primary
                        } else {
                            *r.iter().next().unwrap_or(&d)
                        };
                        r.len() > 1 && d != keeper
                    }
                    _ => false,
                };
                if redundant {
                    red = red.plus(t.predicted);
                } else {
                    xfer = xfer.plus(t.predicted);
                }
            }
        }
    }
    let b = baseline.makespan;
    let p = hetero.makespan.mean;
    // Sync, queue waits and slack: whatever the path holds beyond compute
    // and moves (keeps the identity exact by construction).
    let sync_mean = p - prim.mean - sec.mean - xfer.mean - red.mean;
    OffloadCandidate {
        t_saved: Prediction {
            mean: b.mean - prim.mean,
            std: b.std + prim.std,
            samples: b.samples.min(prim.samples),
        },
        t_secondary: sec,
        t_transfer: xfer,
        t_sync: Prediction {
            mean: sync_mean,
            std: sync_std,
            samples: u32::MAX,
        },
        t_redundant: red,
    }
}

/// Descendant sets (by node index).
fn reach(graph: &Graph) -> Vec<BTreeSet<usize>> {
    let n = graph.nodes.len();
    let mut desc: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for v in (0..n).rev() {
        let mut s = BTreeSet::new();
        for succ in graph.successors(NodeId(v as u32)) {
            let i = succ.0 as usize;
            s.insert(i);
            s.extend(desc[i].iter().copied());
        }
        desc[v] = s;
    }
    desc
}

/// The node to split off for `ForceHeterogeneous`: the heaviest node that
/// has an independent peer (no path either way); a chain falls back to the
/// heaviest node. Returns (node, best second device).
pub(crate) fn split_choice(
    graph: &Graph,
    topo: &Topology,
    cost: &dyn CostModel,
    plan: &Plan,
    devices: &[DeviceId],
) -> Option<(NodeId, DeviceId)> {
    let used = plan.placements.first()?.device;
    let desc = reach(graph);
    let n = graph.nodes.len();
    let weight = |v: usize| {
        let node = &graph.nodes[v];
        cost.predict_compute(used, &node.op, graph.dims(node.id))
            .mean
    };
    let independent =
        |v: usize| (0..n).any(|u| u != v && !desc[v].contains(&u) && !desc[u].contains(&v));
    let second_for = |v: usize| {
        let node = &graph.nodes[v];
        devices
            .iter()
            .copied()
            .filter(|&d| d != used && supports(topo, d, node.op.kind()))
            .min_by(|a, b| {
                let pa = cost.predict_compute(*a, &node.op, graph.dims(node.id)).mean;
                let pb = cost.predict_compute(*b, &node.op, graph.dims(node.id)).mean;
                pa.total_cmp(&pb).then(a.cmp(b))
            })
    };
    let pick = |filter_indep: bool| {
        (0..n)
            .filter(|&v| !filter_indep || independent(v))
            .filter(|&v| second_for(v).is_some())
            .max_by(|&a, &b| weight(a).total_cmp(&weight(b)).then(b.cmp(&a)))
    };
    let v = pick(true).or_else(|| pick(false))?;
    Some((NodeId(v as u32), second_for(v)?))
}
