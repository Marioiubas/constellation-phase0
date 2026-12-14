//! Liveness analysis and best-fit slot assignment (see `memory` docs).

use super::{DevicePool, Interval, MemoryPlan, Slot, SlotId};
use crate::error::{Error, Result};
use crate::graph::Graph;
use crate::scheduler::Plan;
use crate::topology::Location;
use crate::types::{DeviceId, TensorId};
use std::collections::BTreeMap;

/// Live range of one tensor copy on one device, in dispatch steps.
#[derive(Debug, Clone, Copy)]
struct Live {
    first: u32,
    last: u32,
    bytes: u64,
}

impl Live {
    fn touch(&mut self, step: u32) {
        self.first = self.first.min(step);
        self.last = self.last.max(step);
    }
}

/// Step used for output downloads (after every node).
fn end_step(plan: &Plan) -> u32 {
    plan.dispatch_order.len() as u32
}

/// Per-device tensor-copy live ranges implied by `plan`.
fn liveness(graph: &Graph, plan: &Plan) -> Result<BTreeMap<DeviceId, BTreeMap<TensorId, Live>>> {
    if plan.placements.len() != graph.nodes.len() {
        return Err(Error::InvalidArgument(format!(
            "plan has {} placements for {} nodes",
            plan.placements.len(),
            graph.nodes.len()
        )));
    }
    let mut step_of = vec![u32::MAX; graph.nodes.len()];
    for (i, n) in plan.dispatch_order.iter().enumerate() {
        let slot = step_of
            .get_mut(n.0 as usize)
            .ok_or_else(|| Error::InvalidArgument(format!("dispatch of unknown {n}")))?;
        *slot = i as u32;
    }
    if step_of.contains(&u32::MAX) {
        return Err(Error::InvalidArgument(
            "dispatch order does not cover every node".into(),
        ));
    }
    let mut live: BTreeMap<DeviceId, BTreeMap<TensorId, Live>> = BTreeMap::new();
    let mut touch = |d: DeviceId, t: TensorId, step: u32| {
        let bytes = graph.tensor(t).bytes();
        live.entry(d)
            .or_default()
            .entry(t)
            .and_modify(|l| l.touch(step))
            .or_insert(Live {
                first: step,
                last: step,
                bytes,
            });
    };
    // First consumer step of tensor t on device d (for moved-in copies and
    // the read leg of outbound transfers).
    let first_use_on = |t: TensorId, d: DeviceId| -> Option<u32> {
        graph
            .consumers(t)
            .into_iter()
            .filter(|c| plan.device_of(*c) == d)
            .map(|c| step_of[c.0 as usize])
            .min()
    };
    for n in &plan.dispatch_order {
        let d = plan.device_of(*n);
        let step = step_of[n.0 as usize];
        let node = graph.node(*n);
        touch(d, node.output, step);
        for &t in &node.inputs {
            touch(d, t, step);
        }
    }
    let end = end_step(plan);
    for tr in &plan.transfers {
        match (tr.from, tr.to) {
            (Location::Device(s), Location::Device(d)) => {
                let step = first_use_on(tr.tensor, d).unwrap_or(end);
                touch(s, tr.tensor, step);
            }
            (Location::Device(s), Location::Host) => touch(s, tr.tensor, end),
            _ => {}
        }
    }
    Ok(live)
}

/// Best-fit assignment of live ranges to slots on one device.
fn assign(ranges: &BTreeMap<TensorId, Live>) -> DevicePool {
    let mut order: Vec<(TensorId, Live)> = ranges.iter().map(|(t, l)| (*t, *l)).collect();
    order.sort_by_key(|(t, l)| (l.first, *t));
    let mut slots: Vec<Slot> = Vec::new();
    // slot index -> last step of its current occupant (None = never used).
    let mut busy_until: Vec<u32> = Vec::new();
    let mut intervals = Vec::new();
    let mut naive = 0u64;
    for (t, l) in order {
        naive += l.bytes;
        let free = |i: usize| busy_until[i] < l.first;
        let fit = (0..slots.len())
            .filter(|&i| free(i) && slots[i].bytes >= l.bytes)
            .min_by_key(|&i| (slots[i].bytes, i));
        let idx = match fit {
            Some(i) => i,
            None => {
                // Grow the largest free slot rather than add a new one.
                let grow = (0..slots.len())
                    .filter(|&i| free(i))
                    .max_by_key(|&i| (slots[i].bytes, usize::MAX - i));
                match grow {
                    Some(i) => {
                        slots[i].bytes = l.bytes;
                        i
                    }
                    None => {
                        slots.push(Slot {
                            id: SlotId(slots.len() as u32),
                            bytes: l.bytes,
                        });
                        busy_until.push(0);
                        slots.len() - 1
                    }
                }
            }
        };
        busy_until[idx] = l.last;
        intervals.push(Interval {
            tensor: t,
            slot: slots[idx].id,
            bytes: l.bytes,
            first: l.first,
            last: l.last,
        });
    }
    let peak = slots.iter().map(|s| s.bytes).sum();
    DevicePool {
        slots,
        intervals,
        peak_bytes: peak,
        naive_bytes: naive,
    }
}

pub(crate) fn plan(graph: &Graph, plan: &Plan) -> Result<MemoryPlan> {
    let live = liveness(graph, plan)?;
    let pools = live.iter().map(|(d, r)| (*d, assign(r))).collect();
    let mp = MemoryPlan { pools };
    mp.verify()?;
    Ok(mp)
}
