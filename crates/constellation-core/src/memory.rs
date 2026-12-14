//! Memory planner: liveness-based buffer reuse per device.
//!
//! Model: each device gets a pool of *slots* (one device buffer each, whole
//! buffer per tensor, offset 0 — kernels never see offsets). A tensor copy
//! resident on device d (produced there or transferred in) occupies one
//! slot from its definition step to its last use on d, where "use" includes
//! being read by a node on d, being the source of an outbound transfer, and
//! being downloaded as a graph output. Steps are positions in
//! `Plan::dispatch_order` (inputs/transfers are placed at the step of their
//! first consumer). Slots are reused best-fit (smallest free slot with
//! `bytes >= need`; otherwise a new slot).
//!
//! Executor invariant: a slot may be rebound to a new tensor only after
//! every submission and transfer that reads its previous tensor has
//! completed. Steps are a GLOBAL order but devices run concurrently and
//! `Device::write/read` are not queue-ordered, so the in-order-queue argument
//! alone is insufficient: the executor keeps a release fence per slot (all
//! tickets and outbound reads consuming the slot's current tensor) and waits
//! on it before any `write` into the slot or any launch rebinding it.
//!
//! Guarantees checked by [`MemoryPlan::verify`]: no two tensor copies whose
//! live intervals overlap share a slot; `peak_bytes <= naive_bytes`.

use crate::error::Result;
use crate::graph::Graph;
use crate::scheduler::Plan;
use crate::types::{DeviceId, TensorId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[path = "memory_plan.rs"]
mod imp;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SlotId(pub u32);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Slot {
    pub id: SlotId,
    pub bytes: u64,
}

/// Live interval of one tensor copy on one device, in dispatch steps
/// (inclusive).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Interval {
    pub tensor: TensorId,
    pub slot: SlotId,
    pub bytes: u64,
    pub first: u32,
    pub last: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct DevicePool {
    pub slots: Vec<Slot>,
    pub intervals: Vec<Interval>,
    /// Sum of slot sizes (what the executor allocates).
    pub peak_bytes: u64,
    /// Sum of all tensor copies' sizes (one buffer per tensor, no reuse).
    pub naive_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct MemoryPlan {
    pub pools: BTreeMap<DeviceId, DevicePool>,
}

impl MemoryPlan {
    /// Slot holding `tensor` on `device`, if resident there.
    pub fn slot_of(&self, device: DeviceId, tensor: TensorId) -> Option<SlotId> {
        self.pools
            .get(&device)?
            .intervals
            .iter()
            .find(|iv| iv.tensor == tensor)
            .map(|iv| iv.slot)
    }

    pub fn peak_bytes(&self) -> u64 {
        self.pools.values().map(|p| p.peak_bytes).sum()
    }

    pub fn naive_bytes(&self) -> u64 {
        self.pools.values().map(|p| p.naive_bytes).sum()
    }

    /// Check the no-aliasing guarantee and slot sizing.
    pub fn verify(&self) -> Result<()> {
        use crate::error::Error;
        for (dev, pool) in &self.pools {
            for (i, a) in pool.intervals.iter().enumerate() {
                let slot =
                    pool.slots.iter().find(|s| s.id == a.slot).ok_or_else(|| {
                        Error::Internal(format!("{dev}: {} has no slot", a.tensor))
                    })?;
                if slot.bytes < a.bytes {
                    return Err(Error::Internal(format!(
                        "{dev}: slot too small for {}",
                        a.tensor
                    )));
                }
                for b in &pool.intervals[i + 1..] {
                    if a.slot == b.slot && a.first <= b.last && b.first <= a.last {
                        return Err(Error::Internal(format!(
                            "{dev}: {} and {} alias live in slot {}",
                            a.tensor, b.tensor, a.slot.0
                        )));
                    }
                }
            }
            if pool.peak_bytes > pool.naive_bytes {
                return Err(Error::Internal(format!("{dev}: peak exceeds naive")));
            }
        }
        Ok(())
    }
}

/// Build the memory plan for `plan`.
pub fn plan_memory(graph: &Graph, plan: &Plan) -> Result<MemoryPlan> {
    imp::plan(graph, plan)
}
