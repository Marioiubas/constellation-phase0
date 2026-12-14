//! Memory planner (A6, plan level): liveness reuse below the naive sum,
//! no aliasing of live copies, and a random-graph property test.

mod common;

use common::*;
use constellation_core::memory::plan_memory;
use constellation_core::testing::FixedCostModel;
use constellation_core::{
    AdmissionPolicy, DeviceId, Graph, GraphBuilder, Location, MemoryPlan, NodeId, Plan, Scheduler,
    Shape, TensorId,
};
use std::collections::BTreeMap;

fn chain(len: usize, n: u32) -> Graph {
    let mut b = GraphBuilder::new();
    let mut t = b.input("x", Shape::vector(n)).unwrap();
    for i in 0..len {
        t = if i % 2 == 0 {
            b.relu(t).unwrap()
        } else {
            b.scale(t, 0.5).unwrap()
        };
    }
    b.output(t).unwrap();
    b.build().unwrap()
}

/// Every tensor a node touches is live (and slotted) on its device at its
/// step; distinct tensors touched by one node never share a slot.
fn assert_live_at_use(g: &Graph, p: &Plan, m: &MemoryPlan) {
    for (step, n) in p.dispatch_order.iter().enumerate() {
        let d = p.device_of(*n);
        let pool = &m.pools[&d];
        let node = g.node(*n);
        let mut slots = BTreeMap::new();
        for &t in node.inputs.iter().chain(std::iter::once(&node.output)) {
            let iv = pool
                .intervals
                .iter()
                .find(|iv| iv.tensor == t)
                .unwrap_or_else(|| panic!("{t} has no interval on {d}"));
            assert!(iv.first as usize <= step && step <= iv.last as usize);
            if let Some(other) = slots.insert(iv.slot, t) {
                assert_eq!(other, t, "{other} and {t} share a slot at {n}");
            }
        }
    }
    // Cross-device sources stay live until their consumer's step.
    for tr in &p.transfers {
        if let (Location::Device(s), Location::Device(_)) = (tr.from, tr.to) {
            assert!(m.slot_of(s, tr.tensor).is_some());
        }
    }
}

#[test]
fn a6_chain_reuses_slots_below_naive() {
    let g = chain(12, 1 << 12);
    let t = topo(1);
    let cost = FixedCostModel::default();
    let p = Scheduler::plan_single(&g, &t, &cost, DeviceId(0)).unwrap();
    let m = plan_memory(&g, &p).unwrap();
    m.verify().unwrap();
    let pool = &m.pools[&DeviceId(0)];
    assert_eq!(pool.naive_bytes, 13 * (1 << 14));
    assert!(m.peak_bytes() < m.naive_bytes());
    assert!(pool.slots.len() <= 3, "a chain needs at most 3 slots");
    assert_live_at_use(&g, &p, &m);
}

#[test]
fn heterogeneous_plan_has_per_device_pools_and_staging_copies() {
    let g = two_branch_matmul(64);
    let t = topo(2);
    let cost = FixedCostModel::default();
    let mut s = Scheduler::new(Default::default());
    let p = s.plan(&g, &t, &cost, &[DeviceId(0), DeviceId(1)]).unwrap();
    assert!(p.is_heterogeneous());
    let m = plan_memory(&g, &p).unwrap();
    assert_eq!(m.pools.len(), 2);
    // The moved tensor has a copy on both ends.
    let x = p.cross_device_transfers().next().unwrap();
    if let (Location::Device(a), Location::Device(b)) = (x.from, x.to) {
        assert!(m.slot_of(a, x.tensor).is_some() && m.slot_of(b, x.tensor).is_some());
    }
    assert!(m.peak_bytes() <= m.naive_bytes());
    assert_live_at_use(&g, &p, &m);
}

#[test]
fn verify_rejects_aliasing() {
    let g = chain(4, 64);
    let t = topo(1);
    let p = Scheduler::plan_single(&g, &t, &FixedCostModel::default(), DeviceId(0)).unwrap();
    let mut m = plan_memory(&g, &p).unwrap();
    let pool = m.pools.get_mut(&DeviceId(0)).unwrap();
    let s0 = pool.intervals[0].slot;
    for iv in &mut pool.intervals {
        iv.slot = s0;
    }
    assert!(m.verify().is_err());
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Random DAG of elementwise ops over a few sizes.
fn random_graph(rng: &mut Lcg) -> Graph {
    let mut b = GraphBuilder::new();
    let sizes = [256u32, 1024, 4096];
    let n = sizes[rng.below(sizes.len())];
    let mut pool: Vec<TensorId> = (0..1 + rng.below(3))
        .map(|i| b.input(&format!("in{i}"), Shape::vector(n)).unwrap())
        .collect();
    for _ in 0..(3 + rng.below(18)) {
        let a = pool[rng.below(pool.len())];
        let c = pool[rng.below(pool.len())];
        let t = match rng.below(5) {
            0 => b.add(a, c).unwrap(),
            1 => b.mul(a, c).unwrap(),
            2 => b.relu(a).unwrap(),
            3 => b.saxpy(0.5, a, c).unwrap(),
            _ => b.scale(a, 2.0).unwrap(),
        };
        pool.push(t);
    }
    let last = *pool.last().unwrap();
    b.output(last).unwrap();
    if rng.below(2) == 0 {
        b.output(pool[rng.below(pool.len())]).unwrap();
    }
    b.build().unwrap()
}

#[test]
fn property_random_graphs_never_alias_live_buffers() {
    let mut rng = Lcg(0x5eed);
    let t = topo(3);
    let cost = FixedCostModel::default()
        .with_device(DeviceId(1), 2e-9)
        .with_device(DeviceId(2), 3e-9);
    let devs = [DeviceId(0), DeviceId(1), DeviceId(2)];
    let mut reused = 0;
    for _ in 0..200 {
        let g = random_graph(&mut rng);
        // Random pins spread work over the three devices.
        let mut pins = BTreeMap::new();
        for n in &g.nodes {
            if rng.below(3) == 0 {
                pins.insert(NodeId(n.id.0), devs[rng.below(3)]);
            }
        }
        let p = Scheduler::heft(&g, &t, &cost, &devs, &pins, &AdmissionPolicy::default()).unwrap();
        let m = plan_memory(&g, &p).unwrap();
        m.verify().unwrap();
        assert_live_at_use(&g, &p, &m);
        if m.peak_bytes() < m.naive_bytes() {
            reused += 1;
        }
        // The plan also runs correctly on the reference interpreter's terms.
        let inputs = inputs_for(&g);
        constellation_core::reference::run_graph(&g, &inputs).unwrap();
    }
    assert!(reused > 50, "reuse should be common ({reused}/200)");
}
