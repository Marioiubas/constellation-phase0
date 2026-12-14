//! A6 on real hardware: liveness-based buffer reuse keeps the peak
//! allocation below the naive one-buffer-per-tensor sum, never aliases
//! live buffers, and the results stay correct on the Metal GPU and in a
//! heterogeneous Metal + CPU run.

use constellation_core::memory::plan_memory;
use constellation_core::{
    DeviceId, Graph, Location, MemoryPlan, Plan, RunOptions, Runtime, RuntimeConfig, ScheduleMode,
};
use constellation_integration::*;
use std::collections::BTreeMap;

/// Every tensor a node touches is live and slotted on its device at its
/// step, and distinct tensors touched by one node never share a slot; two
/// intervals sharing a slot never overlap in time.
fn assert_no_live_aliasing(g: &Graph, p: &Plan, m: &MemoryPlan) {
    for (step, n) in p.dispatch_order.iter().enumerate() {
        let pool = &m.pools[&p.device_of(*n)];
        let node = g.node(*n);
        let mut slots = BTreeMap::new();
        for &t in node.inputs.iter().chain(std::iter::once(&node.output)) {
            let iv = pool
                .intervals
                .iter()
                .find(|iv| iv.tensor == t)
                .unwrap_or_else(|| panic!("{t} not resident at {n}"));
            assert!(iv.first as usize <= step && step <= iv.last as usize);
            if let Some(other) = slots.insert(iv.slot, t) {
                assert_eq!(other, t, "{other} and {t} alias at {n}");
            }
        }
    }
    for pool in m.pools.values() {
        for (i, a) in pool.intervals.iter().enumerate() {
            for b in &pool.intervals[i + 1..] {
                if a.slot == b.slot && a.tensor != b.tensor {
                    let disjoint = a.last < b.first || b.last < a.first;
                    assert!(disjoint, "live overlap in {:?}: {a:?} / {b:?}", a.slot);
                }
            }
        }
    }
    for tr in &p.transfers {
        if let (Location::Device(s), Location::Device(_)) = (tr.from, tr.to) {
            assert!(m.slot_of(s, tr.tensor).is_some());
        }
    }
}

#[test]
fn a6_metal_chain_reuses_buffers_below_naive() {
    let Some(m) = metal() else { return };
    let rt = Runtime::from_devices(vec![m], Vec::new(), RuntimeConfig::default()).unwrap();
    let g = chain(24, 1 << 16);
    let inputs = inputs_for(&g);
    let opts = RunOptions::default();
    let plan = rt.plan(&g, &opts).unwrap();
    let mem = plan_memory(&g, &plan).unwrap();
    assert_no_live_aliasing(&g, &plan, &mem);
    let pool = &mem.pools[&DeviceId(0)];
    assert!(pool.peak_bytes < pool.naive_bytes);
    let r = rt.run_with(&g, &inputs, &opts).unwrap();
    eprintln!(
        "Metal chain: peak {} B vs naive {} B ({} slots for {} tensors)",
        r.report.peak_bytes,
        r.report.naive_bytes,
        pool.slots.len(),
        pool.intervals.len()
    );
    assert!(r.report.peak_bytes < r.report.naive_bytes);
    assert!(
        r.report.peak_bytes * 4 <= r.report.naive_bytes,
        "weak reuse"
    );
    assert_matches_reference(&g, &inputs, &r.outputs);
}

#[test]
fn a6_heterogeneous_plan_reuses_and_never_aliases() {
    let Some(m) = metal() else { return };
    let rt = Runtime::from_devices(vec![m, cpu()], Vec::new(), RuntimeConfig::default()).unwrap();
    let g = branchy(6, 128);
    let inputs = inputs_for(&g);
    let opts = RunOptions {
        mode: Some(ScheduleMode::ForceHeterogeneous),
        ..Default::default()
    };
    let plan = rt.plan(&g, &opts).unwrap();
    assert!(plan.is_heterogeneous());
    let mem = plan_memory(&g, &plan).unwrap();
    assert_no_live_aliasing(&g, &plan, &mem);
    let r = rt.run_with(&g, &inputs, &opts).unwrap();
    eprintln!(
        "hetero: peak {} B vs naive {} B",
        r.report.peak_bytes, r.report.naive_bytes
    );
    assert!(r.report.peak_bytes < r.report.naive_bytes);
    assert_matches_reference(&g, &inputs, &r.outputs);
}
