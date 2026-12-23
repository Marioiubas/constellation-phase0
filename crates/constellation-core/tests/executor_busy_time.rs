//! Busy time fed to the clock-state tracker must sit where the work ran,
//! not where the host collected it.

mod common;

use constellation_core::clock_state::HeatParams;
use constellation_core::{
    DeviceId, DeviceKind, GraphBuilder, NodeId, RunOptions, Runtime, RuntimeConfig, Shape,
};
use std::collections::BTreeMap;

#[test]
fn launches_collected_in_a_burst_keep_their_busy_time() {
    // dev0 runs one 2 s launch; dev1 runs five 30 ms launches meanwhile. The
    // long gap leaves room for sleeps that overrun on a busy machine.
    // dev0 is drained first, so dev1's five completions are all collected
    // together, long after they happened.
    let devs = vec![
        common::ref_dev("slow", DeviceKind::Cpu, 2000),
        common::ref_dev("fast", DeviceKind::Cpu, 30),
    ];
    let rt = Runtime::from_devices(devs, Vec::new(), RuntimeConfig::default()).unwrap();
    let fast = DeviceId(1);
    rt.set_heat_params(
        fast,
        HeatParams {
            cap: 10.0,
            threshold: 5.0,
            leak: 0.0,
            settle: 0.05,
        },
    );
    let mut g = GraphBuilder::new();
    let x = g.input("x", Shape::vector(16)).unwrap();
    for _ in 0..6 {
        let o = g.relu(x).unwrap();
        g.output(o).unwrap();
    }
    let g = g.build().unwrap();
    let pinned: BTreeMap<NodeId, DeviceId> = (0..6)
        .map(|i| (NodeId(i), DeviceId(u32::from(i > 0))))
        .collect();
    let opts = RunOptions {
        pinned,
        ..Default::default()
    };
    rt.run_with(&g, &common::inputs_for(&g), &opts).unwrap();
    let h = rt.device_heat(fast).unwrap();
    assert!(
        h.h > 0.140,
        "dev1 was busy 150 ms, tracker saw {:.3} s",
        h.h
    );
    let idle = h.at - h.last_busy;
    assert!(
        idle > 0.150,
        "dev1 finished ~1.8 s before the run ended, tracker says {idle:.3} s"
    );
}
