"""Fault tolerance through the Python API: an injected device failure or
hang mid-graph quarantines the device, re-executes on the remaining devices
and still returns the reference result."""

from __future__ import annotations

import threading
import time

import pytest

import constellation as cst
from conftest import two_branch_graph, two_branch_inputs

# devices with only_backends=["cpu"]: 0 = real cpu, 1 = "slow", 2 = "slower"
PINNED = {0: 1, 1: 1, 2: 2, 3: 2}


@pytest.mark.parametrize("mode", ["fail", "hang"])
def test_fault_mid_graph_recovers(mode):
    rt = cst.Runtime(only_backends=["cpu"], virtual_cpus="slow:2,slower:3",
                     inject_fault=f"1:1:{mode}", timeout_s=1.0)
    assert len(rt.devices()) == 3
    n = 24
    g = two_branch_graph(n)
    inputs = two_branch_inputs(n, seed=3)
    ref = cst.reference_run(g, inputs)["y"]
    res = rt.run(g, inputs, mode="hetero", pinned=PINNED)
    assert cst.allclose(res.outputs["y"], ref, 1e-4, 1e-5)
    faults = res.report["faults"]
    assert faults and faults[0]["device"] == 1
    assert faults[0]["new_generation"] > faults[0]["old_generation"]
    assert faults[0]["reexecuted"], faults
    assert 1 in rt.quarantined()
    if mode == "hang":
        assert res.report["stale_rejected"] >= 1 or res.report["abandoned"] >= 1
    # The quarantined device is excluded from later runs ...
    res2 = rt.run(g, inputs, mode="hetero")
    assert 1 not in res2.devices_used
    assert cst.allclose(res2.outputs["y"], ref, 1e-4, 1e-5)
    # ... until an operator restores it.
    rt.restore(1)
    assert 1 not in rt.quarantined()


def test_bad_fault_spec():
    with pytest.raises(cst.ConstellationError):
        cst.Runtime(only_backends=["cpu"], inject_fault="7:0:fail")
    with pytest.raises(cst.ConstellationError):
        cst.Runtime(only_backends=["cpu"], inject_fault="0:0:explode")


def test_devices_used_are_the_executed_ones_after_recovery():
    rt = cst.Runtime(only_backends=["cpu"], virtual_cpus="slow:2", inject_fault="1:1:fail")
    g = two_branch_graph(16)
    res = rt.run(g, two_branch_inputs(16, seed=3), mode="single:1")
    assert res.report["faults"]
    assert 0 in res.devices_used
    assert res.devices_used == sorted({n["device"] for n in res.report["nodes"]})


def test_waiting_for_a_runtime_lock_releases_the_gil():
    """While a run hangs in one thread, a second one asking for the runtime's
    state must not freeze every other Python thread."""
    rt = cst.Runtime(only_backends=["cpu"], virtual_cpus="slow:2",
                     inject_fault="1:0:hang", timeout_s=1.0)
    g, inputs = two_branch_graph(16), two_branch_inputs(16, seed=3)
    runner = threading.Thread(target=lambda: rt.run(g, inputs, mode="single:1"))
    asker = threading.Thread(target=lambda: (rt.quarantined(), rt.devices(), rt.cost_report()))
    runner.start()
    time.sleep(0.2)
    asker.start()
    worst, last = 0.0, time.perf_counter()
    while runner.is_alive() or asker.is_alive():
        time.sleep(0.01)
        now = time.perf_counter()
        worst, last = max(worst, now - last), now
    runner.join()
    asker.join()
    assert worst < 0.5, f"heartbeat froze for {worst:.2f} s"
