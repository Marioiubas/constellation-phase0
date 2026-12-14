"""Runtime: device enumeration, single-device and heterogeneous runs,
planning and admission, calibration and the cost-model report."""

from __future__ import annotations

import pytest

import constellation as cst
from conftest import ON_APPLE_SILICON, two_branch_graph, two_branch_inputs

RTOL, ATOL = 1e-3, 1e-4  # graph-level: matmul (k<=128) + softmax on GPUs with FMA


def test_devices_and_backend_status(rt):
    devs = rt.devices()
    assert devs and [d["id"] for d in devs] == list(range(len(devs)))
    kinds = {d["kind"] for d in devs}
    assert "Cpu" in kinds and "Virtual" in kinds
    for d in devs:
        assert d["op_names"], d
        assert d["quarantined"] is False
    status = {s["kind"]: s for s in rt.backend_status()}
    assert set(status) == {"Cpu", "Metal", "Cuda", "Hip", "LevelZero", "Vulkan", "D3d12"}
    assert status["Cpu"]["available"]
    if ON_APPLE_SILICON:
        # Honesty check: these backends cannot run on this Mac and must say so.
        for k in ("Cuda", "Hip", "LevelZero", "D3d12"):
            assert not status[k]["available"] and status[k]["detail"], status[k]
        metal = [d for d in devs if d["backend"] == "Metal"]
        assert metal, f"Metal must be available on Apple Silicon: {status['Metal']}"
        assert metal[0]["unified_memory"]


def test_device_handle_repr(rt):
    h = rt.device(0)
    assert h.id == 0 and h.info["name"]
    with pytest.raises(cst.ConstellationError):
        rt.device(999)


@pytest.mark.parametrize("n", [16, 48])
def test_each_device_single_mode_matches_reference(rt, n):
    g = two_branch_graph(n)
    inputs = two_branch_inputs(n)
    ref = cst.reference_run(g, inputs)["y"]
    for d in rt.devices():
        res = rt.run(g, inputs, mode=f"single:{d['id']}")
        assert res.devices_used == [d["id"]]
        assert cst.allclose(res.outputs["y"], ref, RTOL, ATOL), (d["name"], cst.max_abs_diff(res.outputs["y"], ref))


def test_forced_heterogeneous_run_matches_reference(rt):
    n = 64
    g = two_branch_graph(n)
    inputs = two_branch_inputs(n, seed=11)
    ref = cst.reference_run(g, inputs)["y"]
    res = rt.run(g, inputs, mode="hetero")
    assert res.heterogeneous and len(res.devices_used) >= 2
    assert cst.allclose(res.outputs["y"], ref, RTOL, ATOL)
    # A heterogeneous plan must move data between devices and price it.
    assert res.report["transfers"]
    outputs, report = res  # tuple unpacking contract
    assert set(outputs) == {"y"} and report is res.report


def test_pinned_metal_plus_cpu_heterogeneous(rt, metal_id):
    if metal_id is None:
        if ON_APPLE_SILICON:
            pytest.fail("Metal unavailable on Apple Silicon")
        pytest.skip("no Metal device on this machine")
    cpu_id = rt.find_devices(backend="cpu", kind="cpu")[0]
    n = 96
    g = two_branch_graph(n)
    inputs = two_branch_inputs(n, seed=21)
    ref = cst.reference_run(g, inputs)["y"]
    # nodes: 0 a@b, 1 relu, 2 c@d, 3 softmax, 4 add
    pinned = {0: metal_id, 1: metal_id, 2: cpu_id, 3: cpu_id}
    res = rt.run(g, inputs, mode="hetero", pinned=pinned)
    used = set(res.devices_used)
    assert {metal_id, cpu_id} <= used
    placements = {p["node"]: p["device"] for p in res.plan["placements"]}
    assert placements[0] == metal_id and placements[2] == cpu_id
    assert cst.allclose(res.outputs["y"], ref, RTOL, ATOL), cst.max_abs_diff(res.outputs["y"], ref)
    rows = {r["device"]: r for r in res.device_table()}
    assert rows[metal_id]["nodes"] >= 2 and rows[cpu_id]["nodes"] >= 2


def test_tiny_graph_offload_is_declined(rt):
    g = two_branch_graph(2)
    plan = rt.plan(g, mode="auto")
    dec = plan["decision"]
    assert dec["admitted"] is False
    assert dec["reason"] in {"below_delta", "hysteresis"}
    assert dec["net_lcb"] <= dec["threshold"]
    assert len({p["device"] for p in plan["placements"]}) == 1
    # dispatch order is a permutation of the nodes
    assert sorted(plan["dispatch_order"]) == list(range(len(g.nodes)))


def test_restricting_devices(rt):
    cpu_id = rt.find_devices(backend="cpu", kind="cpu")[0]
    g = two_branch_graph(8)
    res = rt.run(g, two_branch_inputs(8), devices=[cpu_id])
    assert res.devices_used == [cpu_id]


def test_calibration_and_cost_report():
    rt = cst.Runtime(virtual_cpus="slow:2")
    cal = rt.calibrate(quick=True)
    assert len(cal["devices"]) == len(rt.devices())
    topo = rt.topology()
    assert any(td["h2d"]["measured"] for td in topo["devices"])
    g = two_branch_graph(32)
    res = rt.run(g, two_branch_inputs(32), mode="hetero")
    assert res.node_prediction_mape() is not None
    rep = rt.cost_report()
    assert rep["compute"], rep
    for s in rep["compute"]:
        assert s["count"] >= 1 and s["mape"] >= 0


def test_concurrent_runs_from_threads_release_the_gil(rt):
    import threading

    n = 32
    g = two_branch_graph(n)
    inputs = two_branch_inputs(n, seed=5)
    ref = cst.reference_run(g, inputs)["y"]
    errors: list[BaseException] = []

    def worker(mode: str) -> None:
        try:
            for _ in range(3):
                res = rt.run(g, inputs, mode=mode)
                assert cst.allclose(res.outputs["y"], ref, RTOL, ATOL)
        except BaseException as e:  # noqa: BLE001 - surfaced below
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(m,)) for m in ("auto", "hetero")]
    threads.append(threading.Thread(target=lambda: rt.devices()))
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not any(t.is_alive() for t in threads), "deadlock"
    assert not errors, errors
