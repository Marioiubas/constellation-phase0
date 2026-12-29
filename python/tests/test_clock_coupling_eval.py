"""The clock-coupling evaluator on made-up data with known answers."""

import importlib.util
import random
from pathlib import Path

import pytest

P = Path(__file__).resolve().parents[1] / "experiments" / "clock_coupling_eval.py"
spec = importlib.util.spec_from_file_location("clock_coupling_eval", P)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

# Relative times when each device depends on its own state only.
ALONE = {("cpu", p): 1.0 for p in ev.PREPS["cpu"]} | {("gpu", p): 1.0 for p in ev.PREPS["gpu"]} | {
    (d, p): 0.25 for d in ("cpu", "gpu") for p in ("own", "both")} | {("gpu", "both_full"): 0.25}


def fake(change=None, noise=0.2, blocks=20, labels=None, few_cpu=4.0, wakes=300, full_busy=500.0):
    """Two processes. `change` overrides relative times, by (device, prep)."""
    true = ALONE | (change or {})
    out = []
    for seed in (1, 2):
        rng = random.Random(seed)
        rows = [{"kind": "meta", "trial": False, "seed": seed, "blocks": blocks}]
        t0 = 10_000.0 * seed
        mark = lambda ph, b, e, t: rows.append(
            {"kind": "mark", "phase": ph, "block": b, "edge": e, "unix_s": t})
        mark("setup", 0, "begin", t0 - 50)
        mark("setup", 0, "end", t0 - 1)
        for b in range(blocks):
            mark("block", b, "begin", t0 + 25 * b)
            for (d, p), v in true.items():
                for o in ev.OPS:
                    v_o = v[o] if isinstance(v, dict) else v
                    ms = v_o * rng.lognormvariate(0, noise)
                    gpu = {"other": (380.0, 500.0, 300, 300), "gpu_few": (500.0, 505.0, 12, 600),
                           "own": (400.0, 500.0, 320, 320), "both": (350.0, 500.0, 100, 100),
                           "both_full": (full_busy, 505.0, 120, 600)}.get(p, (0.0, 0.0, 0, 0))
                    rows.append({
                        "kind": "run", "block": b, "target": d, "prep": p, "op": o, "ok": True,
                        "device_ms": ms, "host_ms": ms + 0.1,
                        "label": (labels or {}).get((d, p), "warm" if v is true[d, p] and p in (
                            "own", "both", "both_full") else "cold"),
                        "gpu_load": dict(zip(("busy_ms", "span_ms", "submissions", "products"), gpu)),
                        "process_cpu_ms": {"gpu_few": few_cpu}.get(p, 32.0),
                        "host_wakes": wakes if p == "host_wake" else 0})
            mark("block", b, "end", t0 + 25 * b + 23)
        rows.append({"kind": "done"})
        out.append(rows)
    return out


def run(dirty=(), **k):
    return ev.evaluate(fake(**k), dirty, b=300, blocks=20)


def test_independent_devices_are_enough():
    r = run(noise=0.1)
    assert r["q1_cpu"]["verdict"] == r["q2_gpu"]["verdict"] == "enough"
    assert r["q3_cpu_cause"]["reading"] == r["q4_gpu_cause"]["reading"] == "not asked"


@pytest.mark.parametrize("host,few,want", [
    (0.26, 1.0, "host activity"), (1.0, 0.26, "GPU activity"),
    (0.26, 0.26, "either is enough"), (1.0, 1.0, "not resolved")])
def test_the_cause_of_a_cpu_change(host, few, want):
    r = run(change={("cpu", "other"): 0.26, ("cpu", "host_wake"): host, ("cpu", "gpu_few"): few})
    assert r["q1_cpu"]["verdict"] == "not enough"
    assert r["q1_cpu"]["comparisons"]["cold add_1M"]["ratio"] == pytest.approx(0.26, rel=0.15)
    assert r["q3_cpu_cause"]["reading"] == want
    assert r["q2_gpu"]["verdict"] == "enough"


@pytest.mark.parametrize("full,want", [
    (0.5, "the devices affect each other"), (0.25, "the GPU was underfed")])
def test_the_cause_of_a_gpu_change(full, want):
    r = run(change={("gpu", "both"): 0.5, ("gpu", "both_full"): full})
    assert r["q2_gpu"]["verdict"] == "not enough"
    assert r["q4_gpu_cause"]["reading"] == want


def test_ops_that_disagree_give_no_single_cause():
    r = run(change={("cpu", "other"): 0.26, ("cpu", "host_wake"): {"add_1M": 0.26, "matmul_256": 1.0},
                    ("cpu", "gpu_few"): {"add_1M": 1.0, "matmul_256": 0.26}})
    assert r["q3_cpu_cause"]["reading"] == "differs by op"


def test_a_change_near_the_limit_is_inconclusive():
    r = run(change={("cpu", "other"): 0.80})
    assert r["q1_cpu"]["verdict"] == "inconclusive"


def test_failed_checks_mean_not_measured():
    r = run(change={("cpu", "own"): 1.0, ("cpu", "both"): 1.0})
    assert r["q1_cpu"]["verdict"] == r["q3_cpu_cause"]["reading"] == "not measured"
    assert r["q2_gpu"]["verdict"] == "enough"
    r = run(change={("gpu", "idle2"): 1.6})
    assert r["q2_gpu"]["verdict"] == "not measured"
    r = run(labels={("gpu", "both"): "cooling"})
    assert r["q2_gpu"]["verdict"] == r["q4_gpu_cause"]["reading"] == "not measured"


def test_a_preparation_that_missed_its_limits_voids_only_its_question():
    cpu, gpu = {("cpu", "other"): 0.26}, {("gpu", "both"): 0.5}
    for k in ({"few_cpu": 20.0}, {"wakes": 200}):
        r = run(change=cpu, **k)
        assert r["q1_cpu"]["verdict"] == "not enough"
        assert r["q3_cpu_cause"]["reading"] == "not measured"
    r = run(change=gpu, full_busy=450.0)
    assert r["q2_gpu"]["verdict"] == "not enough"
    assert r["q4_gpu_cause"]["reading"] == "not measured"


def test_outside_work_drops_blocks_and_too_much_is_an_error():
    # In block 3 of process 1, and 5 s into block 8 of process 2: also block 7.
    assert run(dirty=[10_090.0, 20_205.0])["clean_blocks"] == [19, 18]
    with pytest.raises(ev.Bad, match="clean blocks"):
        run(dirty=[10_015.0, 10_065.0, 10_115.0, 10_165.0])
    with pytest.raises(ev.Bad, match="setup"):
        run(dirty=[9_970.0])


def test_broken_data_is_refused():
    def broken(f):
        rows = fake()
        f(rows)
        with pytest.raises(ev.Bad):
            ev.evaluate(rows, b=10, blocks=20)
    first = lambda rows: next(x for x in rows[0] if x["kind"] == "run")
    broken(lambda r: r[1].pop())
    broken(lambda r: first(r).update(ok=False))
    broken(lambda r: r[0].remove(first(r)))
    broken(lambda r: r[0].insert(5, dict(first(r))))
    broken(lambda r: r[0][0].update(trial=True))
    with pytest.raises(ev.Bad, match="settings"):
        ev.evaluate(fake(), b=10)
