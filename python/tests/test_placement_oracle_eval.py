"""The placement-oracle evaluator on made-up data with known answers."""

import importlib.util
import random
from pathlib import Path

import pytest

P = Path(__file__).resolve().parents[1] / "experiments" / "placement_oracle_eval.py"
spec = importlib.util.spec_from_file_location("placement_oracle_eval", P)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

STATES = [f"gpu_{g}_cpu_{c}" for g in ("cold", "warm") for c in ("cold", "warm")]


def fake(split_time, aware=0, noise=0.02, dup=1.0, r2=10, graphs=8, seed=3):
    """3-node graphs. All-CPU takes 1.0, all-GPU 1.2, mask 1 `split_time`,
    every other split 1.5. Both planners always choose `aware`."""
    rng = random.Random(seed)
    true = {m: 1.5 for m in range(8)} | {0: 1.0, 7: 1.2, 1: split_time}
    rows = []
    t = lambda m, k=1.0: true[m] * k * rng.lognormvariate(0, noise)
    names = [f"g{i}" for i in range(graphs)]
    for g in names:
        rows.append({"kind": "graph", "graph": g, "nodes": ["Add"] * 3, "control": g == "g0"})
    rows.append({"kind": "meta", "cases": graphs * 4})

    def plan(stage, rep, g, s):
        w = s.split("_")
        p = {"mask": aware}
        rows.append({"kind": "plan", "stage": stage, "rep": rep, "graph": g, "state": s,
                     "labels": {"gpu": w[1], "cpu": w[3]}, "aware": p, "blind": p,
                     "predicted_ms": {str(m): v for m, v in true.items()} if stage == 1 else {}})

    def run(stage, rep, g, s, m, arm, k=1.0):
        v = t(m, k)
        rows.append({"kind": "run", "stage": stage, "rep": rep, "graph": g, "state": s,
                     "mask": m, "arm": arm, "wall_ms": v, "ok": True})
        return v

    chosen = {}
    for g in names:
        for s in STATES:
            s1 = {m: [] for m in range(8)}
            for rep in range(3):
                plan(1, rep, g, s)
                for m in s1:
                    s1[m].append(run(1, rep, g, s, m, "all"))
            rank = sorted(s1, key=lambda m: (ev.med(s1[m]), m))
            restricted = next(m for m in rank if m in {0, 7, aware})
            arms = sorted({*rank[:3], 0, 7, restricted, aware})
            chosen[g, s] = (rank[0], arms)
            rows.append({"kind": "select", "graph": g, "state": s, "full": rank[0],
                         "restricted": restricted, "arms": arms})
    for rep in range(r2):
        rows.append({"kind": "mark", "phase": "stage2", "rep": rep, "edge": "begin",
                     "unix_s": 1000.0 + 100 * rep})
        for (g, s), (full, arms) in chosen.items():
            plan(2, rep, g, s)
            for m in arms:
                run(2, rep, g, s, m, "sel")
            run(2, rep, g, s, full, "dup", dup)
        rows.append({"kind": "mark", "phase": "stage2", "rep": rep, "edge": "end",
                     "unix_s": 1080.0 + 100 * rep})
    rows.append({"kind": "done"})
    return rows


def test_a_split_nobody_considered_is_found():
    r = ev.evaluate(fake(split_time=0.8), b=300)
    assert r["q1_verdict"] == "not adequate"
    assert r["mean"]["gap"] == pytest.approx(0.25, abs=0.03)
    assert r["mean"]["aware_regret_lo"] == pytest.approx(0.25, abs=0.03)
    assert r["cases_with_missed_placement"] == r["best_is_split"] == 32


def test_no_better_split_means_the_old_comparison_was_fine():
    r = ev.evaluate(fake(split_time=1.5), b=300)
    assert r["q1_verdict"] == "adequate"
    assert abs(r["mean"]["gap"]) < 0.01
    assert r["cases_with_missed_placement"] == 0
    assert r["q3_pass"] and r["q2_usable"]


def test_picking_the_winner_of_equal_noisy_placements_is_not_a_gain():
    """Mask 1 ties with all-CPU under heavy noise: judging the winner by the
    samples that picked it would report a gain that does not exist."""
    r = ev.evaluate(fake(split_time=1.0, noise=0.1), b=300)
    assert r["ci95"]["gap"][0] <= 0
    assert r["q1_verdict"] != "not adequate"
    assert r["mean"]["aware_regret_lo"] <= r["mean"]["aware_regret_hi"]


def test_a_failed_same_against_same_control_blocks_the_verdict():
    r = ev.evaluate(fake(split_time=0.8, dup=1.1), b=300)
    assert not r["aa_control_ok"] and r["q1_verdict"].startswith("inconclusive")
    assert not r["q2_usable"]


def test_a_split_on_a_single_device_control_is_a_false_admit():
    r = ev.evaluate(fake(split_time=1.5, aware=1), b=100)
    assert not r["q3_pass"] and r["q3_control_splits"] == 40


def test_reps_with_outside_work_are_dropped_and_too_few_is_no_result():
    rows = fake(split_time=1.5)
    assert ev.evaluate(rows, dirty=[1050.0, 1185.0], b=50)["clean_reps"] == 8
    assert ev.evaluate(rows, dirty=[1095.0], b=50)["clean_reps"] == 10  # between reps
    with pytest.raises(ev.Bad, match="clean stage-2 reps"):
        ev.evaluate(rows, dirty=[1050.0, 1150.0, 1250.0], b=50)


@pytest.mark.parametrize("break_it, why", [
    (lambda r: r.pop(), "did not finish"),
    (lambda r: next(x for x in r if x["kind"] == "run").update(ok=False), "wrong"),
    (lambda r: next(x for x in r if x["kind"] == "select").update(full=5), "selection"),
    (lambda r: r[:] and [r.remove(x) for x in [y for y in r if y["kind"] == "run"
        and y["stage"] == 1 and y["mask"] == 6]], "did not time all"),
])
def test_damaged_data_is_refused(break_it, why):
    rows = fake(split_time=1.5)
    break_it(rows)
    with pytest.raises(ev.Bad, match=why):
        ev.evaluate(rows, b=10)


def test_incomplete_attempts_are_refused(tmp_path):
    assert ev.main(["--data", str(tmp_path)]) == 2
    (tmp_path / "status.txt").write_text("INVALID other work\n")
    assert ev.main(["--data", str(tmp_path)]) == 2
