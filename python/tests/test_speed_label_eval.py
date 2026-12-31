"""The speed-label evaluator on made-up data with known answers."""

import importlib.util
import random
from pathlib import Path

import pytest

P = Path(__file__).resolve().parents[1] / "experiments" / "speed_label_eval.py"
spec = importlib.util.spec_from_file_location("speed_label_eval", P)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

HEAT = {"cap": 0.7, "threshold": 0.3, "leak": 2.0, "settle": 0.003}
REFS = {"matmul_512": (3.6, 0.83), "add_4M": (1.4, 0.49), "add_1M": (0.5, 0.12), "matmul_256": (0.48, 0.115)}
IDLE_AFTER = {"full_20": 0.02, "full_100": 0.1, "full_300": 0.3}


def fake(follow=None, slip=0.02, blocks=20, refs=None, full_busy=0.998, idle2=0.1, p_fast=0.5):
    """Two processes. The GPU is fast or slow by chance in host-fed loads. The
    timed launch follows the load's speed, except in a share `slip` of trials.
    `follow` overrides that per op: the chance that a slow load still gives a
    fast launch."""
    refs, out = REFS | (refs or {}), []
    for seed in (1, 2):
        rng = random.Random(seed)
        rows = [{"kind": "meta", "trial": False, "seed": seed, "blocks": blocks, "heat": HEAT}]
        rows += [{"kind": "ref", "op": o, "cold_ms": c, "warm_ms": w} for o, (c, w) in refs.items()]
        base, t = 10_000.0 * seed, 5.0
        mark = lambda ph, b, e, s: rows.append(
            {"kind": "mark", "phase": ph, "block": b, "edge": e, "unix_s": s})
        mark("setup", 0, "begin", base - 60)
        mark("setup", 0, "end", base - 1)
        heat = ev.Heat(HEAT)
        for b in range(blocks):
            mark("block", b, "begin", base + 20 * b)
            for p in ev.IDLE + ev.LOADED:
                for o in ev.OPS:
                    t += 0.3
                    x = {"kind": "run", "block": b, "prep": p, "op": o, "ok": True}
                    if p in ev.LOADED:
                        op = "add_4M" if p.endswith("add") else "matmul_512"
                        full = p.startswith("full")
                        quick = full or rng.random() < p_fast
                        ms = refs[op][0 if not quick else 1]
                        busy = (0.12 if p == "short" else 0.5 if full else 0.28 if quick else 0.36)
                        span = busy / (full_busy if full else 0.75)
                        t += span
                        heat.busy(busy, t)
                        x["load"] = {"op": op, "per": 1, "submissions": round(busy / ms * 1e3),
                                     "busy_s": busy, "span_s": span, "end_s": t, "tail_ms": [ms] * 5}
                        t += IDLE_AFTER.get(p, 0) + 1e-4
                        fast = quick and p != "full_300"
                        if not fast and follow and p != "full_300":
                            fast = rng.random() < follow.get(o, 0)
                        fast ^= rng.random() < slip
                    else:
                        t += 0.5
                        fast = rng.random() < (idle2 if p == "idle2" else 0.1)
                    x["at_s"], x["label"] = t, heat.label(t)
                    x["label_each"] = "warm" if p.startswith("full") and p != "full_300" else "cold"
                    ms = refs[o][1 if fast else 0]
                    t += ms / 1e3 + 1e-4
                    heat.busy(ms / 1e3, t)
                    x["device_s"], x["end_s"] = ms / 1e3, t
                    rows.append(x)
            mark("block", b, "end", base + 20 * b + 18)
        rows.append({"kind": "done"})
        out.append(rows)
    return out


def run(dirty=(), **k):
    return ev.evaluate(fake(**k), dirty, b=300, blocks=20)


def test_speed_wins_when_the_next_launch_follows_the_load():
    r = run()
    for o in ev.OPS:
        s = r["ops"][o]["rules"]["speed"]
        assert (s["q1_better"], s["q2_good_enough"]) == ("yes", "yes")
        assert s["error_rate"]["mean"] == pytest.approx(0.02, abs=0.02)
    assert r["q3_one_label"]["speed"] == "one label serves both"
    assert r["candidate"] == "speed"


def test_an_op_that_ignores_the_load_needs_its_own_label():
    r = run(follow={"add_1M": 0.6}, p_fast=0.3)
    assert r["ops"]["matmul_256"]["rules"]["speed"]["q2_good_enough"] == "yes"
    assert r["ops"]["add_1M"]["rules"]["speed"]["q2_good_enough"] == "no"
    assert r["q3_one_label"]["speed"] == "one label is not enough"
    assert r["candidate"] is None


def test_labels_that_carry_no_information_are_not_good_enough():
    r = run(slip=0.5)
    for o in ev.OPS:
        s = r["ops"][o]["rules"]["speed"]
        assert s["q1_better"] != "yes" and s["q2_good_enough"] == "no"
    assert r["q3_one_label"]["speed"] == "not resolved"


def test_a_rule_must_beat_both_ways_of_feeding_the_tracker():
    rows = fake()
    for x in rows[0] + rows[1]:
        if x["kind"] == "run":  # a perfect launch-by-launch tracker
            cold, warm = REFS[x["op"]]
            x["label_each"] = "warm" if x["device_s"] * 1e3 == warm else "cold"
    s = ev.evaluate(rows, b=300, blocks=20)["ops"]["matmul_256"]["rules"]["speed"]
    assert ev.above(s["gain_over"]["now"]["ci99"], ev.GAIN) == "yes"
    assert s["q1_better"] == "no"


def test_the_error_rate_and_the_gain_are_what_the_protocol_says():
    r, rows = run(), fake()
    for p, x in enumerate(rows):
        ev.replay(x)
    got = [x for p in rows for x in p if x["kind"] == "run" and x["op"] == "add_1M" and x["prep"] in ev.LOADED]
    rate = lambda n: sum(x["says"][n] != x["fast"] for x in got) / len(got)
    o = r["ops"]["add_1M"]
    assert o["rules"]["work"]["error_rate"]["mean"] == pytest.approx(rate("work"))
    assert o["current_error_rate"]["now"]["mean"] == pytest.approx(rate("now"))
    assert o["rules"]["work"]["gain_over"]["now"]["mean"] == pytest.approx(rate("now") - rate("work"))


def test_heat_matches_the_runtime():
    # The cases of clock_state.rs: ramp, decay, overlap, the cap.
    h = ev.Heat(HEAT)
    h.busy(0.2, 3.2)
    assert h.label(3.201) == "cold"
    h = ev.Heat(HEAT)
    h.busy(2.0, 2.0)
    assert h.h == 0.7
    assert [h.label(t) for t in (2.001, 2.05, 2.1, 2.5)] == ["warm", "cooling", "cooling", "cold"]
    h = ev.Heat(HEAT)
    h.busy(0.02, 0.02)
    h.busy(0.02, 0.03)
    assert h.h == pytest.approx(0.03)


@pytest.mark.parametrize("k,why", [
    ({"refs": {"add_1M": (0.2, 0.12)}}, "too close"), ({"idle2": 0.9}, "same against same")])
def test_a_failed_check_of_one_op(k, why):
    o = run(**k)["ops"]["add_1M"]
    assert why in " ".join(o["failed_checks"])
    assert o["rules"]["speed"]["q1_better"] == "not measured"


def test_checks_that_void_everything():
    for k in ({"full_busy": 0.9}, {"refs": {"add_4M": (0.8, 0.49)}}):
        r = run(**k)
        assert all(r["ops"][o]["rules"]["work"]["q2_good_enough"] == "not measured" for o in ev.OPS)
        assert r["candidate"] is None and r["q3_one_label"]["speed"] == "not resolved"


def test_a_constant_speed_is_not_a_result():
    r = run(p_fast=1.0, slip=0.0)
    assert "same speed" in r["ops"]["matmul_256"]["failed_checks"][0]


def test_outside_work_drops_blocks_and_too_much_is_an_error():
    # In block 3 of process 1, and 5 s into block 8 of process 2: also block 7.
    assert run(dirty=[10_075.0, 20_165.0])["clean_blocks"] == [19, 18]
    with pytest.raises(ev.Bad, match="clean blocks"):
        run(dirty=[10_015.0, 10_055.0, 10_095.0, 10_135.0])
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
    broken(lambda r: r[0].insert(9, dict(first(r))))
    broken(lambda r: r[0][0].update(trial=True))
    broken(lambda r: r[0].pop(1))
    broken(lambda r: first(r).update(label="warm"))
