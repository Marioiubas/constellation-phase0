"""Synthetic checks of the idle-pair evaluator. No timing here is a result."""
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import idle_pair_eval as ev  # noqa: E402


def write(d, shift=1.0, mislabel=0, load_end=2.0, proc=5.0, gap=5 * 3600, drop=False, status="COMPLETE", settings=ev.SETTINGS):
    rng = random.Random(3)
    for e in (1, 2):
        t, rows = 1e9 + (e - 1) * gap, []
        for p in ("cold", "warm"):
            for dev in ("cpu|-|X", "metal|uuid:1|X"):
                for n in range(ev.GROUPS):
                    for _ in range(ev.REPS):
                        s = 1e-3 * (n + 1) * rng.uniform(0.9, 1.1) * (shift if e == 2 else 1)
                        rows.append({"pass": p, "device": dev, "op": "add", "m": 1, "n": n, "k": 1,
                                     "state": p, "seconds": s, "at_unix_s": t})
        for r in rows[-mislabel:] if mislabel else []:
            r["state"] = "cooling"
        if drop and e == 2:
            rows.pop()
        (d / f"raw_{e}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    c = [{"export": e, "phase": ph, "load1": load_end if ph == "end" else 1.0, "max_proc": proc if ph == "during" else 1.0}
         for e in (1, 2) for ph in ("start", "during", "end", "after")]
    (d / "conditions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in c))
    (d / "environment.txt").write_text("\n".join([*ev.ENV_FIELDS, settings]))
    (d / "status.txt").write_text(status + "\n")
    return d


def test_equal_runs_and_idle(tmp_path):
    r = ev.evaluate(write(tmp_path), b=400)
    assert r["idle_rule_met"] and r["condition_1_met"] and r["condition_3_met"]
    assert not r["groups_moved_over_25_percent"]


def test_a_slower_second_run_fails_agreement(tmp_path):
    r = ev.evaluate(write(tmp_path, shift=1.5), b=400)
    assert not r["condition_2_met"] and len(r["groups_moved_over_25_percent"]) == 160


@pytest.mark.parametrize("kw", [{"load_end": 2.51}, {"proc": 20.1}])
def test_idle_limits_apply_as_written(tmp_path, kw):
    assert not ev.evaluate(write(tmp_path, **kw), b=50)["idle_rule_met"]


@pytest.mark.parametrize("n,met", [(16, True), (17, False)])
def test_label_limit_is_99_percent(tmp_path, n, met):
    assert ev.evaluate(write(tmp_path, mislabel=n), b=50)["condition_3_met"] is met


@pytest.mark.parametrize("kw", [{"drop": True}, {"gap": 3600}, {"status": "INTERRUPTED"}, {"status": "NOT_MEASURED"},
                                {"settings": "settings poll=1 need=1"}])
def test_unusable_data_gives_no_result(tmp_path, kw):
    assert ev.main([str(write(tmp_path, **kw))]) == 2
