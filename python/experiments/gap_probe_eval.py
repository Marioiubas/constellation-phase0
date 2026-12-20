"""Evaluator for results_runtime/gap_probe_m4/PROTOCOL.md (pre-registered).

Reads raw_<cond><round>.jsonl (cond A/B, round 1/2). Implements exactly the
protocol's classification (T = sqrt(C*W) per device/op from condition A) and
metrics R, F, S and the gap distribution. Standard library only.
Usage: python3 python/experiments/gap_probe_eval.py [--json out.json]
"""

import json
import math
import statistics
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "results_runtime" / "gap_probe_m4"


def load():
    rows = []
    for c in "AB":
        for r in (1, 2):
            p = DATA / f"raw_{c}{r}.jsonl"
            if p.exists():
                for line in p.read_text().splitlines():
                    x = json.loads(line)
                    x["cond"], x["round"] = c, r
                    rows.append(x)
    return rows


def q(v, p):
    s = sorted(v)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))] if s else None


def main(argv):
    rows = load()
    out = {"thresholds": {}, "metrics": {}}
    for dev in ("metal", "cpu"):
        for op in ("matmul_512", "add_1m"):
            a = [x for x in rows if x["device"] == dev and x["op"] == op and x["cond"] == "A"]
            c = statistics.median(x["dur_ms"] for x in a if x["kind"] == "cold_ref")
            w = statistics.median(x["dur_ms"] for x in a if x["kind"] == "sample" and x["idx"] == 0)
            out["thresholds"][f"{dev}/{op}"] = {"C_ms": c, "W_ms": w, "T_ms": math.sqrt(c * w)}
    for dev in ("metal", "cpu"):
        for cond in "AB":
            s = [x for x in rows if x["device"] == dev and x["cond"] == cond and x["kind"] == "sample"]
            if not s:
                continue
            fast = lambda x: x["dur_ms"] < out["thresholds"][f"{dev}/{x['op']}"]["T_ms"]
            nonwarm = [x for x in s if x["label"] != "warm"]
            warm = [x for x in s if x["label"] == "warm"]
            gaps = [x["gap_ms"] for x in s if x["gap_ms"] is not None]
            m = {
                "samples": len(s),
                "R_nonwarm_fraction": len(nonwarm) / len(s),
                "labels": {l: sum(x["label"] == l for x in s) for l in ("warm", "cooling", "cold")},
                "F_fast_among_nonwarm": (sum(map(fast, nonwarm)) / len(nonwarm)) if nonwarm else None,
                "S_slow_among_warm": (sum(not fast(x) for x in warm) / len(warm)) if warm else None,
                "gap_ms": {"p50": q(gaps, .5), "p90": q(gaps, .9), "p99": q(gaps, .99),
                           "frac_ge_3ms": sum(g >= 3 for g in gaps) / len(gaps)},
                "per_round_R": {r: (lambda ss: sum(x["label"] != "warm" for x in ss) / len(ss) if ss else None)(
                    [x for x in s if x["round"] == r]) for r in (1, 2)},
            }
            out["metrics"][f"{dev}/{cond}"] = m
    mb = out["metrics"].get("metal/B")
    if mb is None:
        verdict = "no data"
    elif mb["R_nonwarm_fraction"] < 0.05:
        verdict = "inconclusive (shift not reproduced)"
    elif mb["F_fast_among_nonwarm"] >= 0.9:
        verdict = "artefact (GPU stayed fast)"
    elif mb["F_fast_among_nonwarm"] <= 0.1:
        verdict = "real cooling (GPU slower)"
    else:
        verdict = "mixed"
    out["verdict_metal"] = verdict
    print(json.dumps(out, indent=1))
    if "--json" in argv:
        Path(argv[argv.index("--json") + 1]).write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
