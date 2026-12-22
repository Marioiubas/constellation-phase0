"""Evaluator for results_runtime/tracker_variants_m4/PROTOCOL.md (pre-registered).

Reads raw_<cond><mode><round>.jsonl (cond A/B, mode w/b, round 1/2).
Q1: offline relabel of warm-pass matmul samples for settle s in SETTLES;
    spurious-cooling rate = fraction of FAST samples relabelled cooling.
Q2: per run, fast fraction / median duration of warm-pass matmul samples,
    idx-0 heat >= threshold fraction, median heat-phase wall time.
AMENDMENT_1.md adds --data for a rerun directory (complete, VALID attempts
only) and two control flags. The flags do not enter either decision.
Standard library only.
Usage: python3 python/experiments/tracker_variants_eval.py [--data DIR] [--json out.json]
"""

import json
import math
import statistics
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "results_runtime" / "tracker_variants_m4"
SETTLES_MS = [3, 5, 10, 20, 50, 100]
THRESHOLD_H = 0.300  # HeatParams::gpu().threshold
OP = "matmul_512"
RUNS = [f"{c}{m}{r}" for c in "AB" for m in "wb" for r in (1, 2)]


def relabel(x, settle_ms):
    if x["h"] < THRESHOLD_H:
        return "cold"
    if x["gap_ms"] is not None and x["gap_ms"] >= settle_ms:
        return "cooling"
    return "warm"


def main(argv):
    data = DATA
    if "--data" in argv:
        data = Path(argv[argv.index("--data") + 1])
        status = data / "status.txt"
        if not status.exists() or status.read_text().split() != ["VALID"]:
            print(f"error: {data} is not a complete, valid attempt", file=sys.stderr)
            return 2
    runs = {}
    for tag in RUNS:
        p = data / f"raw_{tag}.jsonl"
        if p.exists():
            runs[tag] = [json.loads(l) for l in p.read_text().splitlines()]
    aw = [x for t, rs in runs.items() if t.startswith("Aw") for x in rs if x["op"] == OP]
    c = statistics.median(x["dur_ms"] for x in aw if x["kind"] == "cold_ref")
    w = statistics.median(x["dur_ms"] for x in aw if x["kind"] == "sample" and x["idx"] == 0)
    t = math.sqrt(c * w)
    aw_median = statistics.median(x["dur_ms"] for x in aw if x["kind"] == "sample")
    out = {"reference": {"C_ms": c, "W_ms": w, "T_ms": t, "Aw_sample_median_ms": aw_median},
           "check_settle3_reproduces_labels": True, "q1": {}, "q2": {}}
    for tag, rs in runs.items():
        s = [x for x in rs if x["op"] == OP and x["kind"] == "sample"]
        fast = [x for x in s if x["dur_ms"] < t]
        if any(relabel(x, 3) != x["label"] for x in s):
            out["check_settle3_reproduces_labels"] = False
        out["q1"][tag] = {str(sm): (sum(relabel(x, sm) == "cooling" for x in fast) / len(fast)
                                    if fast else None) for sm in SETTLES_MS}
        heats = [x for x in rs if x["op"] == OP and x["kind"] == "heat"]
        idx0 = [x for x in s if x["idx"] == 0]
        out["q2"][tag] = {
            "fast_fraction": len(fast) / len(s),
            "median_ms": statistics.median(x["dur_ms"] for x in s),
            "idx0_h_ge_threshold": sum(x["h"] >= THRESHOLD_H for x in idx0) / len(idx0),
            "heat_wall_ms_median": statistics.median(x["wall_ms"] for x in heats) if heats else None,
            "heat_busy_ms_median": statistics.median(x["busy_ms"] for x in heats) if heats else None,
            "labels": {l: sum(x["label"] == l for x in s) for l in ("warm", "cooling", "cold")},
        }
    bw = [k for k in out["q1"] if k.startswith("Bw")]
    s_star = None
    for sm in SETTLES_MS:
        if bw and all(out["q1"][k][str(sm)] is not None and out["q1"][k][str(sm)] <= 0.01 for k in bw):
            s_star = sm
            break
    out["q1_candidate_settle_ms"] = s_star
    out["q1_flag_untestable"] = s_star is not None and s_star > 100
    bb = sorted(k for k in out["q2"] if k.startswith("Bb"))
    bwk = sorted(k for k in out["q2"] if k.startswith("Bw"))
    q = out["q2"]
    if bb and all(q[k]["fast_fraction"] >= 0.95 and abs(q[k]["median_ms"] / aw_median - 1) <= 0.10
                  for k in bb):
        verdict = "restores"
    elif bb and len(bb) == len(bwk) and all(q[b]["fast_fraction"] - q[w2]["fast_fraction"] >= 0.10
                                            for b, w2 in zip(bb, bwk)):
        verdict = "partial"
    else:
        verdict = "no effect"
    out["q2_verdict"] = verdict
    if "--data" in argv:
        nonwarm = {k: 1 - q[k]["labels"]["warm"] / sum(q[k]["labels"].values()) for k in bwk}
        out["control"] = {
            "Bw_nonwarm_fraction": nonwarm,
            "shift_reproduced": all(v >= 0.05 for v in nonwarm.values()),
            "partial_reachable": all(q[k]["fast_fraction"] <= 0.90 for k in bwk),
        }
    print(json.dumps(out, indent=1))
    if "--json" in argv:
        Path(argv[argv.index("--json") + 1]).write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
