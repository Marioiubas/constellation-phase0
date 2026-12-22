"""Evaluator for results_runtime/label_load_m4/PROTOCOL.md (pre-registered).

Reads export_<cond><round>.json for cond in A-D and round in 1-2, plus the
low-load reference pair in results_runtime/computemesh_export_m4/. Computes:
  M1  warm-label deficit  = sum over (op, size) of max(0, 5 - warm-labelled samples) / 200
  M1c cold-label deficit  = sum over (op, size) of max(0, 9 - cold-labelled samples) / 360
  M2  fraction of warm-labelled groups whose median exceeds 1.25 x the reference
      warm median (descriptive; interpreted only where the device's own
      resource is not loaded: Metal under B, CPU under C)
and applies the decision rule per (condition, device) over both rounds:
  reliable     M1 <= 0.01 and M1c <= 0.01 in both rounds
  unreliable   M1 > 0.05 or M1c > 0.05 in either round
  inconclusive otherwise
Standard library only. Usage:
  python3 python/experiments/label_load_eval.py [--json out.json]
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results_runtime" / "label_load_m4"
REF = ROOT / "results_runtime" / "computemesh_export_m4"
COLD_N, WARM_N = 9, 5
CONDS = "ABCD"
LOADED = {"A": set(), "B": {"cpu"}, "C": {"metal"}, "D": {"cpu", "metal"}}


def groups(path):
    e = json.loads(Path(path).read_text())
    out = {}
    for c in e["calibration"]["compute"]:
        dev = c["device"].split("|")[0]
        out[(dev, c["op"], c["m"], c["n"], c["k"], c["state"])] = c
    return out


def combos(g, dev):
    return sorted({k[1:5] for k in g if k[0] == dev})


def metrics(g, ref, dev):
    cs = combos(ref, dev)
    def count(op_size, state):
        c = g.get((dev,) + op_size + (state,))
        return c["samples"] if c else 0
    m1 = sum(max(0, WARM_N - count(x, "warm")) for x in cs) / (WARM_N * len(cs))
    m1c = sum(max(0, COLD_N - count(x, "cold")) for x in cs) / (COLD_N * len(cs))
    # Warm-pass samples labelled cold land in the cold groups, where M1c
    # (a deficit) cannot see them. Descriptive; not in the decision rule.
    surplus = sum(max(0, count(x, "cold") - COLD_N) for x in cs)
    ratios = []
    for x in cs:
        k = (dev,) + x + ("warm",)
        if k in g and k in ref:
            ratios.append(g[k]["median_s"] / ref[k]["median_s"])
    m2 = sum(r > 1.25 for r in ratios) / len(ratios) if ratios else None
    other = {s: 0 for s in ("cooling", "unlabelled")}
    for k, c in g.items():
        if k[0] == dev and k[5] in other:
            other[k[5]] += c["samples"]
    return {"M1": round(m1, 4), "M1c": round(m1c, 4),
            "M2": None if m2 is None else round(m2, 4),
            "warm_groups": len(ratios), "cooling_samples": other["cooling"],
            "unlabelled_samples": other["unlabelled"], "cold_surplus": surplus}


def decide(rounds):
    if any(r["M1"] > 0.05 or r["M1c"] > 0.05 for r in rounds):
        return "unreliable"
    if len(rounds) == 2 and all(r["M1"] <= 0.01 and r["M1c"] <= 0.01 for r in rounds):
        return "reliable"
    return "inconclusive"


def main(argv):
    a, b = groups(REF / "export_m4_idle_a.json"), groups(REF / "export_m4_idle_b.json")
    ref = {}
    for k in a.keys() & b.keys():
        ref[k] = dict(a[k], median_s=(a[k]["median_s"] + b[k]["median_s"]) / 2)
    report = {"protocol": "results_runtime/label_load_m4/PROTOCOL.md", "results": []}
    for cond in CONDS:
        for dev in ("cpu", "metal"):
            rounds = []
            for r in (1, 2):
                p = DATA / f"export_{cond}{r}.json"
                if p.exists():
                    rounds.append(dict(metrics(groups(p), ref, dev), round=r))
            if not rounds:
                continue
            m2_interpretable = dev not in LOADED[cond]
            report["results"].append({
                "condition": cond, "device": dev, "rounds": rounds,
                "decision": decide(rounds), "M2_interpretable": m2_interpretable})
    for row in report["results"]:
        rs = "  ".join(f"r{r['round']}: M1={r['M1']:.3f} M1c={r['M1c']:.3f} "
                       f"M2={r['M2'] if r['M2'] is not None else '-'} cooling={r['cooling_samples']} "
                       f"cold_surplus={r['cold_surplus']}"
                       for r in row["rounds"])
        note = "" if row["M2_interpretable"] else " (M2: own resource loaded)"
        print(f"{row['condition']} {row['device']:5s} {row['decision']:12s} {rs}{note}")
    if "--json" in argv:
        Path(argv[argv.index("--json") + 1]).write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
