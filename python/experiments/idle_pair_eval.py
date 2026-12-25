#!/usr/bin/env python3
"""Evaluate results_runtime/idle_pair_m4 under its PROTOCOL.md (standard library only).

It reports what each VC0 condition gives. It never says "passed": that is the reviewer's call.
"""
import argparse
import json
import math
import random
import statistics as st
import sys
from pathlib import Path

MAX_LOAD, MAX_PROC = 2.5, 20.0
LABELS_OK = 0.99
MIN_GAP_S = 4 * 3600
GROUPS, REPS, B, SEED = 40, 10, 10_000, 20261225
ENV_FIELDS = ("commit", "ProductVersion", "rustc", "brand_string", "hw.memsize", "lowpowermode")
SETTINGS = "settings poll=15 need=40 gap=14400 after=20 load=2.5 proc=20"


class Bad(Exception):
    pass


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def groups(raw):
    """{(device, pass): {(op, m, n, k): [seconds in order]}}, checked for completeness."""
    out = {}
    for r in raw:
        if not (math.isfinite(r["seconds"]) and r["seconds"] > 0):
            raise Bad("bad sample")
        dev = r["device"].split("|")[0]
        out.setdefault((dev, r["pass"]), {}).setdefault((r["op"], r["m"], r["n"], r["k"]), []).append(r["seconds"])
    want = {(d, p) for d in ("cpu", "metal") for p in ("cold", "warm")}
    if set(out) != want:
        raise Bad(f"expected {sorted(want)}, got {sorted(out)}")
    for k, g in out.items():
        if len(g) != GROUPS or any(len(v) != REPS for v in g.values()):
            raise Bad(f"{k}: expected {GROUPS} groups of {REPS} samples")
    return out


def headline(g, draw=range(REPS)):
    return math.exp(st.fmean(math.log(st.median([v[i] for i in draw])) for v in g.values()))


def interval(g, b=B):
    rng = random.Random(SEED)
    x = sorted(headline(g, [rng.randrange(REPS) for _ in range(REPS)]) for _ in range(b))
    return x[int(0.025 * b)], x[min(b - 1, int(0.975 * b))]


def idle(cond, e):
    r = [c for c in cond if c["export"] == e]
    ends = [c for c in r if c["phase"] in ("start", "end")]
    if [c["phase"] for c in ends] != ["start", "end"] or not any(c["phase"] == "during" for c in r):
        raise Bad(f"export {e}: incomplete condition readings")
    run = [c for c in r if c["phase"] != "after"]
    after = [c["load1"] for c in r if c["phase"] == "after"]
    return {"load_start": ends[0]["load1"], "load_end": ends[1]["load1"],
            "load_ok": all(c["load1"] <= MAX_LOAD for c in ends),
            "max_other_process": max(c["max_proc"] for c in run),
            "process_ok": all(c["max_proc"] <= MAX_PROC for c in run),
            "readings_over_process_limit": sum(c["max_proc"] > MAX_PROC for c in run),
            "readings": len(run), "load_5min_after": after[-1] if after else None}


def labels(raw):
    def share(rows):
        return sum(r["state"] == r["pass"] for r in rows) / len(rows)
    return {"all": share(raw), **{d: share([r for r in raw if r["device"].startswith(d + "|")])
                                  for d in ("cpu", "metal")}}


def evaluate(d, b=B):
    d = Path(d)
    if not (d / "status.txt").exists() or (d / "status.txt").read_text().split() != ["COMPLETE"]:
        raise Bad("the pair is not complete: the result is \"not measured\"")
    raw = [lines(d / f"raw_{e}.jsonl") for e in (1, 2)]
    if raw[1][0]["at_unix_s"] - raw[0][-1]["at_unix_s"] < MIN_GAP_S:
        raise Bad("the exports are less than 4 h apart")
    g1, g2 = map(groups, raw)
    env = (d / "environment.txt").read_text()
    if SETTINGS not in env.splitlines():
        raise Bad("not taken with the registered settings")
    missing = [f for f in ENV_FIELDS if f not in env]
    cond = lines(d / "conditions.jsonl")
    idles = [idle(cond, e) for e in (1, 2)]
    agree = {}
    for k in sorted(g1):
        lo, hi = interval(g1[k], b)
        x = headline(g2[k])
        agree["/".join(k)] = {"export1_s": headline(g1[k]), "ci95": [lo, hi], "export2_s": x, "inside": lo <= x <= hi}
    moved = []
    for k in sorted(g1):
        for op, v in sorted(g1[k].items()):
            r = st.median(g2[k][op]) / st.median(v)
            if max(r, 1 / r) > 1.25:
                moved.append({"group": "/".join(k) + " " + " ".join(map(str, op)), "ratio": round(r, 3)})
    lab = [labels(r) for r in raw]
    return {"idle_rule": idles, "idle_rule_met": all(i["load_ok"] and i["process_ok"] for i in idles),
            "condition_1_missing_fields": missing, "condition_1_met": not missing,
            "condition_2": agree, "condition_2_met": all(a["inside"] for a in agree.values()),
            "condition_3_labels": lab, "condition_3_met": all(x["all"] >= LABELS_OK for x in lab),
            "groups_moved_over_25_percent": moved,
            "note": "Measurement only. Whether VC0 is passed is for the independent reviewer."}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir")
    ap.add_argument("--json", help="also write the report here")
    a = ap.parse_args(argv)
    try:
        rep = evaluate(a.run_dir)
    except (Bad, OSError, KeyError, ValueError, IndexError) as e:
        print(f"no result: {e}", file=sys.stderr)
        return 2
    text = json.dumps(rep, indent=1) + "\n"
    if a.json:
        Path(a.json).write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
