#!/usr/bin/env python3
"""Evaluator for results_runtime/placement_oracle_m4/PROTOCOL.md (pre-registered).

Reads raw.jsonl (examples/placement_oracle.rs) and, if present, dirty.txt (one
Unix time per line at which the runner saw outside work). Stage-2 reps that
overlap outside work are dropped for every case; fewer than MIN_REPS left is an
error, never a result.

Per case (graph x clock states), from stage-2 medians over reps:
  gap        = T[restricted] / T[full] - 1     (Q1; both picked in stage 1)
  aa         = T[full again] / T[full] - 1     (same-against-same control)
  regret_lo  = T[planner's choice] / T[full] - 1
  regret_hi  = T[planner's choice] / min over measured arms - 1
Intervals: percentile bootstrap, resampling graphs (the 4 states of a graph
stay together) and reps (one draw of reps for all cases, so pairing is kept).
Standard library only.
Usage: python3 python/experiments/placement_oracle_eval.py --data DIR [--json out.json]
"""

import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

LIMIT = 0.02       # Q1: largest acceptable mean gap (2 points)
CASE_GAP = 0.05    # a case "missed a better placement" (reported only)
LABELS_OK = 0.99   # share of stage-2 plans whose labels match the protocol
MIN_REPS = 8
DIRTY_LAG = 10.0   # ps %CPU lags, so a rep also owns the 10 s after it
B = 10_000
SEED = 20261225


class Bad(Exception):
    """The data cannot give a result."""


def med(v):
    return statistics.median(v)


def clean_reps(rows, dirty):
    span = defaultdict(dict)
    for x in rows:
        if x["kind"] == "mark" and x["phase"] == "stage2":
            span[x["rep"]][x["edge"]] = x["unix_s"]
    return [r for r, s in sorted(span.items())
            if not any(s["begin"] <= t <= s["end"] + DIRTY_LAG for t in dirty)]


def load(rows, dirty=()):
    if not rows or rows[-1]["kind"] != "done":
        raise Bad("the run did not finish")
    meta = next(x for x in rows if x["kind"] == "meta")
    runs = [x for x in rows if x["kind"] == "run"]
    if not all(x["ok"] for x in runs):
        raise Bad("an output or a placement was wrong")
    reps = clean_reps(rows, dirty)
    if len(reps) < MIN_REPS:
        raise Bad(f"only {len(reps)} clean stage-2 reps (need {MIN_REPS})")
    control = {x["graph"]: x["control"] for x in rows if x["kind"] == "graph"}
    nodes = {x["graph"]: len(x["nodes"]) for x in rows if x["kind"] == "graph"}
    s1, s2, plans = defaultdict(lambda: defaultdict(list)), defaultdict(dict), defaultdict(dict)
    model = defaultdict(list)
    for x in runs:
        k = (x["graph"], x["state"])
        if x["stage"] == 1:
            s1[k][x["mask"]].append(x["wall_ms"])
        else:
            s2[k][(x["arm"], x["mask"], x["rep"])] = x["wall_ms"]
    for x in rows:
        if x["kind"] == "plan":
            k = (x["graph"], x["state"])
            if x["stage"] == 1:
                model[k].append(x)
            else:
                plans[k][x["rep"]] = x
    cases = []
    for x in rows:
        if x["kind"] != "select":
            continue
        k = (x["graph"], x["state"])
        n = 1 << nodes[k[0]]
        if sorted(s1[k]) != list(range(n)):
            raise Bad(f"{k}: stage 1 did not time all {n} placements")
        # Redo the probe's selection instead of trusting it.
        rank = sorted(s1[k], key=lambda m: (med(s1[k][m]), m))
        old = {0, n - 1} | {p[w]["mask"] for p in model[k] for w in ("aware", "blind")}
        restricted = next(m for m in rank if m in old)
        if (rank[0], restricted) != (x["full"], x["restricted"]):
            raise Bad(f"{k}: the recorded selection does not follow from stage 1")
        t = s2[k]
        arm = {m: [t["sel", m, r] for r in reps] for m in x["arms"]}
        pick = {w: [plans[k][r][w]["mask"] for r in reps] for w in ("aware", "blind")}
        cases.append({
            "graph": k[0], "state": k[1], "control": control[k[0]], "all_gpu": n - 1,
            "full": x["full"], "restricted": restricted, "arm": arm,
            "dup": [t["dup", x["full"], r] for r in reps], "pick": pick,
            "chosen": {w: [t["sel", m, r] for m, r in zip(pick[w], reps)] for w in pick},
            "plans": [plans[k][r] for r in reps], "model": model[k], "s1": s1[k]})
    if len(cases) != meta["cases"]:
        raise Bad("cases are missing")
    return cases, len(reps)


def stats(c, idx):
    """The per-case statistics on the reps in idx."""
    m = lambda v: med([v[i] for i in idx])
    full = m(c["arm"][c["full"]])
    best = min(m(v) for v in c["arm"].values())
    aware, blind = m(c["chosen"]["aware"]), m(c["chosen"]["blind"])
    return {
        "gap": m(c["arm"][c["restricted"]]) / full - 1,
        "aa": m(c["dup"]) / full - 1,
        "aware_regret_lo": aware / full - 1, "aware_regret_hi": aware / best - 1,
        "blind_regret_lo": blind / full - 1, "blind_regret_hi": blind / best - 1,
        "blind_minus_aware": (blind - aware) / full,
    }


def interval(v):
    v = sorted(v)
    return [v[int(0.025 * len(v))], v[min(int(0.975 * len(v)), len(v) - 1)]]


def bootstrap(cases, n_reps, b=B, seed=SEED):
    rng = random.Random(seed)
    by = defaultdict(list)
    for i, c in enumerate(cases):
        by[c["graph"]].append(i)
    groups = list(by.values())
    draws, per_case = defaultdict(list), [[] for _ in cases]
    for _ in range(b):
        idx = [rng.randrange(n_reps) for _ in range(n_reps)]
        st = [stats(c, idx) for c in cases]
        for i, s in enumerate(st):
            per_case[i].append(s["gap"])
        pick = [i for _ in groups for i in rng.choice(groups)]
        for k in st[0]:
            draws[k].append(statistics.fmean(st[i][k] for i in pick))
    return {k: interval(v) for k, v in draws.items()}, [interval(v) for v in per_case]


def is_split(c, mask):
    return mask not in (0, c["all_gpu"])


def spearman(a, b):
    def ranks(v):
        o = sorted(range(len(v)), key=v.__getitem__)
        r = [0.0] * len(v)
        for pos, i in enumerate(o):
            r[i] = pos
        return r
    x, y = ranks(a), ranks(b)
    mx, my = statistics.fmean(x), statistics.fmean(y)
    num = sum((p - mx) * (q - my) for p, q in zip(x, y))
    den = (sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y)) ** 0.5
    return num / den if den else None


def evaluate(rows, dirty=(), b=B):
    cases, n_reps = load(rows, dirty)
    everything = range(n_reps)
    point = [stats(c, everything) for c in cases]
    ci, case_ci = bootstrap(cases, n_reps, b)
    mean = {k: statistics.fmean(p[k] for p in point) for k in point[0]}
    aa_ok = ci["aa"][0] <= 0 <= ci["aa"][1]
    if not aa_ok:
        q1 = "inconclusive (same-against-same control failed)"
    elif ci["gap"][1] <= LIMIT:
        q1 = "adequate"
    elif ci["gap"][0] > LIMIT:
        q1 = "not adequate"
    else:
        q1 = "inconclusive"
    want = lambda s: {"gpu": s.split("_")[1], "cpu": s.split("_")[3]}
    labels = [p["labels"] == want(c["state"]) for c in cases for p in c["plans"]]
    label_rate = sum(labels) / len(labels)
    control = [c for c in cases if c["control"]]
    false_admits = sum(is_split(c, m) for c in control for m in c["pick"]["aware"])
    rho = [r for c in cases if (r := spearman(
        [c["model"][0]["predicted_ms"][str(m)] for m in sorted(c["s1"])],
        [med(c["s1"][m]) for m in sorted(c["s1"])])) is not None]
    return {
        "cases": len(cases), "clean_reps": n_reps, "mean": mean, "ci95": ci,
        "q1_verdict": q1, "aa_control_ok": aa_ok,
        "q2_usable": aa_ok and label_rate >= LABELS_OK, "label_rate": label_rate,
        "q3_control_splits": false_admits, "q3_pass": false_admits == 0,
        "cases_with_missed_placement": sum(i[0] > CASE_GAP for i in case_ci),
        "best_is_split": sum(is_split(c, c["full"]) for c in cases),
        "model_rank_correlation_median": med(rho) if rho else None,
        "per_case": [{
            "graph": c["graph"], "state": c["state"], "full": c["full"],
            "restricted": c["restricted"], "aware": statistics.mode(c["pick"]["aware"]),
            "blind": statistics.mode(c["pick"]["blind"]), "gap_ci95": g,
            "median_ms": {str(m): med(v) for m, v in c["arm"].items()}, **p,
        } for c, p, g in zip(cases, point, case_ci)],
    }


def main(argv):
    if "--data" not in argv:
        print(__doc__, file=sys.stderr)
        return 2
    data = Path(argv[argv.index("--data") + 1])
    status = data / "status.txt"
    if not status.exists() or status.read_text().split() != ["COMPLETE"]:
        print(f"error: {data} is not a complete attempt", file=sys.stderr)
        return 2
    rows = [json.loads(x) for x in (data / "raw.jsonl").read_text().splitlines()]
    d = data / "dirty.txt"
    dirty = [float(x.split()[0]) for x in d.read_text().splitlines()] if d.exists() else []
    try:
        out = evaluate(rows, dirty)
    except Bad as e:
        print(f"not measured: {e}", file=sys.stderr)
        return 1
    if "--json" in argv:
        Path(argv[argv.index("--json") + 1]).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_case"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
