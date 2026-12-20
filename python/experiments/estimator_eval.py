"""Controlled estimator comparison, offline evaluation (compute track).

Input: raw runs from `crates/constellation-cli/examples/estimator_probe.rs` (one or more
rounds, each a JSONL file). Every estimator is built from the SAME calibration samples and
scored on the SAME held-out runs (sizes never used for calibration).

Protocol (fixed before any data was collected; do not change after seeing results):

Estimators (centre x conditioning, 6 candidates):
  centre        median | mean (arithmetic) | trim20 (20% trimmed at each end, linear space)
  conditioning  pooled: one table per (device, op), all calibration samples
                cond:   one table per (device, op, tracked clock state); prediction uses
                        the run's tracked state, falling back Cooling -> Warm -> pooled,
                        and a state table answers only inside its own measured range
                        (`SizeTable::covers`), as the runtime does
  Tables mirror `SizeTable`: buckets round(log2(work)*4), last 32 samples per bucket,
  point = (mean ln work, centre), linear interpolation in work between neighbouring points
  (held-out sizes always lie inside the calibrated range).

Calibration budget k: the first k samples (collection order) of every calibration cell
  (device, op, size, protocol state), k in {3, 5, 9, 17}. All estimators at the same k see
  the same samples, so the cost of calibration is a function of k only; it is reported as
  samples and as measured seconds (prep + run wall) per device.

Per-run metrics on held-out runs (prediction at the run's tracked state):
  median APE          median |pred/actual - 1|
  under-rate          fraction of runs with pred < actual
  mean shortfall      mean(max(0, actual/pred - 1))
  p90 actual/pred     90th percentile of actual/pred (one-sided tail of underprediction)

Decision metrics: case = (op, held-out size, GPU protocol state, CPU protocol state),
  2 ops x 3 sizes x 4 state pairs = 24 cases. Each estimator predicts both devices at the
  modal tracked state of that cell's runs and picks the lower. Truth is judged two ways,
  both reported: by the MEAN of the measured samples (expected cost, primary) and by their
  MEDIAN (secondary).
  regret              truth(chosen) / truth(best) - 1, averaged over cases
  tail                p95(chosen samples) / p95(samples of the truth-best device)
  admission           incumbent = GPU; "admit" = place on the CPU (pred_cpu < pred_gpu).
                      CPU truly better if truth_cpu < 0.95 truth_gpu; GPU truly better if
                      truth_cpu > 1.05 truth_gpu; otherwise indifferent (not counted).
                      false admission = admitted while GPU truly better;
                      false rejection = not admitted while CPU truly better.

Evaluations: within each round (calibrate and test on that round), and cross-round
  (calibrate on round A, test on round B's held-out runs; every ordered pair).

Support for conditioning: for every calibration (device, op, size), cold vs warm protocol
  samples are compared (ratio of medians, Mann-Whitney U normal approximation) and the
  agreement between protocol state and tracked state is reported.

Usage: python3 python/experiments/estimator_eval.py round1.jsonl [round2.jsonl ...] > report.json
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections import defaultdict

KEEP = 32
BPO = 4.0
TRIM = 0.2
KS = [3, 5, 9, 17]
CENTRES = ["median", "mean", "trim20"]
CONDS = ["pooled", "cond"]


def centre(v, how):
    if how == "median":
        return statistics.median(v)
    if how == "mean":
        return statistics.fmean(v)
    s = sorted(v)
    c = int(math.floor(len(s) * TRIM))
    return statistics.fmean(s[c: len(s) - c])


def key(x):
    return round(math.log2(max(x, 1.0)) * BPO)


class Table:
    def __init__(self, how):
        self.how = how
        self.b = defaultdict(list)  # key -> [(lnx, y)] in insertion order

    def add(self, x, y):
        self.b[key(x)].append((math.log(x), y))

    def points(self):
        p = []
        for v in self.b.values():
            v = v[-KEEP:]
            p.append((statistics.fmean(l for l, _ in v), centre([y for _, y in v], self.how)))
        return sorted(p)

    def covers(self, x):
        if key(x) in self.b:
            return True
        p = self.points()
        return bool(p) and p[0][0] <= math.log(x) <= p[-1][0]

    def predict(self, x):
        p = self.points()
        if not p:
            return None
        lx = math.log(x)
        if len(p) == 1:
            return p[0][1] if key(x) in self.b else None
        if lx <= p[0][0]:
            return p[0][1]
        if lx >= p[-1][0]:
            xl, yl = math.exp(p[-1][0]), p[-1][1]
            return yl * x / xl
        i = max(0, max(j for j, q in enumerate(p) if q[0] <= lx))
        a, b = p[i], p[min(i + 1, len(p) - 1)]
        xa, xb = math.exp(a[0]), math.exp(b[0])
        t = (x - xa) / (xb - xa) if xb > xa else 0.0
        return a[1] + t * (b[1] - a[1])


FALLBACK = {"cold": ["cold"], "warm": ["warm"], "cooling": ["cooling", "warm"], "none": []}


class Estimator:
    def __init__(self, how, cond, cal):
        self.cond = cond
        self.pooled = defaultdict(lambda: Table(how))
        self.state = defaultdict(lambda: Table(how))
        for r in cal:
            self.pooled[(r["device"], r["op"])].add(r["work"], r["actual"])
            self.state[(r["device"], r["op"], r["tracked"])].add(r["work"], r["actual"])

    def predict(self, device, op, work, tracked):
        if self.cond == "cond":
            for st in FALLBACK.get(tracked, []):
                t = self.state.get((device, op, st))
                if t is not None and t.covers(work):
                    return t.predict(work)
        return self.pooled[(device, op)].predict(work)


def pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, max(0, round((len(s) - 1) * q)))]


def calib_subset(rows, k):
    by = defaultdict(list)
    for r in sorted((r for r in rows if r["set"] == "cal"), key=lambda r: r["seq"]):
        by[(r["device"], r["op"], r["n"], r["proto"])].append(r)
    out = [r for v in by.values() for r in v[:k]]
    out.sort(key=lambda r: r["seq"])
    return out


def mode(v):
    return max(set(v), key=v.count)


def evaluate(est, held):
    ratios = []
    for r in held:
        p = est.predict(r["device"], r["op"], r["work"], r["tracked"])
        ratios.append((p, r["actual"]))
    ape = [abs(p / a - 1) for p, a in ratios]
    under = [a / p for p, a in ratios]
    res = {
        "n_runs": len(ratios),
        "median_ape": statistics.median(ape),
        "under_rate": sum(p < a for p, a in ratios) / len(ratios),
        "mean_shortfall": statistics.fmean(max(0.0, u - 1) for u in under),
        "p90_actual_over_pred": pct(under, 0.9),
    }
    cells = defaultdict(list)
    for r in held:
        cells[(r["device"], r["op"], r["n"], r["proto"])].append(r)
    dec = {}
    for truth_name, tfun in (("mean", statistics.fmean), ("median", statistics.median)):
        regrets, tails, fa, fr, admits, cases = [], [], 0, 0, 0, 0
        for op in sorted({r["op"] for r in held}):
            for n in sorted({r["n"] for r in held if r["op"] == op}):
                for gs in ("cold", "warm"):
                    for cs in ("cold", "warm"):
                        g, c = cells[("metal", op, n, gs)], cells[("cpu", op, n, cs)]
                        if not g or not c:
                            continue
                        cases += 1
                        w = g[0]["work"]
                        pg = est.predict("metal", op, w, mode([r["tracked"] for r in g]))
                        pc = est.predict("cpu", op, w, mode([r["tracked"] for r in c]))
                        tg = tfun([r["actual"] for r in g])
                        tc = tfun([r["actual"] for r in c])
                        admit = pc < pg
                        admits += admit
                        chosen, other = (c, g) if admit else (g, c)
                        tch = tc if admit else tg
                        best = c if tc < tg else g
                        regrets.append(tch / min(tg, tc) - 1)
                        tails.append(pct([r["actual"] for r in chosen], 0.95)
                                     / pct([r["actual"] for r in best], 0.95))
                        if admit and tc > 1.05 * tg:
                            fa += 1
                        if not admit and tc < 0.95 * tg:
                            fr += 1
        dec[truth_name] = {
            "cases": cases,
            "mean_regret": statistics.fmean(regrets),
            "max_regret": max(regrets),
            "mean_p95_ratio": statistics.fmean(tails),
            "max_p95_ratio": max(tails),
            "admitted": admits,
            "false_admissions": fa,
            "false_rejections": fr,
        }
    res["decisions"] = dec
    return res


def cost(cal):
    c = defaultdict(lambda: [0, 0.0])
    for r in cal:
        c[r["device"]][0] += 1
        c[r["device"]][1] += r["prep"] + r["wall"]
    return {d: {"samples": n, "seconds": s} for d, (n, s) in c.items()}


def mwu(a, b):
    allv = sorted([(x, 0) for x in a] + [(x, 1) for x in b])
    ranks = {}
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        for t in range(i, j + 1):
            ranks.setdefault(t, (i + j) / 2 + 1)
        i = j + 1
    ra = sum(ranks[t] for t, (_, g) in enumerate(allv) if g == 0)
    n1, n2 = len(a), len(b)
    u = ra - n1 * (n1 + 1) / 2
    mu, sd = n1 * n2 / 2, math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    z = (u - mu) / sd if sd > 0 else 0.0
    return 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))


def support(rows):
    by = defaultdict(lambda: {"cold": [], "warm": []})
    agree = defaultdict(lambda: defaultdict(int))
    for r in rows:
        agree[(r["device"], r["proto"])][r["tracked"]] += 1
        if r["set"] == "cal":
            by[(r["device"], r["op"], r["n"])][r["proto"]].append(r["actual"])
    out = []
    for (d, op, n), v in sorted(by.items()):
        out.append({"device": d, "op": op, "n": n,
                    "cold_over_warm_median": statistics.median(v["cold"]) / statistics.median(v["warm"]),
                    "mwu_p": mwu(v["cold"], v["warm"])})
    return {"cells": out,
            "proto_vs_tracked": {f"{d}/{p}": dict(c) for (d, p), c in sorted(agree.items())}}


def main():
    rounds = [[json.loads(l) for l in open(f)] for f in sys.argv[1:]]
    report = {"files": sys.argv[1:], "support": [support(r) for r in rounds], "results": []}
    pairs = [(i, i) for i in range(len(rounds))] + [
        (i, j) for i in range(len(rounds)) for j in range(len(rounds)) if i != j]
    for ci, ti in pairs:
        held = [r for r in rounds[ti] if r["set"] == "held"]
        for k in KS:
            cal = calib_subset(rounds[ci], k)
            for how in CENTRES:
                for cond in CONDS:
                    m = evaluate(Estimator(how, cond, cal), held)
                    report["results"].append({"cal_round": ci, "test_round": ti, "k": k,
                                              "estimator": f"{how}/{cond}",
                                              "cost": cost(cal), **m})
    json.dump(report, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
