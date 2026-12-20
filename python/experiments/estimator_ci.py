"""Confidence intervals for the controlled estimator comparison (addendum).

Pre-registered addendum to results_runtime/estimators_m4/ (protocol in
python/experiments/estimator_eval.py, data collected at ef038ec). This file is
committed BEFORE it is run. Disclosure: the author has seen the study's point
estimates (README), but no interval had been computed.

What it computes (decision regret, truth by the MEAN of measured samples,
exactly as estimator_eval.evaluate defines it):
  For each budget k in {3, 5, 9, 17} and estimator (median|mean|trim20) x
  (pooled|cond), the statistic S = mean regret over the 24 decision cases,
  averaged over the 4 (calibration round, test round) pairings.

Resampling (two-level cluster bootstrap, B = 2000, seed 20261220):
  1. draw the 24 cases with replacement (the same draw for every estimator,
     pairing and k, so differences are paired);
  2. inside each drawn case, resample the held-out runs of the Metal cell and
     of the CPU cell with replacement and recompute the truth (mean) of each.
  Predictions are NOT resampled: intervals are conditional on the calibration
  samples. Calibration variation is represented only by the cross-round
  pairings. This is stated as a limitation, not corrected.
Reported: percentile 95% intervals for
  (a) S for every estimator and k;
  (b) the paired difference S(pooled) - S(cond) for each centre and k;
  (c) the paired differences between centres within cond (median - mean,
      median - trim20, mean - trim20) for each k.
Pre-registered reading:
  * "conditioning reduces regret at budget k" iff the 95% lower bound of (b)
    is > 0 for all three centres;
  * "no centre is distinguishable at budget k" iff every interval in (c)
    contains 0.
Usage:
  python3 python/experiments/estimator_ci.py results_runtime/estimators_m4/round1.jsonl \
      results_runtime/estimators_m4/round2.jsonl > ci.json
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estimator_eval as ev  # noqa: E402

B = 2000
SEED = 20261220


def cases(held):
    cells = defaultdict(list)
    for r in held:
        cells[(r["device"], r["op"], r["n"], r["proto"])].append(r)
    out = []
    for op in sorted({r["op"] for r in held}):
        for n in sorted({r["n"] for r in held if r["op"] == op}):
            for gs in ("cold", "warm"):
                for cs in ("cold", "warm"):
                    g, c = cells[("metal", op, n, gs)], cells[("cpu", op, n, cs)]
                    if g and c:
                        out.append((op, n, g, c))
    return out


def admits(est, case):
    op, n, g, c = case
    w = g[0]["work"]
    pg = est.predict("metal", op, w, ev.mode([r["tracked"] for r in g]))
    pc = est.predict("cpu", op, w, ev.mode([r["tracked"] for r in c]))
    return pc < pg


def regret(admit, tg, tc):
    return (tc if admit else tg) / min(tg, tc) - 1


def pct_interval(v):
    s = sorted(v)
    return [s[int(0.025 * (len(s) - 1))], s[int(0.975 * (len(s) - 1))]]


def main(argv):
    rounds = [[json.loads(l) for l in open(f)] for f in argv]
    pairs = [(i, i) for i in range(len(rounds))] + [
        (i, j) for i in range(len(rounds)) for j in range(len(rounds)) if i != j]
    ests = [f"{h}/{c}" for h in ev.CENTRES for c in ev.CONDS]
    # Fixed per (pairing, k, estimator, case): the admission decision.
    held_cases = {ti: cases([r for r in rounds[ti] if r["set"] == "held"]) for _, ti in pairs}
    n_cases = {len(v) for v in held_cases.values()}
    assert len(n_cases) == 1, n_cases
    nc = n_cases.pop()
    dec = {}
    for ci, ti in pairs:
        for k in ev.KS:
            cal = ev.calib_subset(rounds[ci], k)
            for h in ev.CENTRES:
                for c in ev.CONDS:
                    est = ev.Estimator(h, c, cal)
                    dec[(ci, ti, k, f"{h}/{c}")] = [admits(est, x) for x in held_cases[ti]]

    def stat(case_idx, truths):
        out = {}
        for k in ev.KS:
            for e in ests:
                vals = []
                for ci, ti in pairs:
                    d = dec[(ci, ti, k, e)]
                    vals.append(statistics.fmean(
                        regret(d[i], *truths[(ti, j)]) for j, i in enumerate(case_idx)))
                out[(k, e)] = statistics.fmean(vals)
        return out

    def truths_of(case_idx, rng):
        t = {}
        for ti in {ti for _, ti in pairs}:
            for j, i in enumerate(case_idx):
                _, _, g, c = held_cases[ti][i]
                if rng is None:
                    gg, cc = g, c
                else:
                    gg = [rng.choice(g) for _ in g]
                    cc = [rng.choice(c) for _ in c]
                t[(ti, j)] = (statistics.fmean(r["actual"] for r in gg),
                              statistics.fmean(r["actual"] for r in cc))
        return t

    ident = list(range(nc))
    point = stat(ident, truths_of(ident, None))
    rng = random.Random(SEED)
    boot = []
    for _ in range(B):
        idx = [rng.randrange(nc) for _ in range(nc)]
        boot.append(stat(idx, truths_of(idx, rng)))

    rep = {"addendum_to": "results_runtime/estimators_m4", "B": B, "seed": SEED,
           "cases": nc, "pairings": len(pairs), "regret": [], "pooled_minus_cond": [],
           "centre_differences_cond": [], "reading": {}}
    for k in ev.KS:
        for e in ests:
            rep["regret"].append({"k": k, "estimator": e, "point": point[(k, e)],
                                  "ci95": pct_interval([b[(k, e)] for b in boot])})
        reduces = True
        for h in ev.CENTRES:
            p, q = (k, f"{h}/pooled"), (k, f"{h}/cond")
            ci = pct_interval([b[p] - b[q] for b in boot])
            reduces &= ci[0] > 0
            rep["pooled_minus_cond"].append({"k": k, "centre": h,
                                             "point": point[p] - point[q], "ci95": ci})
        indist = True
        hs = list(ev.CENTRES)
        for a in range(len(hs)):
            for b2 in range(a + 1, len(hs)):
                p, q = (k, f"{hs[a]}/cond"), (k, f"{hs[b2]}/cond")
                ci = pct_interval([b[p] - b[q] for b in boot])
                indist &= ci[0] <= 0 <= ci[1]
                rep["centre_differences_cond"].append({
                    "k": k, "difference": f"{hs[a]} - {hs[b2]}",
                    "point": point[p] - point[q], "ci95": ci})
        rep["reading"][str(k)] = {"conditioning_reduces_regret": reduces,
                                  "no_centre_distinguishable": indist}
    json.dump(rep, sys.stdout, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
