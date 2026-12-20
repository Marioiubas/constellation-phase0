# Controlled estimator comparison (M4, Metal + CPU, 2026-12-20)

The protocol was **pre-registered**: commit `b68cb9a` contains the probe and the evaluator and was
made before any data existed. The evaluator then ran unchanged on the collected data.
- Probe: `crates/constellation-cli/examples/estimator_probe.rs`
- Evaluator: `python/experiments/estimator_eval.py` (its docstring has the full protocol)

## Data
| File | Contents |
|---|---|
| `round1.jsonl`, `round2.jsonl` | Two independent processes, 808 runs each. Every run is one record: order (`seq`), rep, time, protocol state, tracked state, kernel time, wall time, prep time. |
| `round{1,2}.log` | Load average after each rep |
| `source_commit.txt`, `binary.sha256` | Source revision and binary hash |
| `report.json` | Full evaluator output |
| `summary.txt` | Means over the four pairings |

- **When:** round 1 ran 08:48–08:55 and round 2 ran 08:55–09:03, back to back.
- **Load:** 1.9 at the start; per-rep load averages between 3.2 and 8.1. Nothing else ran from this
  session during collection.
- **Thermal state:** not measured (no unprivileged sensor on macOS).
- **Workloads:** 2 ops (matmul, add). 4 calibration sizes and 3 held-out sizes each; the held-out
  sizes fall in different buckets.
- **Reps:** 17 per calibration cell, 11 per held-out cell, in rep-major order with calibration and
  held-out cells interleaved and rotated.

## Is conditioning on clock state supported? Yes, strongly.
- **Tracked state matches the protocol state** in 1615 of 1616 runs. The one exception is a single
  warm Metal run labelled cold.
- **Cold runs are slower than warm ones** in every calibration cell: the ratio of cold to warm
  medians is 1.10–6.44.
  - Mann-Whitney p < 0.01 in 29 of 32 (round, cell) pairs.
  - The three exceptions are Metal `add` at 1M, 4M and 16M elements in round 1 (p = 0.037, 0.46 and 0.11).
  - The CPU is the most state-sensitive device: a cold `add` on 256K elements takes 6× as long as a warm one,
    and a cold 256³ matmul 5–6×.

## Results
Each figure is the mean over four pairings: calibrate on round 1 or 2, test on round 1 or 2, so
two within-round and two cross-round. FA and FR are totals over 4 × 24 placement cases. The
decision columns judge "truly better" by the mean of the measured times.

| k | estimator | median APE | under-rate | mean shortfall | p90 actual/pred | regret | p95 ratio | FA | FR | calib. s |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | median / pooled | 0.417 | 0.48 | 0.509 | 2.72 | 39.0% | 1.38 | 19 | 19 | 55 |
| 3 | mean / pooled | 0.484 | 0.43 | 0.343 | 2.15 | 25.5% | 1.33 | 14 | 22 | 55 |
| 3 | median / cond | 0.198 | 0.62 | 0.259 | 1.80 | 2.9% | 1.06 | 6 | 4 | 55 |
| 3 | mean / cond = trim20 / cond | 0.222 | 0.58 | 0.220 | 1.65 | 2.4% | 1.03 | 8 | 2 | 55 |
| 9 | median / pooled | 0.363 | 0.51 | 0.589 | 2.81 | 38.1% | 1.45 | 29 | 15 | 164 |
| 9 | mean / pooled | 0.474 | 0.44 | 0.304 | 1.94 | 21.8% | 1.32 | 4 | 27 | 164 |
| 9 | trim20 / pooled | 0.467 | 0.45 | 0.374 | 2.18 | 21.8% | 1.32 | 4 | 27 | 164 |
| 9 | median / cond | 0.190 | 0.62 | 0.219 | 1.63 | 1.9% | 1.04 | 2 | 4 | 164 |
| 9 | mean / cond | 0.210 | 0.57 | 0.182 | 1.53 | 0.8% | 1.01 | 2 | 2 | 164 |
| 9 | trim20 / cond | 0.197 | 0.59 | 0.198 | 1.57 | 1.3% | 1.02 | 2 | 3 | 164 |
| 17 | median / cond | 0.192 | 0.64 | 0.230 | 1.67 | 1.4% | 1.03 | 0 | 4 | 310 |
| 17 | mean / cond | 0.212 | 0.54 | 0.184 | 1.58 | 0.8% | 1.02 | 0 | 3 | 310 |
| 17 | trim20 / cond | 0.194 | 0.62 | 0.215 | 1.63 | 1.4% | 1.03 | 0 | 4 | 310 |

At k = 3, `mean / cond` and `trim20 / cond` coincide because trimming 20% of 3 samples drops none.
Every row, including k = 5 and the decisions judged by the median, is in `summary.txt`. The four
pairings are listed separately in `report.json`.

## Findings
1. **Conditioning is what matters.** Pooled estimators average 22–39% regret and 0–33 false
   admissions. Conditional ones average 0.8–3% regret and 0–9 false admissions, at every budget.
   The pooled median is the worst and does not improve with more samples: with cold and warm
   samples mixed in one bucket, the median follows whichever mode has more samples.
2. **Given conditioning, the choice of centre is second-order, and no single centre wins.**
   - The median has the lowest median APE (0.19–0.20) but underpredicts most often (61–64% of
     runs) and has a larger shortfall.
   - The arithmetic mean has the smallest shortfall and p90 tail at k ≥ 5, and the lowest regret
     at k ≥ 9 (0.8%).
   - The trimmed mean sits between the two and dominates neither.
   - The gaps between centres (≤ 1.5 points of regret) are within the spread between pairings
     (for example, `median / cond` at k = 9: 0.2% for 2>2 against 4.6% for 2>1).
   - **The trimmed mean committed as the runtime default in `86b1b2b` is not shown to be better
     than the mean or the median.** The bimodality does not, by itself, justify it.
3. **Every estimator underpredicts more often than it overpredicts.** Under-rate is 0.52–0.64 for
   the conditional estimators, and p90 actual/pred is 1.5–1.8: one held-out run in ten takes at
   least 1.5× its prediction. Admission's lower confidence bound has to carry that spread; this
   study did not test it.
4. **Calibration cost:** both devices and both states take 55 s at k = 3, 164 s at k = 9 and 310 s
   at k = 17. Most of that is idle and heating time. The conditional estimators are already at
   2–3% regret at k = 3. Going from 9 to 17 samples brings no clear gain.

## Limitations
- One machine (M4), 2 rounds, 2 ops.
- Single-op held-out workloads only: no multi-op graphs and no transfers.
- Held-out sizes interpolate inside the calibrated range; extrapolation was not tested.
- Protocol states are the extremes (300 ms idle vs 500 ms heated). The runtime's Cooling state was
  never visited.
- Decisions are a bare argmin of the centres: no lower-bound margin, spread or hysteresis, so this
  is not the runtime's full admission rule.
- Load varied from 1.9 to 8.1, and thermal state was not measured.
- No confidence intervals: differences between centres are within pairing-to-pairing variation.

## Not done
The runtime default estimator is unchanged: it is frozen at v0.1, and the choice belongs to the
owner and the reviewer.

## Addendum: confidence intervals (pre-registered, `ed7029c`)
- **Method:** `python/experiments/estimator_ci.py` (committed before it was run; it was known at
  the time that the point estimates above existed).
  - It uses a two-level cluster bootstrap: the 24 decision cases first, then the held-out runs
    within each case. B = 2000, seed 20261220.
  - Resampling is paired across estimators, pairings and budgets.
  - Predictions are not resampled, so the intervals are conditional on the calibration samples.
- **Cross-check:** the point estimates reproduce the table above (e.g. 39.0%, 25.5%, 2.9%, 2.4%,
  0.8%). Output: `ci.json`.

Mean regret over 4 pairings, with 95% intervals:

| k | median/pooled | median/cond | mean/pooled | mean/cond |
|---|---|---|---|---|
| 3 | 39.0% [21.9, 64.7] | 2.9% [1.1, 6.0] | 25.5% [14.1, 39.9] | 2.4% [0.7, 5.3] |
| 9 | 38.1% [16.3, 66.7] | 1.9% [0.5, 4.4] | 21.8% [9.2, 38.5] | 0.8% [0.0, 3.0] |

**Reduction from conditioning** (pooled − cond, in regret percentage points):
- It ranges from 20.5 to 37.1 points across centres and budgets.
- The lowest 95% lower bound is 6.3 points (trim20, k = 17).

**Pre-registered readings, both holding at every budget k ∈ {3, 5, 9, 17}:**
- **Conditioning reduces regret:** every LCB95(pooled − cond) is > 0.
- **No centre is distinguishable within the conditional estimators:** every interval for a
  difference between centres contains 0. All differences are within ±3.8 points.

**Limits:**
- One machine, two rounds, 24 cases.
- The intervals ignore calibration-sample variation beyond the cross-round pairings.
- The study ran at load 3.2–8.1, below the level where the label experiment
  (`label_load_m4/`) broke Metal labels.
