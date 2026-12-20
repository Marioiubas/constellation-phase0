# Cold-timing A/B: median+static split vs trimmed-mean+dynamic split (M4, 2026-12-20)

**Result: NEGATIVE / inconclusive. The new bundle did not reduce cold/cold regret.**

## Builds
- **old**: commit `29e0609` (pass-6 baseline: log-median size-table buckets, static CPU work
  split) plus `old_build_patch.diff`. The patch only lets the probe read `COLD_REPEATS`.
- **new**: commit `41f604e` (dynamic CPU work split) plus the size-table estimator change (bucket
  value = 20%-trimmed linear mean; spread = max(log-MAD, trimmed CV)) and the same
  `COLD_REPEATS` probe line. This is the tree of the commit that adds this file. It was built
  before that commit, from an identical working tree.
- Binary digests: `binaries.sha256`.
- Toolchain and OS: Rust 1.100.1, macOS 26.5.2, Apple M4 (4P + 6E), Metal + CPU.

## Protocol (fixed before the run, not changed)
- Each build ran the pass-6 probe:
  `ROUNDS=7 COLD_REPEATS=9 ./target/release/examples/admission_probe`.
- **Same for both builds:**
  - 5 graphs × 4 GPU/CPU cold/warm state pairs;
  - 300 ms idle, then 500 ms concurrent heating of the "warm" devices;
  - hysteresis reset;
  - aware and blind plans;
  - every candidate executed pinned, in rotating order;
  - the oracle is the lowest median wall time;
  - calibration cold (repeats 9, 300 ms gap) and warm (repeats 3, 500 ms heat).
- **Execution order (one process each):** old r1 → new r1 → old r2 → new r2.
  - Start times: 07:36, 07:45, 07:55, 08:04.
  - End time: 08:13.
  - Load averages at those times: 6.4, 2.4, 4.3, 12.5, 8.2.
- **Thermal state:** unmeasured (no unprivileged temperature counter on macOS). Load averages
  are the only recorded condition.
- **Interference (disclosed):** `scripts/check_all.sh` ran on the same machine from 08:02:20 to
  08:06:31. It overlapped the last ~2 min of **old r2** and the first ~2 min of **new r2**,
  which is new r2's calibration phase. Treat new r2 as contaminated.

## Raw files
- `{old,new}_r{1,2}.jsonl`: one line per (graph, state pair), with every round's decisions,
  the median measured time per candidate, the oracle, and the regret.
- `{old,new}_r{1,2}.txt`: the console table.

## Results

| | old r1 | new r1 | old r2 | new r2 (contaminated) |
|---|---|---|---|---|
| mean regret, state-aware | 3.7% | 4.8% | 6.9% | 10.0% |
| mean regret, state-blind | 29.8% | 30.1% | 7.4% | 22.8% |
| best picks, aware / blind (of 20) | 15 / 10 | 15 / 12 | 15 / 16 | 16 / 11 |
| cold/cold aware regret per graph (8×1M, 32×1M, 8×4M, mm256, mm512) | 0, 43, 29, 0, 0 | 0, 31, 20, 0, 0 | 0, 19, 14, 0, 72 | 0, 26, 21, 85, 0 |
| outputs correct | all | all | all | all |

**Reading:**
- The between-build difference (about +1 to +3 points of mean regret, new worse) is smaller
  than the round-to-round swing within either build (3.7% → 6.9% for old).
- No improvement is shown.
- The same cold/cold cases, the 32×1M and 8×4M chains, miss under **both** estimators. These
  misses are therefore not explained by the size-table estimator.
- Candidate cause, untested: per-graph time outside the ops. `cold_graph_probe` measured 2–4 ms
  of non-op, non-transfer GPU wall time.
- Compared with pass 6 (3 cold repeats), 9 cold repeats did not visibly help the old build
  either: 3.7% / 6.9% now against 3.4% / 0.7% then, on different days and loads.

## Status of the estimator change
It is committed separately, so this comparison stays reproducible. It is **not shown to be
better**. Which estimator is the default is to be decided by the controlled estimator comparison
the owner requested:
- candidates: median, arithmetic mean, trimmed mean, and state-conditional vs pooled;
- the same raw samples for all;
- held-out workloads;
- reported: median error, one-sided underprediction, tail latency, false admits and rejects,
  calibration cost.
