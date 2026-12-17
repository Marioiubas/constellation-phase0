# Cost-model calibration — Apple M4 (dev0 Metal, dev1 CPU)

Status: **first pass, measured on one machine. Not converged; Metal timing noise dominates.**

## What was wrong
The previously quoted "compute MAPE 11,539%" was the cost model's *online* error over
every observation, including predictions made from uncalibrated device priors and from
1-sample fits during calibration. It is unstable (279% on a re-run of the same code) and
says little about the fitted model the scheduler uses. Three real defects were behind it:

1. **Metric mixing.** Prior-based ("cold") predictions were averaged with fitted ("warm") ones.
2. **Absolute-error least squares** over samples spanning ~1000x in duration: the largest
   samples set the slope and launch-dominated small sizes were 100–190% off (holdout).
3. **Calibration range.** `bench` calibrated at <=64K elements / 64^2 and then predicted
   1M / 256^2 — a 16x extrapolation.

## Changes (`crates/constellation-core/src/calibrated.rs`, `calibrate_run.rs`, `cost.rs`, CLI `bench`)
- `LinearFit` is now weighted; compute and link fits use weight 1/y^2 (minimise relative
  error) and report residual std as a fraction of the mean. Sync stays unit-weight.
- `ErrorStat` gains `cold_count` / `cold_mape`; `count`/`mape`/`bias` cover fitted predictions only.
- `CostSnapshot` v2 (`SNAPSHOT_VERSION`); v1 fits are dropped on load (recalibrate).
- `bench` calibrates on sizes that bracket but exclude the workload (`--quick-calibrate`
  restores the old sizes), reports per-row CV and a median-oracle noise reference, and
  makes the bench rows (predicted before each run) the headline.
- Tests: `crates/constellation-core/tests/cost_fit.rs` (6). Workspace: 214 passed, 0 failed.

## Evidence: mean per-op bench MAPE (10 ops, 20 timed runs each, 1M elems / 256^2)

A/B, same binary flags, interleaved, old = commit 8bce61e:

| run | OLD Metal | NEW Metal | OLD CPU | NEW CPU |
|---|---|---|---|---|
| 1 | 128.6% | 32.6% | 10.6% | 11.5% |
| 2 | 65.4% | 43.2% | 11.5% | 13.6% |
| 3 | 78.8% | 35.1% | 15.9% | 13.1% |

New fit, bracketing vs old quick calibration sizes (interleaved, 4 rounds):
Metal 21.5–39.1% vs 23.5–33.7%; CPU 11.2–12.2% vs 11.1–17.3% — indistinguishable within noise.

## Reading it
- **Metal: ~2–3x lower error.** The gain comes from the relative-error fit, not the size grid.
  Remaining Metal error is mostly run-to-run noise: elementwise ops at ~0.1 ms show CV
  10–50%; low-noise ops (matmul, softmax_rows, CV <1%) predict within 4–13%.
- **CPU: unchanged at ~11–14%.** It sits a few points above its noise reference with a
  residual under-prediction on elementwise ops at 1M elements (cache transition between
  calibrated sizes). A single line per op cannot represent that.
- The "noise reference" (MAPE of always predicting the median) is not a strict lower bound;
  with a few very short outlier runs it exceeds the fitted model's error.

## Not done / next
- Piecewise (per-size, log-log interpolated) model to capture cache transitions.
- Separate GPU timing noise sources (clock ramp, timestamp resolution); longer runs or
  batching per submission would reduce it.
- Transfers: fitted link MAPE 15–70% with negative bias on Metal (under-prediction);
  not addressed in this pass.
- Whether the improved model changes any admission decision is untested.
