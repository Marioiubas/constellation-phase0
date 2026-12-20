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

---

# Pass 2: per-size model (`crates/constellation-core/src/size_table.rs`)

## Change
- Per (device, op) table on a quarter-octave log grid of the work feature; each bucket keeps
  its last 32 durations, value = median, spread = 1.4826·MAD of ln(t).
- Prediction: inside the measured range, linear interpolation in work between neighbouring
  bucket medians; above it, linear continuation using the global fit's slope; below it,
  the smallest bucket (launch floor). The global relative line remains the fallback.
- Calibration measures `softmax_rows` on 256-wide rows across the element grid (was square
  matrices capped at the matrix grid, which forced 1M-element softmax to be extrapolated).
- `bench` calibrates on a power-of-4 grid up to 2x the workload, excluding anything within
  25% of it; adds `interp%` = error of the plan-time prediction made before that size ever
  ran (pure calibration interpolation), and per-run (pred, actual) pairs in `--json`.
- `CostSnapshot` v3 (tables); v2 snapshots load fits only.
- Tests: 6 size-table tests added to `tests/cost_fit.rs`; workspace 220 passed, 0 failed.

## Evidence (1M elems / 256^2, 20 timed runs per op, mean over 10 ops)

Interpolation method, same binary, interleaved (temporary switch, since removed):

| CPU | linear interp | log-log interp | global line only |
|---|---|---|---|
| bench MAPE (size seen before) | 6.3 / 8.0 / 7.8% | 7.3 / 7.0 / 8.3% | 12.5 / 21.8 / 12.3% |
| unseen-size error (interp) | 13.8 / 25.2 / 15.6% | 22.1 / 24.8 / 20.7% | 23.9 / 32.6 / 24.2% |
| matmul unseen-size error | -9 / -18 / +16% | +62 / +90 / +67% | -10 / -18 / -11% |

Final code (linear + row-softmax calibration): CPU unseen-size error 13.2 / 13.2 / 13.7%;
softmax_rows +8 / +1 / -1% (was +18..+43%).

Final A/B vs previous commit d041ad8 (interleaved, 4 rounds):

| | OLD Metal | NEW Metal | OLD CPU | NEW CPU |
|---|---|---|---|---|
| mean per-op MAPE | 18.9–38.3% | 35.7–45.1% | 9.9–11.0% | 6.7–7.8% |
| mean bias | -21.9..+4.5% | +19.8..+34.2% | -7.6..-5.2% | +1.8..+3.5% |

## Reading it
- **CPU: improved and de-biased** (bench MAPE ~10.5% -> ~7.3%, bias ~-6% -> ~+3%; unseen
  sizes ~24% -> ~13.5%). Residual: two-input elementwise ops (add/mul/saxpy) at 1M are
  under-predicted ~30% from calibration alone; their 12 MB working set crosses a cache
  boundary inside the 256K..2M grid gap. Only a denser grid can resolve that.
- **Metal: no conclusion.** Elementwise ops at ~0.1 ms switch between clock regimes (~3x)
  within a single op's 20 runs (e.g. add 0.37 -> 0.13 ms, mul 0.13 -> 0.45 ms); short
  calibration bursts appear to catch the GPU in a slow state (interp over-predicts
  reduce_sum +324%, copy +298%). Model comparisons on Metal flip between rounds (the
  same-binary toggle favoured the table, the final A/B favoured the old line). Stable ops
  (matmul, softmax_rows, fill) predict within ~0–5% once a size has run.
  This is a GPU clock-state problem, not a size-model problem: it needs either a state
  variable (recent load / clock) or calibration under sustained load.

## Next candidates
- Calibrate Metal under sustained load (back-to-back submissions) and record the regime.
- Denser grid (power-of-2) where cache transitions matter, at higher calibration cost.
- Check whether any of this changes an admission decision (untested).

---

# Pass 3: sustained-load calibration (2026-12-18)

## What drives the Metal swings (probe)
`cargo run --release -p constellation-metal --example clock_probe` times `add` at 1M
elements (device time from GPUStartTime/GPUEndTime) under controlled load patterns.
Raw output: `metal_clock_probe_m4.jsonl`.

| scenario | p50 ms | p10..p90 ms |
|---|---|---|
| 2 s idle, then 40 back-to-back launches | 0.558 | 0.509..0.584 |
| launches separated by 50 ms idle | 0.523 | 0.459..0.568 |
| after 50 ms of 1024^3 matmul load | 0.119 | 0.116..0.120 |
| after 1000 ms of matmul load | 0.116 | 0.113..0.119 |
| after 300 ms of the op itself | 0.118 | 0.114..0.119 |
| 500 ms load, then 10 ms idle | 0.118 | 0.115..0.119 |
| 500 ms load, then 100 ms idle | 0.158 | first runs 0.478, 0.268, 0.190 |
| 500 ms load, then 500 ms idle | 0.540 | 0.526..0.567 |

Reading: a DVFS-style ramp. ~50 ms of sustained load moves the GPU into a state where this
kernel is **4.7x faster**; the state survives ~10 ms idle, decays within ~100 ms and is gone
by 500 ms. Short bursts of short kernels (calibration batches, the bench's per-run host
overhead) never reach it on their own. Single measurement session, one machine, load average
~2–3; not an OS-level clock reading (none is read), only its effect on kernel time.

## Change
- `CalibrationOptions.heat_ms` (serde default 0 = previous behaviour): before each
  (op, size) batch, `calibrate::heat` keeps the device busy with back-to-back 512^3 matmuls.
- `bench --heat-ms N` (default 100): heats before each calibration batch AND before every
  timed bench run, so predictions and actuals refer to the same (sustained) state.
  `--heat-ms 0` reproduces pass 2.
- `bench --grid-step {2,4}` (default 4) for the denser-grid experiment below.
- Runtime / `constellation calibrate` default stays heat 0: which state is "right" depends on
  the workload (see placement note).

## A/B: heat 0 vs heat 100 ms (same binary, interleaved, 3 rounds, 20 runs/op, 1M elems, 256^3 matmul)
Raw: `sustained_load_m4/heat_{0,100}_r{1,2,3}.json`.

| | Metal heat 0 | Metal heat 100 | CPU heat 0 | CPU heat 100 |
|---|---|---|---|---|
| mean per-op bench MAPE | 46.2 / 27.8 / 34.5% | 9.5 / 8.4 / 10.5% | 7.1 / 6.5 / 6.6% | 6.2 / 5.1 / 5.4% |
| run-to-run CV, add/mul/saxpy | 30–103% | 3–5% | 7–15% | 5–8% |
| add 1M actual (ms) | 0.31–0.38 | 0.122–0.126 | 0.144–0.156 | 0.170–0.174 |
| matmul 256 actual (ms) | 0.45–0.55 | 0.108–0.109 | 0.305–0.316 | 0.325–0.336 |

- **Metal is now predictable**: mean bench MAPE ~35% -> ~9.5%, consistent across rounds.
  Matmul and softmax_rows within 0–1%.
- Remaining Metal error is calibration-alone interpolation at the unseen 1M size
  (copy +52..+72%, relu +59..+63%, scale +50..+64%, reduce_sum +13..+19%), not clock noise
  (their CV is 4–7%). Bench MAPE for those ops is 6–30% because the online table only
  learns the exact size after the first runs.
- **CPU gets ~15–20% slower under sustained load** (add 0.15 -> 0.17 ms, softmax_rows
  0.92 -> 1.04 ms), but more predictable (MAPE ~6.7% -> ~5.6%).

## Placement consequence (measured, not yet acted on)
At 1M-element `add`, the faster device depends on the GPU's clock state:
idle-state Metal 0.31–0.38 ms vs CPU 0.14–0.16 ms (CPU ~2.3x faster); sustained Metal
0.12 ms vs sustained CPU 0.17 ms (Metal ~1.4x faster). A cost model calibrated in one state
gives the wrong placement in the other. The model has no state variable yet; heat-calibrated
numbers are right only for workloads that keep the GPU busy (e.g. LLM decode).

## Denser grid (power-of-2, heat 100, 3 rounds)
Raw: `sustained_load_m4/g2_r{1,2,3}.json`.

| | Metal step 4 | Metal step 2 | CPU step 4 | CPU step 2 |
|---|---|---|---|---|
| bench MAPE | 9.5 / 8.4 / 10.5% | 8.1 / 9.8 / 9.7% | 6.2 / 5.1 / 5.4% | 4.1 / 5.6 / 5.2% |
| mean abs unseen-size error | 20.7 / 22.6 / 24.0% | 18.9 / 41.5 / 20.0% | 23.3 / 15.5 / 13.2% | 14.2 / 10.2 / 11.4% |

Not adopted as default. CPU unseen-size error improves (~17% -> ~12%) but the add/mul/saxpy
-25% bias remains even with 512K and 2M neighbours; Metal is mixed (copy/relu/scale better,
add/mul/saxpy worse, one reduce_sum +223% outlier round). Bench MAPE (warm) is unchanged
within noise on both devices.

## Next candidates
- A device-state input to the cost model (time since the device was last busy, or a
  hot/cold table pair), so placement is right in both regimes; test whether it changes an
  admission decision.
- Bench a sustained mixed workload (both devices busy) rather than one op at a time.

# Pass 4: clock-state input (2026-12-20)

## Change
- `clock_state.rs`: per-device **heat**, a leaky integrator over busy time (+1 s per busy s,
  cap 50 ms, leak 0.2 s per idle s); `Warm` while heat >= 40 ms, else `Cold`. Parameters chosen
  to reproduce the pass-3 Metal probe (warm after ~40 ms continuous load, short-kernel streams
  below ~17% duty stay cold, warm for ~50 ms of idle). Same parameters for every device.
- `CostModel` gains defaulted methods `predict_compute_in` / `observe_compute_in` (per state),
  `device_heat`, `note_busy`, `record_compute` (labels a launch by the state at its start).
  `CalibratedCostModel` keeps a per-(device, op, **state**) size table next to the pooled one;
  a state with no table falls back to the pooled (state-blind) model. Snapshot v4 persists
  the state tables; v2/v3 still load. Heat itself is not persisted.
- Executor, calibration (every sample, warm-up and heating) and `Runtime::heat` account busy
  time. The scheduler simulator starts from each device's current heat and **advances it along
  the simulated timeline**, so a long plan warms its device (`NodePlacement.clock` records the
  assumed state). `cost::StateBlind` / `Runtime::plan_state_blind` give the old behaviour for
  comparison.
- `CalibrationOptions.cold_gap_ms`; `bench --regime cold|warm|both`, `--cold-gap-ms`
  (default 250). With `both`, calibration runs once per regime and bench runs **alternate**
  cold/warm per op, so the state-blind model sees a mixed history.
- Tests: 5 unit (probe scenarios, origin bug, overlap, cap) + 6 integration (per-state tables,
  fallback, labelling, snapshot v4/v3, scheduler picks the CPU when the GPU is cold and the
  GPU when warm, a 6-op plan going cold->warm after 3 launches).

## Measurement (M4, 1M elems, 256^3 matmul, 20 runs/op/regime, 2 rounds)
Cold = 250 ms idle before the run, warm = 100 ms of 512^3 matmul load before the run.
Raw: `clock_state_m4/both_r1.{txt,json}` (txt and json are two separate rounds).

| mean per-op bench MAPE | Metal cold | Metal warm | CPU cold | CPU warm |
|---|---|---|---|---|
| state-aware | 21.8 / 29.3% | 45.4 / 48.6% | 37.2 / 43.7% | 7.9 / 11.4% |
| state-blind | 23.9 / 27.5% | 52.7 / 71.6% | 48.0 / 43.9% | 129.6 / 104.1% |

Faster-device ranking per op (compute only, 10 ops x 4 device-state combinations = 40):
**state-aware wrong 1 / 2, state-blind wrong 17 / 11** (round 1 / round 2).

Findings:
- **The CPU has a large idle penalty too**, larger than the GPU's at this size: CPU `add` 1M
  0.32–0.64 ms cold vs 0.19–0.21 ms warm, `matmul` 256 0.95–1.50 vs 0.30–0.40 ms. The pass-3
  "CPU 15–20% slower under load" was CPU warm-vs-slightly-less-warm, not warm-vs-idle. So the
  placement flips come mostly from the **CPU's** state, and they happen when the two devices
  are in different states. When both share a state Metal wins 9/10 ops in both.
- The ranking gain is real but the per-op error is not good: Metal "warm" under alternation is
  only partly warm (add 0.33–0.40 ms vs 0.12 ms under pass-3 continuous heating, CV 40–46%),
  although the tracker labels every such run warm (200/200). The GPU governor remembers load
  over a longer window than the 50 ms integrator: 100 ms of load after 250 ms idle is not the
  same state as continuous load. Cold runs are noisy on both devices (CV 20–50%).
- State-blind error depends on history (it reflects whichever state its pooled table saw most
  recently); the state-aware model does not.

Not claimed: any end-to-end speedup, any admission (offload) decision changed on a real graph,
or that the integrator parameters hold for other kernels, sizes or machines. The ranking result
is on single-op compute time; real placement also pays host transfers.

## Next candidates
- Longer-memory state: a second, slower integrator (seconds scale) or a continuous warmth
  feature interpolating between the cold and warm tables; re-probe alternating idle/load.
- Per-device heat parameters (the CPU's penalty is likely thread-pool parking plus core
  frequency, with different time constants).
- Re-test on a multi-op graph where transfers are amortized, to see whether an admission
  decision changes.
