# Tracker variants on held-out data (M4): pre-registered protocol

Status: **pre-registered.** This file, the runner (`scripts/vector/tracker_variants_run.sh`), the
evaluator (`python/experiments/tracker_variants_eval.py`) and the probe change (a `HEAT_MODE`
option and `heat` records in `crates/constellation-cli/examples/gap_probe.rs`) are committed
before any data exists. A one-rep smoke test checked the output format only and was discarded.
That smoke test showed a 500 ms wall-time heat phase giving 295–380 ms of GPU busy time with no
load.

Track: compute, C1-R1 / ADR-03 input. **No runtime change.** The variants are evaluated in the
probe and offline. Any adoption in the runtime needs the freeze lifted and its own review.

## Questions
- **Q1, `settle`:** which GPU `settle` value removes spurious `cooling` labels on fast samples
  under host saturation? The current value is 3 ms. `gap_probe_m4` motivated the question, and
  this run uses fresh data, so the motivating data isn't reused.
- **Q2, heat to a busy-time target:** does heating until the summed launch time reaches 500 ms
  (`HEAT_MODE=busy`) give warm samples under host saturation that are as fast as unloaded ones?
  The current method heats for 500 ms of wall time (`HEAT_MODE=wall`).

## Runs
- **Probe:** `gap_probe` on Metal only, 20 reps, matmul 512³ and add 2²⁰, 5 samples per warm
  pass.
- **Conditions:** A (no load) and B (10 × `yes`, started 10 s before).
- **Heat modes:** wall and busy.
- **Order:** Aw Ab Bw Bb Bb Bw Ab Aw, with 60 s idle and generators stopped between runs.

## Definitions
- **Primary op:** matmul 512³. Add is descriptive only; its cold and warm references barely
  separated in `gap_probe_m4`.
- **Fast/slow:** the threshold is T = √(C · W), with C the median `cold_ref` duration and W the
  median idx-0 sample duration, both from the Aw runs.
- **Offline relabel for `settle` s:**
  - `cold` if h < 0.3;
  - otherwise `cooling` if gap ≥ s;
  - otherwise `warm`.

  Here h and gap are the recorded heat and gap at launch start. This is exactly the tracker's
  `state()` with GPU parameters, so s = 3 ms must reproduce the recorded labels; the evaluator
  checks this.

## Metrics and decision rules
- **Q1:**
  - For s ∈ {3, 5, 10, 20, 50, 100} ms, compute the spurious-cooling rate: the fraction of
    **fast** warm-pass matmul samples relabelled `cooling`. Do this per run; the primary runs
    are the Bw runs.
  - The **candidate s\*** is the smallest s with a spurious-cooling rate ≤ 0.01 in both Bw runs.
  - **Limit:** no gap here is long enough for real cooling (≥ 200 ms per the duty probe), so
    this run can't measure the cost of a large s. Any s\* above the duty probe's 5–100 ms
    fast-retention window is flagged as untestable here.
- **Q2:** among warm-pass matmul samples (all labels), per run:
  - the fast fraction;
  - the median duration;
  - the fraction of idx-0 samples with h ≥ 0.3;
  - the heat-phase wall time (median).

  Decision:
  - **restores:** the fast fraction in both Bb runs is ≥ 0.95, and the Bb median is within 10%
    of the Aw median;
  - **partial:** the fast fraction in each Bb run exceeds the matching Bw run's by ≥ 0.10;
  - **no effect:** otherwise.

  The heating cost is the Bb heat wall time relative to Bw.

## Limits fixed in advance
- One machine, two runs per cell, no interval.
- "Fast" is relative to in-run references, not a clock reading.
- Host load may persist from earlier experiments. Load and the top processes are logged.
