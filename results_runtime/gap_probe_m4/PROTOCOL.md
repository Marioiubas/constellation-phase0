# Warm-pass gap probe (M4): pre-registered protocol

Status: **pre-registered.** This file, the probe (`crates/constellation-cli/examples/gap_probe.rs`),
the runner (`scripts/vector/gap_probe_run.sh`) and the evaluator
(`python/experiments/gap_probe_eval.py`) are committed before any data exists. A two-rep smoke
test checked the output format only and was discarded.

Track: compute, C1-R1 follow-up to `results_runtime/label_load_m4/`. No G1/G2 relevance.

## Question
Under host-CPU saturation, the warm pass labels 26–50% of Metal samples `cooling`. Two readings
are possible:
- **(1) Real cooling:** the GPU really idled and was slower.
- **(2) Artefact:** host-side delays appeared to the tracker as device idle (the GPU `settle` is
  3 ms), while the GPU stayed fast.

## Instrument
`gap_probe` reproduces the calibrator's warm pass on the raw device:
- one warm-up launch;
- 500 ms of back-to-back 512³ matmul;
- 5 back-to-back samples.

It replicates the tracker exactly with the public `Heat` / `HeatParams::for_kind`, accounting as
`run_noted` does.
- **Recorded per launch:** the label, the idle gap the tracker saw, the completion duration (GPU
  timestamps for Metal), the host time and the heat.
- **Cold reference, each rep:** 300 ms idle, then one launch.
- **Targets:** matmul 512³ and add 2²⁰, on Metal and CPU.
- **Reps:** 30 per condition run.

## Conditions and order
- **A:** no load.
- **B:** 10 × `yes > /dev/null` (one per logical core), started 10 s before the probe.
- **Order:** A B B A. Generators are killed after each B, followed by 60 s idle.

## Classification (fixed in advance)
For each (device, op):
- the cold reference C is the median of the `cold_ref` durations in condition A;
- the warm reference W is the median of the idx-0 sample durations in condition A;
- the threshold is T = √(C · W);
- a sample is **fast** if its duration < T, otherwise **slow**.

## Metrics and decision rule (Metal; CPU reported but not decided, since CPU load slows CPU kernels genuinely)
- **R, reproduction:** the fraction of warm-pass Metal samples labelled non-warm, under B and
  under A.
  - If R(B) < 0.05, the shift was not reproduced, and the result is **inconclusive**.
- **F, primary:** among Metal warm-pass samples labelled `cooling` or `cold` under B, the
  fraction that are **fast**.
  - F ≥ 0.9 → **artefact** (reading 2).
  - F ≤ 0.1 → **real cooling** (reading 1).
  - Otherwise → **mixed**.
- **S, secondary:** among Metal warm-pass samples labelled `warm`, the fraction that are
  **slow**, per condition. This is the opposite error: labelled warm, ran cold.
- **Gaps:** p50, p90, p99 and the fraction ≥ 3 ms of the tracker-seen gap, per device and
  condition.

## Limits fixed in advance
- One machine; two runs per condition; no interval.
- The probe drives raw devices rather than the full calibrator, so it excludes per-size buffer
  allocation, though the accounting and labels are the same code path.
- "Fast" is defined relative to this run's references. It is not a clock reading: macOS gives
  no unprivileged GPU clock.
