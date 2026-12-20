# Clock-state labels under controlled load (M4): pre-registered protocol

Status: **pre-registered.** This file, the runner (`scripts/vector/label_load_run.sh`) and the
evaluator (`python/experiments/label_load_eval.py`) are committed before any data exists. The
criteria below do not change after data collection starts. A change means a new experiment, and
the data from this one is kept.

Track: compute (VC0 negative control; roadmap open risk C1-R1). No G1/G2 relevance.

## Question
Under desktop load, the second M4 export (`computemesh_export_m4/export_m4_r2.json`, load
1.9 → 12.9) had two problems:
- **Label shift:** it labelled warm-pass Metal samples `cooling` or `cold`.
- **Label-vs-clock mismatch:** a warm-labelled group ran at the cold time.

A low-load pair showed neither. The question here is which kind of load produces each symptom,
and on which device.

## Instrument
`constellation mesh-capabilities` itself, unchanged. It uses the same binary as all earlier
exports (sha256 `f59141fb…`, source `54047c3`) and the default settings:
- cold pass: 9 samples per (op, size), with 300 ms idle before each;
- warm pass: 5 samples per (op, size), with 500 ms of heating before each batch.

The estimator probe is **not** used. It heats immediately before every run, so it can't
reproduce the batch structure in which the shift appeared.

## Conditions
Load generators run for the whole export, starting 15 s before it.

| Id | Load | Generator |
|---|---|---|
| A | none | — |
| B | CPU: 10 busy processes (one per logical core) | `yes > /dev/null` ×10 |
| C | GPU: continuous Metal matmul from a second process | `constellation --backends metal bench --no-calibrate --heat-ms 0 --ops matmul --matrix 1024 --repeats 200`, restarted in a loop |
| D | B + C | both |

- **GPU generator intensity** (measured once before any data): one iteration takes 2.54 s
  wall, 0.97 s user CPU. 200 × 7.2 ms of matmul kernel ≈ 56% GPU duty, at about 0.4 of a CPU
  core. This is moderate, not saturating, GPU load.
- **Order:** A B C D D C B A (two rounds per condition, mirrored to balance drift).
- **Between exports:** generators stopped, then 60 s idle.
- **Conditions:** load average and the top processes are recorded at the start and end of every
  export.
- **Safety:** the runner kills its generators on exit, including on interrupt.

## Metrics (per export, per device)
Per device there are 40 (op, size) combinations. The default counts are 9 cold-pass samples
(360 per device) and 5 warm-pass samples (200 per device).

- **M1, warm-label deficit** *(primary)*:
  - for each combination, take max(0, 5 − warm-labelled samples);
  - sum over the 40 combinations and divide by 200.
  - This is the fraction of warm-pass samples not labelled warm, net of any swaps that cancel
    out. It is therefore a lower bound.
- **M1c, cold-label deficit:** the same calculation for cold (out of 9 per combination, 360 per
  device).
- **M2, label-vs-clock outliers** *(descriptive only)*:
  - for each warm-labelled group, take its median divided by the reference warm median, i.e.
    the mean of the two low-load exports `export_m4_idle_a/b`;
  - report the fraction of groups with a ratio > 1.25.
  - Under load that shares the same device (CPU under B/D, Metal under C/D), a slower kernel is
    genuine contention, not a label error. M2 is therefore interpreted only for a device whose
    own resource is not loaded: Metal under B, CPU under C.

## Decision rule (per condition × device, over both rounds)
- **reliable:** M1 ≤ 0.01 and M1c ≤ 0.01 in both rounds.
- **unreliable:** M1 > 0.05 or M1c > 0.05 in either round.
- **inconclusive:** otherwise.

## Pre-stated expectations
These are not tests; they are written down so the outcome can't be fitted after the fact.
- **E1:** A is reliable for both devices (it replicates the low-load pair).
- **E2:** if GPU contention caused the shift seen in the loaded export, Metal is unreliable under
  C and D but not under B.
- **E3:** CPU load (B, D) makes CPU labels unreliable if host-side slowdowns stretch the warm
  batch past the tracker's warm window.

## Limits fixed in advance
- One machine, two rounds per condition, no confidence interval.
- The result is `physical` evidence for a characterization, not gate evidence.
- The synthetic loads are not the same as desktop load, so a mismatch with the loaded export's
  pattern is itself a finding.
- Thermal state is unmeasured (no unprivileged sensor on macOS).
- Every export and log is kept, including failed or aborted ones.
