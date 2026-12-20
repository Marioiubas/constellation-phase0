# Warm-pass gap probe (M4): results

The protocol is pre-registered in `PROTOCOL.md` (commit `b0c52aa`, made before any data
existed). It ran unchanged.
- **Run:** 15:04–15:15 on 2026-12-20, in the order A1 B1 B2 A2, 30 reps each, all exit 0.
- **Raw data:** `raw_*.jsonl`, 720 launches per run.
- **Logs:** `run_*.log`.
- **Evaluator output:** `report.json`, from `python/experiments/gap_probe_eval.py`.
- **Cleanup:** no load generator remained afterwards.

## Pre-registered result
| Metric | A (no load) | B (CPU saturated) |
|---|---|---|
| R: warm-pass Metal samples labelled non-warm | 0.065 (rounds 0.017, 0.113) | **0.325** (0.343, 0.307) |
| Labels: warm / cooling / cold | 561 / 21 / 18 | 405 / 77 / 118 |
| F: fast among non-warm-labelled | 0.51 | **0.86** |
| S: slow among warm-labelled | 0.17 | 0.005 |
| Tracker-seen gap, p50 / p90 / p99 (ms) | 0.31 / 0.60 / 6.8 | 0.26 / 5.5 / 10.2 |
| Fraction of gaps ≥ 3 ms (the GPU `settle`) | 0.05 | 0.21 |

- **Reproduction:** the label shift was reproduced (R(B) = 0.325 ≥ 0.05).
- **Pre-registered verdict: mixed.** F = 0.86 falls between 0.1 and 0.9.

## Descriptive breakdown (not part of the decision rule)
The breakdown is by op and label, under B. "Fast" means faster than the threshold
T = √(cold reference × warm reference); the threshold differs per op.

| Op | Label | n | Fast | Median duration | Median gap | Median heat h |
|---|---|---|---|---|---|---|
| matmul 512³ (T 2.16 ms) | warm | 184 | 0.99 | 1.52 ms | 0.25 ms | 0.361 |
| | cooling | 33 | 0.91 | 1.52 ms | 5.42 ms | 0.348 |
| | cold | 83 | 0.75 | 1.96 ms | 0.48 ms | 0.278 |
| add 2²⁰ (T 0.149 ms) | warm | 221 | 1.00 | 0.121 ms | 0.24 ms | 0.359 |
| | cooling | 44 | 0.98 | 0.120 ms | 4.91 ms | 0.340 |
| | cold | 35 | 0.94 | 0.123 ms | 3.81 ms | 0.273 |

Under B, 21 of 120 first samples taken right after heating were already labelled `cold`, and 24
were labelled `cooling`.

## Reading
The "mixed" verdict comes from two different mechanisms:

1. **`cooling` under host saturation is mostly an artefact.**
   - Host scheduling delays push the gap the tracker sees (median about 5 ms) past the GPU's
     3 ms `settle`.
   - The GPU was still fast: 91% for matmul, 98% for add, with the same median duration as
     warm-labelled samples.
   - The duty probe already says the M4 GPU stays fast through 5–100 ms of idle
     (`clock_state.rs` header). A 3 ms `settle` is shorter than the device's own behaviour,
     and host delay exposes this.
2. **`cold` under host saturation is a heat-accounting effect, and partly real.**
   - The gaps are short, but the tracker's heat is below the 0.3 threshold (median 0.278).
   - During the 500 ms heat phase, host delays between launches lower the GPU busy time that
     accumulates.
   - The device really was less warm: cold-labelled matmul samples took a median of 1.96 ms,
     between warm (about 1.3–1.5 ms) and cold (3.58 ms), and 75% were fast.

**Caveats:**
- **Condition A was not idle.** The 1-minute load average was 3.2–8.97 and the 15-minute average
  about 10, after the earlier experiments. That plausibly explains A's own 6.5% non-warm rate
  and 17% slow-among-warm.
- **The add 2²⁰ references barely separate on Metal** (cold 0.159 ms against warm 0.140 ms), so
  its fast/slow classification is weak. The matmul references separate clearly (3.58 against
  1.31 ms).
- **One machine.** "Fast" is measured against in-run references, not a clock reading.

## Consequences (proposals; no code changed, the runtime is frozen at v0.1)
- **A GPU `settle` of 3 ms is too short on a loaded host.** Candidates for ADR-03, to be tested
  under a new pre-registered protocol before any change:
  - a longer GPU `settle`, consistent with the duty probe's 5–100 ms;
  - measuring idle from device timestamps instead of the host clock.
- **The heat phase should be judged by accumulated busy time, not wall time.**
  - A calibrator that heats "for 500 ms" on a saturated host gives a partly warm device.
  - Heating until the tracker's heat reaches a target would make warm samples comparable across
    load.
- **Until then:** state-conditional placement and warm calibration should be trusted only on an
  unsaturated host. Unchanged from `label_load_m4/`.
