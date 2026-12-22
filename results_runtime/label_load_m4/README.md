# Clock-state labels under controlled load (M4): results

The protocol is pre-registered in `PROTOCOL.md` (commit `92bf7dc`, made before any data
existed). It ran unchanged.
- **Run:** 14:14–14:58 on 2026-12-20.
- **Instrument:** binary `f59141fb…`, source `54047c3`.
- **Exports:** eight, all exit 0, in the order A B C D D C B A.
- **Raw data:** `export_<cond><round>.json` and `run_<cond><round>.log`.
- **Evaluator output:** `report.json`, from `python/experiments/label_load_eval.py`.
- **Cleanup:** no load-generator process remained afterwards.

## Decision (pre-registered rule)
M1 is the fraction of warm-pass samples not labelled warm. M1c is the same for the cold pass.

| Condition | CPU labels | Metal labels |
|---|---|---|
| A, no load | reliable (M1 0, 0) | reliable (M1 0, 0) |
| B, CPU load (10 busy processes) | inconclusive (M1 0, 0.015) | **unreliable (M1 0.495, 0.375)** |
| C, GPU load (~56% duty Metal matmul) | reliable (0, 0) | reliable (0, 0) |
| D, CPU + GPU load | reliable (0, 0.010) | **unreliable (M1 0.350, 0.260)** |

- **Cold labels:** M1c was 0 in every export and every condition: no cold-pass sample lost its
  label. M1c is a deficit, so it does not show warm-pass samples labelled `cold`.
- **Where the warm labels went** (corrected 2026-12-22, see the note at the end): the warm-pass
  Metal samples not labelled warm were labelled `cooling` or `cold`.

  | Export | Warm-pass samples not labelled warm | labelled `cooling` | labelled `cold` |
  |---|---|---|---|
  | B1 | 99 of 200 | 25 | 74 |
  | B2 | 75 of 200 | 8 | 67 |
  | D1 | 70 of 200 | 32 | 38 |
  | D2 | 52 of 200 | 32 | 20 |

  Cold groups in those exports therefore mix cold-pass and warm-pass samples (4–17 of 40 Metal
  cold groups).

## Against the pre-stated expectations
- **E1 (A reliable): confirmed.**
- **E2 (GPU contention causes the Metal shift): not supported.**
  - GPU load alone (C) left Metal labels intact in both rounds.
  - **CPU load breaks Metal labels**, alone (B) or with GPU load (D).
- **E3 (CPU load breaks CPU labels): not supported as stated.**
  - CPU labels shifted by at most 1.5%, which is inconclusive under B and reliable under D.
  - It is the GPU's labels that CPU load breaks.

This matches the loaded export (`computemesh_export_m4/export_m4_r2.json`). The desktop load
there was mostly CPU, and its Metal M1 was 0.38.

## Interpretation (hypothesis, not tested here)
Metal work is submitted from host threads. When every core is busy:
- the gaps between submissions inside a warm batch grow;
- the heat tracker, which decays the device's heat during idle time, moves the device to
  `cooling`, or to `cold` once the heat falls below the threshold.

This was not measured directly. The export does not record submission gaps. Two readings are
possible:
1. **The tracker is right.** A host-starved GPU really does idle and lose clocks, so `cooling` is
   a correct label for a state the protocol didn't intend.
2. **The tracker is wrong.** The device stayed warm, and the label is an artefact of the
   tracker's idle-time model.

M1 measures departure from the intended pass state. It cannot separate these two readings.

## M2 (label against reference clock): not informative
M2 compares warm medians to the low-load pair, which comes from another session. Even in
condition A it was 0.05–0.55. M2 can't separate label errors from session-to-session drift,
consistent with the cross-session finding in `computemesh_export_m4/README.md`. It is reported in
`report.json` and not used.

## Conditions and limits
- **The load average is not a clean measure of outside load.**
  - The export itself drives every CPU core during calibration. A1, with no generator, went from
    2.1 to 9.3 by its end.
  - The 60 s gap between exports doesn't let the 1-minute average settle. A2 started at 16.1,
    after B2.
  - The logs record the top processes at the start and end of every export.
- One machine, two rounds per condition, no confidence interval. The synthetic loads are
  stand-ins for desktop load.
- **What this establishes:**
  - On the M4, Metal warm labels are reliable under GPU-only load.
  - They are not reliable when the host CPU is saturated.
  - Cold-pass samples kept their `cold` label in every condition. The converse fails under B
    and D: a `cold` label there does not mean a cold-pass sample.
- **What it does not establish:**
  - which of the two readings is right;
  - the load level at which labels start to fail (only "none" and "10 busy processes" were tried).

## Follow-up
`results_runtime/gap_probe_m4/` tests the two readings above with per-launch gap and duration
data. The pre-registered verdict is "mixed":
- `cooling` labels under host saturation are mostly an artefact (the GPU stayed fast);
- `cold` labels reflect a partly warm device after a heat phase thinned by host delays.

## Correction (2026-12-22)
The first version said that all the missing warm labels became `cooling`. The evaluator printed
only the `cooling` count, and M1c cannot show a surplus of cold labels. Most of them became `cold`
in B1, B2 and D1. `label_load_eval.py` now also reports `cold_surplus`, and `report.json` was
regenerated: only that field was added. M1, M1c, M2 and every decision are unchanged, and so are
the raw exports and the protocol. `gap_probe_m4/PROTOCOL.md` repeats the old wording and is kept
as registered; its F metric already counts both labels.
