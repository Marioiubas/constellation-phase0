# Tracker variants on held-out data (M4): results

The protocol is pre-registered in `PROTOCOL.md` (commit `8d154a2`, made before any data
existed) and ran unchanged.
- **Run:** 15:30–15:43 on 2026-12-20, in the order Aw1 Ab1 Bw1 Bb1 Bb2 Bw2 Ab2 Aw2, all exit 0.
- **Raw data:** `raw_*.jsonl`, 280 records per run.
- **Logs:** `run_*.log`.
- **Evaluator output:** `report.json`.
- **Cleanup:** no load generator remained afterwards.
- **Redaction:** one unrelated private process name in the top-process snapshots was
  replaced with `[redacted-process]`. Nothing else was edited.
- **Label check:** the offline relabel at s = 3 ms reproduced every recorded label.

## Contamination (read this first)
**A separate Rust build from another project was running on the machine during most of this
experiment.** It was a `cargo test --release` compiling third-party crates, unrelated to this
repository and not started by this experiment.
- `rustc` appears in the top-process snapshots of **6 of the 8 runs** (Ab1, Ab2, Aw2, Bb1, Bb2,
  Bw1), at about 390–940% CPU summed. Only Aw1 and Bw2 are free of it.
- The 1-minute load average was 10–15 in the "no load" runs and 13–33 in the CPU-load runs.

**Consequences:**
- **Condition A was not unloaded.** In particular, the warm reference W (1.52 ms) and the fast
  threshold T (2.33 ms) come from Aw runs taken under partial load. W was 1.31 ms in
  `gap_probe_m4`.
- **The A/B contrast is weaker than designed.** The control for Q2 (Bw) barely showed the
  problem it was meant to show: Bw1 had **no** non-warm labels at all, and Bw had a 96–98% fast
  fraction.
- **The results below are reported as the pre-registered rules give them, but they are not
  evidence for or against either variant.** A clean rerun on an otherwise quiet machine is
  needed.

## Pre-registered results
**Q1 (GPU `settle`), spurious-cooling rate among fast matmul samples:**

| `settle` (ms) | 3 | 5 | 10 | 20+ |
|---|---|---|---|---|
| Bw1 | 0 | 0 | 0 | 0 |
| Bw2 | 0.115 | 0.010 | 0 | 0 |
| A and Bb runs (max) | 0.029 | 0.016 | 0 | 0 |

- By the rule, the candidate is **s\* = 10 ms**. Bw2 at 5 ms is 0.0104, just above the 0.01
  limit.
- **Caveat:** only one of the two Bw runs reproduced the label shift, so the candidate rests on
  one run.
- 10 ms lies within the duty probe's 5–100 ms fast-retention window, so it is not flagged as
  untestable. Its cost, missed real cooling, is still unmeasured here.

**Q2 (heating to a busy-time target), matmul warm-pass samples:**

| Run | Fast | Median (ms) | Labels warm / cooling / cold | idx-0 h ≥ 0.3 | Heat wall (ms) | Heat busy (ms) |
|---|---|---|---|---|---|---|
| Aw1 | 0.69 | 1.52 | 81 / 6 / 13 | 0.90 | 501 | 361 |
| Aw2 | 0.83 | 1.52 | 95 / 0 / 5 | 0.95 | 501 | 430 |
| Ab1 | 0.83 | 1.52 | 100 / 0 / 0 | 1.00 | 582 | 501 |
| Ab2 | 0.62 | 1.97 | 93 / 7 / 0 | 1.00 | 613 | 501 |
| Bw1 | 0.98 | 1.52 | 100 / 0 / 0 | 1.00 | 501 | 441 |
| Bw2 | 0.96 | 1.44 | 68 / 11 / 21 | 0.80 | 501 | 347 |
| Bb1 | 0.99 | 1.52 | 100 / 0 / 0 | 1.00 | 570 | 501 |
| Bb2 | 0.99 | 1.73 | 99 / 1 / 0 | 1.00 | 570 | 501 |

- **Pre-registered verdict: no effect.**
  - "Restores" fails because the Bb2 median is 13.7% above the Aw median (the limit is 10%).
  - "Partial" fails because Bb beats Bw by only 0.01 and 0.03 in fast fraction (≥ 0.10 needed).
- **That verdict says little:** the Bw control was already 96–98% fast, so there was no room
  for busy-target heating to show a speed improvement.

## Descriptive observations (not part of the decision rules)
- **Busy-target heating removed the `cold` labels.**
  - Every Bb idx-0 sample started with h ≥ 0.3, and Bb had 0 `cold` labels in 200 samples.
  - Bw2, the one run with a visible shift, had 21 `cold` labels.
- **Its cost:** the heat phase took 14–22% more wall time (570–613 ms against 501 ms).
- **Bw2 is a clean repeat of the `gap_probe_m4` pattern.** It had 32% non-warm labels while 96%
  of samples were fast, and it was the one B run without the concurrent build.
- **Fast Metal matmul 512³ times were multi-modal across runs** (about 1.31, 1.44, 1.52 and
  1.73–1.97 ms medians). So "fast" against a single threshold mixes several states. This is a
  limit of the method, not a finding about either variant.

## Status
- **Inconclusive** because of contamination.
- The direction is consistent with `gap_probe_m4`: a `settle` of about 10 ms removes spurious
  `cooling`, and busy-target heating removes the partly warm `cold` case. Neither is
  established.
- **Next step:** rerun the same protocol unchanged, with a quiet-machine check before each run.
  Proceed only if the 1-minute load is < 4 and no single process exceeds 50% CPU, and record a
  skip otherwise. That check is a protocol amendment, so it must be committed before the rerun.
- **No runtime change.**
