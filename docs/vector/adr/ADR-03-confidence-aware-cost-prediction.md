# ADR-03: Confidence-aware cost prediction (draft)

Status: **draft for independent review. Design only; nothing here is implemented or authorized.**
- The v0.1 freeze stands. This belongs to v0.2 (held).
- It cannot be made final yet. See "What has to be settled first".
- Statements marked *(hypothesis)* have no measurement behind them.

## Question
Which estimator should the planner use, conditional on what, with what uncertainty, and how is the
lower bound on the gain computed?

## What v0.1 does
- **Estimate:** a per-size table for each (device, op, clock state). Each bucket holds a 20%-trimmed
  mean (`size_table.rs`).
- **Uncertainty:** the spread of the samples in the bucket, with a floor of 5% of the mean.
- **Bound:** `LCB = net_mean − 1.645 × (sum of every component's std)`. A split is admitted when the
  LCB exceeds 50 µs, or 75 µs if it was not admitted before (`admission.rs`).

## Evidence
1. **Conditioning on clock state is what matters.** Pooled estimators had 22–39% mean regret and
   conditional ones 0.8–3%. No centre (mean, median, trimmed mean) could be told apart from another
   (`results_runtime/estimators_m4/`; one machine, 24 cases, single ops).
2. **Predictions run low.** Conditional estimators under-predict in 52–64% of runs, and one run in
   ten takes at least 1.5 to 1.8 times its prediction (same study).
3. **Calibration spread is not prediction error.** The study compared centres only. Whether the
   v0.1 bound covers what it claims to has never been measured.
4. **The bound counts one device's error twice.** `offload_candidate` puts `baseline std + primary
   std` into `t_saved`. Work that stays on the same device in both plans appears in both, although
   its error largely cancels in the difference.
   - Worked example (arithmetic, not a measurement): two equal kernels of 2 ms on either device,
     with relative std r. The predicted gain is 2 ms. The v0.1 std is 4r + 2r = 6r ms, so the LCB is
     positive only for r < 0.20. If the shared device's error were fully common to both plans, the
     std would be 2r ms and the limit r < 0.61.
5. **The bound also ignores the other branch.** It adds up std only along the predicted critical
   path. When two branches finish at nearly the same time, the later of the two is on average later
   than either prediction. Here v0.1 is too optimistic, not too careful.
6. **One admission decision was unstable.** In pass 6, `matmul_512` with both devices warm was
   admitted in the first two rounds of one run (LCB about +1.3 ms) and declined in the next five
   (about −1.3 to −2.5 ms). The split was the fastest placement measured, by 17%, from two samples
   (`results_runtime/admission_m4/run1.jsonl`). The cost model was still learning during that run,
   which may be the reason *(hypothesis)*.
7. **Metal's warm labels fail when the host CPU is saturated.** 26–50% of warm-pass samples lost
   their label (`results_runtime/label_load_m4/`). This is open problem C1-R1.
8. **One device's state changes the other's speed.** With only the GPU heated, the CPU was labelled `cold`
   but ran in 0.26 of its cold time (median of 12 graphs, 0.20–0.43). With both heated, the GPU took 1.3
   to 3.5 times longer than when heated alone (`results_runtime/placement_oracle_m4/`; descriptive, not
   registered).
   - **Registered test (2026-12-29, `results_runtime/clock_coupling_m4/`):** confirmed for the CPU, at 0.17
     of its cold time for both ops. GPU activity is sufficient for it; the host work beside it is not. A
     `warm` CPU was not affected.
   - **The GPU half was not measured,** because its labels failed. Afterwards it was seen that they came
     out backwards when both devices were loaded: slow GPUs were labelled `warm`, because the tracker adds
     up busy time. After such a load `matmul` ran at idle speed, but `add` mostly did not. A label that uses
     speed instead has a registered protocol and no result yet: two attempts are void (`results_runtime/speed_label_m4/README.md`).
9. **The v0.1 bound admitted a losing split.** `mm2_128` with a `cold` CPU was split in 26 of 26 plans and
   took 27–63% longer than all-CPU. In 5 of 48 cases a clearly faster split was not chosen (same source,
   descriptive).

## Proposed decision
1. **Keep the state-conditional size tables and the current centre.** Nothing measured supports
   replacing the centre.
2. **Take uncertainty from prediction errors, not calibration spread.** Keep the ratios
   actual / predicted from held-out runs, per (device, op class, clock state). Hold out whole sizes
   and graphs, not repeats of a size that was calibrated.
3. **Compute the bound on the paired difference.** Replay both plans many times. Each replay draws
   one error ratio per device from that history and applies it to both plans, plus a smaller draw
   per kernel. The bound is the 5th percentile of (baseline − split).
   - Shared error then cancels (evidence 4), and the later-of-two-branches effect is included
     (evidence 5).
   - How much of the error is shared per device is unknown *(hypothesis: most of it, through clocks
     and power)*. It has to be measured before the split between the two draws is fixed.
4. **Decline when the model is outside what it knows.** That means no split if any kernel or
   transfer on either plan has:
   - a size outside the measured range;
   - too few held-out errors for its (device, op class, state);
   - a calibration from another driver, OS build or device (ADR-01);
   - a clock-state label that cannot be trusted, for example because the host is saturated.

   The fallback is the best single device, chosen without the untrusted state. It is not a refusal
   to run.
5. **Record why.** Reasons such as `out_of_range`, `too_few_errors`, `stale_calibration` and
   `state_unknown` go in a new field. `DecisionReason` is a public v0.1 enum without
   `#[non_exhaustive]`, so a new variant could break existing callers.

## Alternatives rejected
| Alternative | Why not |
|---|---|
| Keep the sum of stds | Double-counts shared error (evidence 4) and misses near-ties (evidence 5). It stays as the baseline to beat |
| Assume independence and add variances | Nothing shows the errors are independent. Clocks and power are shared, so they probably are not |
| Lower z until splits are admitted | Tunes a number to a result. It would admit bad splits as readily as good ones |
| Pooled, state-blind estimates | 22–39% regret (evidence 1) |
| Change the centre to mean or median | No measured difference between centres (evidence 1) |
| A learned regression over op features | Needs far more data than one machine gives, and extrapolates silently, which point 4 forbids |

## How it would be accepted
Fixed in a pre-registered protocol before any data, against the v0.1 rule on the same runs:
1. **Coverage:** the 5% bound is broken in about 5% of held-out cases, reported per clock state and
   with an interval.
2. **Regret:** no worse than v0.1, and better by the VC1 rule. A lower prediction error with worse
   regret counts as a failure.
3. **False admits:** none on the single-device control graphs.
4. **Decision stability:** the same case, state and calibration gives the same decision.

**Negative controls:**
- a saturated host must produce `state_unknown`;
- a size beyond the calibrated range must produce `out_of_range`;
- shuffling the stored errors between devices must make coverage worse. If it doesn't, the errors
  carry no information.

**Rollback:** off by default, with the v0.1 rule beside it (roadmap §3).

## What has to be settled first
| Open point | Settled by |
|---|---|
| Can the tracker's labels be fixed (`settle`, busy-time heating)? | Not by these two (`tracker_variants_m4`, rerun of 2026-12-28). `settle` 10 ms removes false `cooling` labels only. Busy-time heating gives `warm` labels on samples of which a fifth are slow. Point 4 of the decision is still needed |
| At what CPU load do labels fail? | Not planned yet |
| Is pass 6's regret real, or an effect of comparing at most four placements? | **Still open.** `placement_oracle_m4` ran on 2026-12-29: Q1 inconclusive, Q2 not usable |
| Is one clock state per device enough (evidence 8)? | **Not for the CPU on the M4; not measured for the GPU** (`clock_coupling_m4`, 2026-12-29). Points 1 and 2 of the decision assume that it is, so they need revising: a `cold` CPU would at least need to know whether the GPU was just busy |
| Do errors shared by a device really cancel? | Not analysed yet. `placement_oracle_m4` has every placement's prediction beside its time, on the M4 |
| Does any of this hold on a discrete GPU? | X3–X5 on the Windows PC |

## Questions for the reviewer
1. Should the gain threshold stay absolute (50 µs), or also scale with the baseline time?
2. When the clock state is unknown, should the planner assume the slower state for both plans, or
   use the state-blind estimate?
