# Placement oracle (M4): pre-registered protocol

Status: **registered by the commit that adds this file. No data exists yet.**
- Probe: `crates/constellation-cli/examples/placement_oracle.rs`
- Runner: `scripts/vector/placement_oracle_run.sh`
- Evaluator: `python/experiments/placement_oracle_eval.py`

This is a measurement. It changes no runtime behaviour, and it is not a VC1 gate run: VC1 asks
for at least 30 graphs and this has 12.

## Why
Pass 6 reports about 2% mean regret for the state-aware planner. Its "best" was the fastest of at
most four placements: all-GPU, all-CPU and what the two planners chose. It was never compared with
the other splits, so the true regret could be higher. Two more things could have flattered it:
- **It picked the winner from the same samples it then judged.**
- **Its cost model kept learning during the experiment.**

## Questions
- **Q1.** On small graphs, how much faster is the best of *all* placements than the best of the
  pass 6 set?
- **Q2.** What is the planners' regret against the best of all placements?
- **Q3.** Does the state-aware planner split a graph where splitting cannot help?

## Setup
- **Devices:** Metal and CPU on the M4. A graph with n nodes has 2ⁿ placements.
- **Graphs:** 12, with 3 to 5 nodes, 224 placements in all.

| Name | Graph | Nodes |
|---|---|---|
| `mm2_{64,128,256,512}` | a@b + b@a | 3 |
| `mm3_512` | (a@b + b@a) + a@a | 5 |
| `mmsoft_{256,512}` | relu(a@b) + softmax(c@d) | 5 |
| `asym_512` | a@b + relu(0.9c) | 4 |
| `chains2_{1M,4M}` | relu(0.9a) + relu(1.1b) | 5 |
| `chain3_{64K,4M}` | relu(0.9a + b) | 3 |

- **Single-device controls:** `mm2_64`, `chain3_64K` and `chain3_4M`. The chains have no parallel
  branches. `mm2_64` is expected to be too small to repay a transfer.
- **Clock states:** each graph in all four of {GPU cold, warm} × {CPU cold, warm}, which makes 48
  cases. Preparation as in pass 6: 300 ms idle, then 500 ms of heating for the warm devices. It is
  repeated before every single run and every planning call.
- **Calibration:** both states, at the graphs' own sizes (9 cold repeats, 3 warm). The cost model
  is then **frozen**. Clock-state tracking continues.

## Stages
1. **Selection:** 3 reps. Each rep times all 896 (case, placement) pairs in one shuffled order and
   records what both planners choose. From the medians, for each case:
   - `full` = the fastest of all placements;
   - `restricted` = the fastest among all-GPU, all-CPU and the planners' stage-1 choices.
2. **Measurement:** 10 reps, fresh samples. Each rep takes the cases in shuffled order. For each
   case it asks both planners, then runs these in shuffled order: the three fastest from stage 1,
   all-GPU, all-CPU, `restricted`, the planners' current choices, and `full` a second time.

**Only stage 2 is used for results.** The seed is 1.

## Statistics
- **Time:** the runtime's `wall_time` (uploads, compute, transfers, downloads), as in pass 6. It
  leaves out planning; the whole-call time is recorded as `host_ms`.
- **Per case,** from medians over reps:
  - gap = T(restricted) / T(full) − 1;
  - regret, low estimate = T(planner's choice) / T(full) − 1;
  - regret, high estimate = T(planner's choice) / (fastest measured in stage 2) − 1;
  - same-against-same = T(full, second time) / T(full) − 1.
- **The two regret estimates bracket the truth on average.** `full` may not be the true best, which
  makes the first too low. The second takes the winner of noisy medians, which makes it too high.
- **Set level:** the mean over the 48 cases. The 95% intervals come from a percentile bootstrap
  with 10 000 draws. It resamples graphs, with a graph's four cases kept together, and reps, with
  one draw of reps used for all cases.

## Decision rules
- **Same-against-same control:** its 95% interval must contain 0. If not, Q1 is inconclusive and Q2
  is not used.
- **Q1:**
  - **adequate** if the upper 95% bound of the mean gap is ≤ 2 points;
  - **not adequate** if the lower bound is > 2 points;
  - **inconclusive** otherwise.
  - Two points is the size of the regret pass 6 reported. A larger gap would more than double it.
- **Q2:** both estimates are reported with intervals, for both planners, plus the blind − aware
  difference. They are compared with VC1's proposed 5%, but no pass is claimed. Q2 is used only if
  at least 99% of stage-2 planning calls carry the clock-state labels the protocol intended.
- **Q3:** passes if the state-aware planner never splits a control graph in stage 2.

**Reported, not decided on:** the number of cases whose gap has a lower 95% bound above 5% (about
one in 40 such intervals errs on that side by chance), how often the best placement is a split, and
the rank correlation between predicted and measured times.

**If Q1 is "not adequate",** the pass 6 regret is to be cited only as "against at most four
placements", wherever it appears.

## Conditions
- **Quiet-machine limits:** the same as in `tracker_variants_m4/AMENDMENT_1.md`. Before the start:
  load below 4, no process above 50% CPU, all others together at most 150%. During the run: the two
  CPU limits, checked every 5 s.
- **Outside work during calibration or stage 1** makes the attempt invalid.
- **Outside work during stage 2** drops that whole rep, for every case. A rep also owns the 10 s
  after it, because `ps` lags. At least 8 clean reps must remain.
- **A wrong output or a node on the wrong device** makes the attempt invalid.
- **Attempts:** at most 3. The first complete one is the result, and all are kept and reported. If
  a complete attempt fails the evaluator's checks, the result is "not measured".
- None of these conditions looks at a measured time.

## Known before registration
- The probe was run twice with tiny settings (2 or 3 graphs, 5 or 20 ms preparation) on a busy
  machine, to check that it and the evaluator work. That output set no threshold and is not kept.
- In pass 6, the only split that was measured fastest beat both single devices by 17% and was
  declined. A gap on the 512³ graphs would therefore not be a surprise.
- On made-up data, 5% noise per run is enough to reach "adequate" when there is no gap. 10% is
  borderline, and at 20% the result is inconclusive.

## Limits
- One machine, one process, at most 5 nodes and 5 kinds of graph. It says nothing directly about
  larger graphs.
- Pass 6 used graphs of 5 to 65 nodes, so this tests its method, not its exact cases.
- Metal and CPU share memory and power here. Nothing carries over to a discrete GPU.
- The baseline is Constellation's own kernels, not a vendor library.
- Labels are trusted only on a quiet host (open problem C1-R1).

## Running it
About 90 minutes on AC power with nobody using the Mac, from a clean checkout. **Not while the
tracker-variants rerun is waiting or running.**

```bash
bash scripts/vector/placement_oracle_run.sh
```

After a complete attempt `<n>`:

```bash
python3 python/experiments/placement_oracle_eval.py --data results_runtime/placement_oracle_m4/attempt_<n> --json results_runtime/placement_oracle_m4/attempt_<n>/report.json
```
