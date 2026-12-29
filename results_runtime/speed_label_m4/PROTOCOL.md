# Speed label (M4): can the GPU's label follow its speed instead of its busy time?

Status: **registered on 2026-12-29, by the commit that adds the probe, runner and evaluator. No data exists
yet.** The owner approved it, including the two limits. Nothing here may change from now on.
- Probe: `crates/constellation-cli/examples/speed_label.rs`
- Runner: `scripts/vector/speed_label_run.sh`
- Evaluator: `python/experiments/speed_label_eval.py`

This would be a measurement. The rules are computed afterwards from a log, so no runtime code changes.
Adopting one needs the v0.1 freeze lifted and its own review.

## Why
The tracker calls the GPU `warm` once it has collected about 300 ms of busy time. `clock_coupling_m4`
showed (descriptive) that this can come out backwards: a slow GPU takes longer over the same work, so it
collects busy time faster. With both devices loaded, all 21 trials labelled `cold` had a fast GPU, and most
labelled `warm` had a slow one.

The device's own launches already show how fast it is. The question is whether that predicts the next one.

## Questions
- **Q1.** Does a label from recent speed, or from work done, predict the speed of the next launch better
  than the current label?
- **Q2.** Is it good enough to use?
- **Q3.** Does one label serve both a compute-limited and a memory-limited op? After a slow load, `matmul`
  ran at idle speed but `add` mostly did not.

## The rules compared
Each says `fast` or `slow` just before the timed launch.

| Rule | Says `fast` when |
|---|---|
| `now` | The current tracker says `warm` or `cooling`. A load is counted as one lump, as `heat_devices` does |
| `now_each` | The same, with every submission counted by itself, as ordinary launches are |
| `speed` | The median time of the last 3 load submissions is nearer to that op's warm time than to its cold time, and the last one ended less than 150 ms ago |
| `work` | As `now`, but a load adds its launches' *warm* time instead of the measured time, and the threshold is 150 ms instead of 300 ms |

- **"Nearer"** means below √(cold × warm). Submissions with several launches count per launch.
- **Where the numbers come from:** in the duty probe the GPU was mostly fast after 100 ms of idling and mostly
  slow after 200 ms, so 150 ms. The 150 ms of work was chosen on the `clock_coupling_m4` data.
- They are fixed at registration and not fitted to the new data.
- **The two current rules differ a lot.** Short gaps between submissions cost `now_each` heat. A new rule has
  to beat both.

## One trial
GPU only. Everything idles for 300 ms, then one preparation runs, then **one** launch is timed with nothing
else running. Its output is checked. For each load the log keeps the count, the busy time, the end and the
last 10 submissions.

| Preparation | What runs |
|---|---|
| `idle`, `idle2` | Nothing for 500 ms |
| `own` | `matmul` 512³ for 500 ms, one per submission |
| `short` | The same for 150 ms |
| `both` | As `own`, with the CPU loaded too |
| `full` | As `own`, but the GPU never waits (5 per submission, two in flight) |
| `full_20`, `full_100`, `full_300` | `full`, then 20, 100 or 300 ms of idling |
| `own_add` | `add` on 2²² elements for 500 ms, one per submission |
| `both_add` | The same, with the CPU loaded too |

- **Targets:** `matmul` 256³ (compute) and `add` 2²⁰ (memory), as in `clock_coupling_m4`.
- **`own_add` and `both_add`** test whether the speed of one kind of op predicts the other kind.
- **`full_*`** tests forgetting. `short` tests a burst too short to be sure of.

## What counts as fast
- **Reference times** come from a setup phase in each process, before any trial, for the two targets and the
  two load ops. Cold = median of 10 single launches, each after 1 s of idling. Warm = median of 10 single
  launches, each right after a `full` load (targets), or of the last 20 submissions of a 2 s load (load ops).
- **A timed launch is fast** if it takes less than √(cold × warm) of its op.

## Size
- **A block** is 11 preparations × 2 targets, 22 trials in shuffled order, about 18 s.
- **60 blocks** in two processes of 30, seeds 1 and 2: about 20 minutes with the setup.
- **Precision,** simulated for 540 loaded trials per op. The range runs from independent trials to trials
  that are alike within a block (correlation 0.3).

| True value | Found |
|---|---|
| Error rate 5% | "Good enough" in 53–98% of runs |
| Error rate 7% | "Good enough" in 20–56%; otherwise inconclusive |
| Error rate 20% | "Not good enough" in 86–100% |
| Gain 22 points (25% down to 3%) | "Better" in 99–100% |
| Gain 10 points | "Better" in 10–31%; otherwise inconclusive |
| No gain | "Not better" in only 8–25%; otherwise inconclusive |

  So the test finds a large improvement reliably. It is weak at proving that there is none.

## Statistics
- **Error rate** of a rule: the share of loaded trials (all but `idle` and `idle2`) where it said `fast` and
  the launch was slow, or the other way round. Per target op. The two kinds are also reported apart.
- **Gain** of a rule: the error rate of a current rule minus its own, on the same trials.
- **Intervals are 99%:** bootstrap, 10 000 draws, whole blocks resampled within each process.

## Decision rules
Per rule (`speed`, `work`) and per target op:

| Question | Yes | No | Otherwise |
|---|---|---|---|
| **Q1** Better than today? | Gain over `now` *and* over `now_each` wholly above 5 points | Either wholly below 5 points | Inconclusive |
| **Q2** Good enough? | Error rate wholly at or below 10% | Wholly above 10% | Inconclusive |

**Q3**, for each rule:

| Q2 for `matmul` | Q2 for `add` | Reading |
|---|---|---|
| Yes | Yes | One label serves both |
| Yes | No, or the reverse | One label is not enough; it would have to depend on the kind of op |
| Any other combination | | Not resolved |

- **A candidate** is a rule with "yes" to Q1 and Q2 for both ops. If both rules are, `work` is named only if
  its error rate over both ops is lower with a 99% interval that excludes 0. Otherwise it is `speed`, which has
  no threshold chosen on earlier data for this load and does not depend on how launches are counted.
- **10% is a limit for this test only.** VC0 condition 3 asks for 99% correct labels. Passing here does not
  meet it, and nothing here changes it.

## Checks
| Check | If it fails |
|---|---|
| Cold reference at least 2 times the warm one, in both processes | A target: that op. A load op: nothing is measured |
| At least 15% of the loaded trials are fast and at least 15% slow, per target op | That op: "not measured". Below that, a rule that always gives the same answer could come near the 10% limit |
| `idle2` and `idle` have the same share of fast launches (99% interval of the difference contains 0) | That op: "not measured" |
| The `full` loads: GPU busy for at least 95% of the load time | Nothing is measured |
| `now`, recomputed from the log, equals the label the runtime's own code gave, in every trial | The attempt |
| Every output is correct | The attempt |

## Conditions
As in `../clock_coupling_m4/PROTOCOL.md`: the same quiet-machine limits, at most 3 lost blocks per process,
void if unplugged or asleep, at most 3 attempts, and the first complete one is the result.

One machine only. No second "Apple M4" is available.

## What each outcome would mean
| Outcome | Consequence |
|---|---|
| A rule is better and good enough for both ops | A candidate for ADR-03 to replace the busy-time label on the GPU |
| Good enough for one op only | The label, or the prediction, has to depend on the kind of op |
| Better, but not good enough | ADR-03 keeps "decline when the label cannot be trusted" |
| Not better | The busy-time label stays, with its known fault |

No outcome changes the runtime, a level or a gate, or settles C1-R1. That one is about a saturated host,
which this test does not have at the moment of the timed launch.

## Known before registration
The rules were tried on `clock_coupling_m4`, the data that suggested them. These numbers are therefore too
good, and that data will not be used again. Wrong answers in `own`, `both` and `both_full` together:

| Rule | `matmul` | `add` |
|---|---|---|
| `now` | 72 of 174 (41%) | 40 of 174 (23%) |
| `work` | 7 of 174 (4%) | 28 of 174 (16%) |
| Mean speed of the whole load (that log has no single launches) | 24 of 174 (14%) | 37 of 174 (21%) |

- **`speed` itself has never been scored,** because that log has no single launches.
- **A short trial** (`TRIAL=1`, five blocks, 2026-12-29) launched no target. What it showed about the loads:

| Preparation | Loads that ended fast | `now` | `now_each` | At least 150 ms of work |
|---|---|---|---|---|
| `own` | 3 of 5 | `warm` in 5 | `cold` in 5 | 4 of 5 |
| `short` | 2 of 5 | `cold` in 5 | `cold` in 5 | 0 of 5 |
| `both` | 3 of 5 | `warm` in 2, the two slow ones | `cold` in 5 | 3 of 5 |
| `full` | 5 of 5 | `warm` in 5 | `warm` in 5 | 5 of 5 |
| `own_add` | 2 of 5 | `warm` in 5 | `cold` in 5 | 4 of 5 |
| `both_add` | 5 of 5 | `cold` in 5 | `cold` in 5 | 0 of 5 |

- **Changed because of the trial:** `now_each` was added; the expiry of `speed` went from 100 to 150 ms, because
  100 ms would have fallen exactly on `full_100`; "nearer to warm" replaced a fixed factor of 2, and the
  contrast check went from 2.5 to 2, because `add` 2²² differs only 2.8 times.
- **Changed while testing the evaluator on made-up data:** the share check went from 20% to 15%, so that
  `add` is not thrown out for being fast too often.
- **The timing path was checked with stand-ins** (`mul` on 2¹⁶ elements and `matmul` 64³, one block). Only the
  row count, the outputs and the label check were looked at.
- **The likely outcome** is a clear gain for `matmul` and not enough for `add`.
- **The speed is not simply fast or slow.** `matmul` launches sat at about 0.115, 0.16, 0.25 and 0.48 ms.
  Two classes are a simplification, kept because the tracker has classes too.
- Of the `matmul` launches after 800 ms of idling, 15 of 116 were fast. No rule here can see that, so
  `idle` is not scored.

## Limits
- One GPU, two target ops, two load ops, one session.
- A `speed` label needs the warm and cold time of every op and size it sees. The size tables may not have it.
- It says nothing about the CPU, which `clock_coupling_m4` found to depend on the GPU.
- No clock is read. Nothing carries over to a discrete GPU.
- `work` is tested on loads counted as lumps only. Counted one submission at a time, it would lose heat in
  the gaps, as `now_each` does.

## Running it
About 25 minutes on AC power with nobody using the Mac, from a clean checkout.

```bash
bash scripts/vector/speed_label_run.sh
```

After a complete attempt `<n>`:

```bash
python3 python/experiments/speed_label_eval.py --data results_runtime/speed_label_m4/attempt_<n> --json results_runtime/speed_label_m4/attempt_<n>/report.json
```
