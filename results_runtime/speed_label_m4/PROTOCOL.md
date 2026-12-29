# Speed label (M4): can the GPU's label follow its speed instead of its busy time?

Status: **draft, not registered.** No probe, runner or evaluator exists, and no data. The owner has
approved the two limits. The rest can still change until it is registered.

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
| `now` | The current tracker says `warm` or `cooling` |
| `speed` | The median slowdown of the last 3 load launches is below 2, and the last one ended less than 100 ms ago |
| `work` | As `now`, but each launch adds its *warm* time instead of its measured time, and the threshold is 150 ms instead of 300 ms |

- **Slowdown** = a launch's device time / the warm time of that op and size.
- **Where the numbers come from:** 2 is about the middle (geometric mean) between warm and cold, which differ
  about 4 times. 100 ms is the longest idle time after which the duty probe still found the GPU mostly fast.
  150 ms was chosen on the `clock_coupling_m4` data.
- They are fixed at registration and not fitted to the new data.

## One trial
GPU only. Everything idles for 300 ms, then one preparation runs, then **one** launch is timed with nothing
else running. Its output is checked. The end and device time of every load launch are logged.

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
- **Reference times** come from a setup phase in each process, before any trial: warm = median of the last
  20 launches of a 2 s `full` load; cold = median of 10 single launches, each after 1 s of idling. Both are
  taken for the two targets and the two load ops.
- **A timed launch is fast** if it takes less than √(cold × warm) of its op.

## Size
- **A block** is 11 preparations × 2 targets, 22 trials in shuffled order, about 18 s.
- **60 blocks** in two processes of 30, seeds 1 and 2: about 20 minutes with the setup.
- **Precision:** that gives 540 loaded trials per op. If trials were independent, a 99% interval would be
  about ±2.5 points at an error rate of 5%, and ±3.5 at 10%. Trials in one block may be alike, so the real
  one can be wider. This has to be simulated before registration.

## Statistics
- **Error rate** of a rule: the share of loaded trials (all but `idle` and `idle2`) where it said `fast` and
  the launch was slow, or the other way round. Per target op. The two kinds are also reported apart.
- **Gain** of a rule: the error rate of `now` minus its own, on the same trials.
- **Intervals are 99%:** bootstrap, 10 000 draws, whole blocks resampled within each process.

## Decision rules
Per rule (`speed`, `work`) and per target op:

| Question | Yes | No | Otherwise |
|---|---|---|---|
| **Q1** Better than `now`? | Gain wholly above 5 points | Gain wholly below 5 points | Inconclusive |
| **Q2** Good enough? | Error rate wholly at or below 10% | Wholly above 10% | Inconclusive |

**Q3**, for each rule:

| Q2 for `matmul` | Q2 for `add` | Reading |
|---|---|---|
| Yes | Yes | One label serves both |
| Yes | No, or the reverse | One label is not enough; it would have to depend on the kind of op |
| Any other combination | | Not resolved |

- If both rules pass, the one with the lower error rate over both ops is named, but only if the 99% interval
  of the difference excludes 0. Otherwise `speed` is preferred, because it has no threshold that was chosen
  on earlier data for this GPU load.
- **10% is a limit for this test only.** VC0 condition 3 asks for 99% correct labels. Passing here does not
  meet it, and nothing here changes it.

## Checks
| Check | If it fails |
|---|---|
| Cold reference at least 2.5 times the warm one, for each op used | Nothing is measured for that op |
| At least 20% of the loaded trials are fast and at least 20% slow, per target op | That op: "not measured", because a constant answer would look good |
| `idle2` and `idle` have the same share of fast launches (99% interval of the difference contains 0) | That op: "not measured" |
| `full`: GPU busy for at least 95% of the load time | Nothing is measured |
| `now`, recomputed from the log, equals the label the runtime's own code gave, in every trial | Nothing is measured |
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

- **`speed` itself has never been tried,** because it needs the last launches.
- **The likely outcome** is a clear gain for `matmul` and not enough for `add`.
- **The speed is not simply fast or slow.** `matmul` launches sat at about 0.115, 0.16, 0.25 and 0.48 ms.
  Two classes are a simplification, kept because the tracker has classes too.
- Of the `matmul` launches after 800 ms of idling, 15 of 116 were fast. No rule here can see that, so
  `idle` is not scored.

## Limits
- One GPU, two target ops, two load ops, one session.
- A `speed` label needs the warm time of every op and size it sees. The size tables may not have it.
- It says nothing about the CPU, which `clock_coupling_m4` found to depend on the GPU.
- No clock is read. Nothing carries over to a discrete GPU.

## To settle before registering
1. ~~Limits~~: the owner approved 5 points of gain and a 10% error rate on 2026-12-29.
2. **Simulation** of the interval widths with trials that are alike within a block.
3. **A short trial** that launches no target: does `short` give a mix, and does `both` still give slow and
   fast loads?
