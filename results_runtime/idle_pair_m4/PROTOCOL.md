# Idle export pair (M4): protocol

Status: **registered before any data exists.** One pair, no retries. Whatever it gives is reported.

It applies `docs/vector/VECTOR_COMPUTE_PROTOCOL.md` as written. No threshold is new or changed.
Where that document leaves a choice open, the choice is marked **[choice]**.

## Question
Does the M4 meet conditions 1 to 3 of VC0 (§5) on two exports taken in different sessions, under the
idle rule (§3.3)?

The answer is a measurement. Whether VC0 is passed is for the independent reviewer to decide. The
99% and idle limits are themselves only proposed.

## Why the existing exports are not enough
See `docs/vector/V0_RECONCILIATION.md`, part 3. In short: no existing export met the idle rule, and
none kept raw samples, so condition 2 cannot be computed from them.

## Method
- **Instrument:** `constellation mesh-capabilities --cold-repeats 10 --warm-repeats 10 --raw-out`,
  release build of a clean commit, all other settings at their defaults. The defaults are 9 and 5
  repeats, but §4 asks for at least 10. `--raw-out` writes every sample, as §2 asks.
- **Two exports, at least 4 hours apart [choice],** the gap of the earlier cross-session export.
- **Start gate:** 10 minutes in a row within the idle rule. The gate looks at load and processes
  only. If no such window comes in 4 days, the result is "not measured".
- **The tracker-variants rerun goes first.** This run starts only after it has ended.

## Idle rule (§3.3)
- 1-minute load average ≤ 2.5 (0.25 × 10 cores), at the start and at the end.
- No process above 20% CPU except the experiment, in any reading from start to end, one every 15 s
  **[choice: the strict reading; earlier records looked only at the start and end]**.
- An export that breaks the rule is kept, flagged and not used as gate evidence.

**Expected problem, stated in advance.** All 13 earlier exports ended above 2.5, the lowest at 3.52
with no other process above 4% CPU at that moment. The export uses every core, so its own work may break the end-load
limit. The limit is applied as written anyway. Load is also recorded for 5 minutes after each
export. Those readings decide nothing here; they are for the reviewer.

## What is computed
1. **Condition 1, run record:** which §2 fields exist.
2. **Condition 2, agreement:** four headline statistics **[choice]**, one per device and pass: the
   geometric mean, over the 40 (op, size) groups, of each group's median time.
   - Interval: 95% percentile bootstrap over the 10 repetitions of export 1, 10 000 resamples, one
     shared draw for all groups.
   - Met when all four values of export 2 lie inside export 1's intervals.
3. **Condition 3, labels:** the share of samples whose label equals their pass. Met when it is
   ≥ 99% in both exports.

Reported, but not decisive: labels per device, and every group whose median moved by more than 25%.

## Limits known in advance
- **Condition 2 is hard to meet even if nothing changes.** For one normally distributed statistic, a
  second equal run lands inside the first run's 95% interval about 83% of the time, so for four
  independent ones about 48%. Failing it therefore does not prove that the machine changed.
- The 10 repetitions of a group run back to back, not interleaved, so the intervals may be too narrow.
- One machine, one pair. Constellation's own kernels only.

## Commands
```bash
bash scripts/vector/idle_pair_run.sh
```
```bash
python3 python/experiments/idle_pair_eval.py results_runtime/idle_pair_m4/run_1
```
