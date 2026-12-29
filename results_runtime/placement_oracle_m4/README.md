# Placement oracle (M4): results

| Question | Verdict |
|---|---|
| **Q1** How much faster is the best of all placements than the best of the pass 6 set? | **Inconclusive.** Mean gap 3.8%, 95% interval 0.9 to 9.1%. The limit was 2 points |
| **Q2** What is the planners' regret against the best placement? | **Not usable.** 95.3% of the planning calls had the intended labels; 99% was required |
| **Q3** Does the state-aware planner split a control graph? | **Pass.** No split in 96 plans |

This is not a VC1 gate run (12 graphs; VC1 asks for 30). The first complete attempt is the result, so
the test is not repeated under this protocol.

`PROTOCOL.md` was registered in `03d233a`, before any data, and ran unchanged.
- **Attempt 1:** 2026-12-29, 01:03–02:16, revision `ff4145b`. Complete; no other attempt was made.
- **Start:** a script waited for a quiet night window. It looked at the clock, load, CPU use and power
  only.
- **Before the attempt:** one more tiny trial (one graph) checked that the program runs. Only its exit
  code was looked at.
- **Correctness:** all 5,078 runs gave the right output on the intended devices.
- **Outside work:** two readings, one process at 79.8% and one at 96.9% CPU, during stage-2 reps 7 and 9.
  Both reps are dropped for every case, as registered. That leaves 8 clean reps, **the minimum allowed**.
- **Check:** a second program, written from the protocol without the evaluator's code, gave the same
  means and nearly the same intervals (within 0.7 points).

## Registered numbers
Means over 48 cases, 8 clean reps.

| Statistic | Mean | 95% interval |
|---|---|---|
| Same against same (control; must contain 0) | 0.2% | −3.6 to 7.5% |
| Q1 gap | 3.8% | 0.9 to 9.1% |
| State-aware regret, low / high estimate | 13.8% / 16.7% | 7.4 to 21.1% / 9.5 to 25.3% |
| State-blind regret, low / high estimate | 41.3% / 45.1% | 25.5 to 61.3% / 28.2 to 65.1% |
| Blind − aware | 27.5 points | 13.8 to 44.0 |

**The regret rows are printed because the protocol asks for them. They are not a result:** Q2 failed its
own condition. No comparison with VC1's 5% is made.

Reported, not decided on:
- **Missed placements:** in 5 of 48 cases the gap's lower bound is above 5% (about 1 would be expected by
  chance).
- **Best placement in stage 1:** a split in 17 of 48 cases.
- **Predicted against measured order of placements:** median rank correlation 0.55.

## Descriptive observations
These were found by looking at the data. None was registered, so each needs its own test. The tables
follow from `per_case` in `report.json`; the plan and label counts come from `raw.jsonl`.

### 1. Heating only the GPU also made the CPU fast
All-CPU time relative to both devices cold, over the 12 graphs:

| Prepared state | CPU label | Median | Range |
|---|---|---|---|
| GPU warm, CPU cold | `cold` in all 216 runs | **0.26** | 0.20–0.43 |
| GPU cold, CPU warm | `warm` | 0.32 | 0.23–0.45 |
| Both warm | `warm` or `cooling` | 0.34 | 0.22–0.42 |

- **A CPU labelled `cold` ran at warm speed** whenever the GPU had just been busy.
- **Pass 6 shows it too:** 0.24 to 0.60 in all five graphs, in both runs (`../admission_m4/`).
- **The GPU depends on the CPU as well.** All-GPU runs took 1.3 to 3.5 times longer with both devices warm
  than with only the GPU warm. The GPU was labelled `warm` in both.
- So on this chip, one clock state per device does not describe the speed. The cause is unknown
  *(hypothesis: shared clock and power management)*; clocks were not read.
- The label check compares the label with the preparation, not with the speed. It cannot see this.
- **Later test (2026-12-29, `../clock_coupling_m4/`):** the CPU part is confirmed by a registered test. The
  GPU part was not measured there.

### 2. Some splits were clearly faster, and the planner chose none of them
The five missed placements, against the best of the pass 6 set, which was a single device each time:

| Graph | State (GPU / CPU) | Single device takes longer by | 95% interval |
|---|---|---|---|
| `mmsoft_256` | warm / cold | 57% | 40 to 60% |
| `mmsoft_256` | cold / cold | 38% | 26 to 54% |
| `mm3_512` | warm / cold | 31% | 30 to 32% |
| `mmsoft_512` | warm / cold | 19% | 15 to 25% |
| `mm2_512` | warm / warm | 11% | 6 to 51% |

Pass 6 concluded that splits rarely beat the best single device here. That does not hold for graphs with
two or three independent matrix products.

### 3. The planner chose one harmful split, every time
For `mm2_128` with the CPU labelled `cold`, the state-aware planner admitted a split in all 26 plans.
- With both devices cold it took 63% longer than all-CPU, and with the GPU warm 27% longer.
- It predicted 0.54 ms and took 1.69 ms (both cold).
- `mm2_128` is not a control graph, so Q3 still passes. But the net-margin rule did admit a losing split.

### 4. All failed labels are of one kind
- In all 18, both devices were heated and the CPU was labelled `cooling`. Every other state had 100%.
- **They changed no choice:** the state-aware planner chose the same placement in all 8 clean reps of
  every case. The rule for Q2 was fixed in advance and stands anyway.

## What this means for pass 6
- Its roughly 2% regret is neither confirmed nor refuted. Keep citing it as "against at most four
  placements", on five other graphs, with a model that was still learning.
- Its direction (state-aware beats state-blind) is the same here, but not as a registered result.

## Limits
- One machine, one night, one process, graphs of at most 5 nodes, Constellation's own kernels.
- **The run was noisy.** The same placement timed twice differed by more than 10% in 7 of 48 cases, and by
  27% at most. Differences of a few points cannot be seen.
- GPU use by other programs was not measured. The process behind the two dropped reps is not identified.
- Metal and CPU share memory and power. Nothing carries over to a discrete GPU.
