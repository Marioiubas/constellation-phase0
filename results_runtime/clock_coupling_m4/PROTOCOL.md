# Clock coupling (M4): is one clock state per device enough?

Status: **registered on 2026-12-29, by the commit that adds the probe, runner and evaluator. No data
exists yet.** The owner approved it, including the 1.25 limit and the two target ops. Nothing here may
change from now on.
- Probe: `crates/constellation-cli/examples/clock_coupling.rs`
- Runner: `scripts/vector/clock_coupling_run.sh`
- Evaluator: `python/experiments/clock_coupling_eval.py`

This is a measurement. It changes no runtime behaviour and is not a VC0 or VC1 gate run.

## Why
The tracker gives each device a label (`cold`, `cooling`, `warm`) from that device's own busy time. The
cost model and ADR-03 assume the label is enough to know the speed. `placement_oracle_m4` suggests
that it is not:
- **CPU:** after GPU-only heating it was still labelled `cold`, but took about a quarter of its cold time.
- **GPU:** labelled `warm` in both cases, whole all-GPU runs took 1.3 to 3.5 times longer when the CPU had
  been heated too.

Those were found by looking, not by a registered test, and the design could not separate the causes:
- **Heating the GPU also wakes the CPU.** Each 512³ product is one submission and one host wake-up,
  hundreds in 500 ms. That host work alone might speed up the CPU, with no part played by the GPU.
- **Heating both at once may heat the GPU less.** The CPU load can delay the thread that feeds the GPU,
  and an interrupted load does not warm it (`../duty_probe_m4.jsonl`).
- **Whole runs were timed.** All-GPU runs include copying by the CPU.

## Questions
- **Q1 (CPU) and Q2 (GPU).** With the device's own label unchanged, does its speed change when the
  *other* device was heated?
- **Q3.** If the CPU changes under `cold`: is host activity enough to cause it, or GPU activity?
- **Q4.** If the GPU changes under `warm`: does that remain when the GPU is kept fully busy?

## One trial
1. Everything idles for 300 ms.
2. 500 ms of one preparation from the table.
3. The tracker's label is read. It uses the runtime's own `Heat` code and parameters.
4. **One** launch is timed on the target device, with nothing else running. Its output is checked.

- **Time used:** the device's own (GPU timestamps, or execution time on the CPU queue). The host round
  trip is recorded and reported only.
- **Launches go straight to the device.** No planner, no transfers.
- **Targets:** `add` on 2²⁰ elements (limited by memory) and `matmul` 256³ (limited by compute).
- **Load:** back-to-back `matmul` 512³, as in `heat_devices`. Its buffers are made once, not before each
  load as there.
- **With two loads, the target's load ends last.** It then never idles before the timed launch.
  `heat_devices` does not do this, which is how the oracle got its `cooling` labels.

| Preparation | CPU target | GPU target | What runs for 500 ms |
|---|---|---|---|
| `idle`, `idle2` | ✓ | ✓ | Nothing. Two separate trials, for same against same |
| `own` | ✓ | ✓ | Load on the target only |
| `other` | ✓ | ✓ | Load on the other device only |
| `both` | ✓ | ✓ | Load on both |
| `gpu_few` | ✓ | | GPU load with 50 products per submission: about 12 wake-ups instead of about 300 |
| `host_wake` | ✓ | | No GPU work. A thread wakes as often as in `other` and spins for as long as the process used the CPU per wake-up there |
| `one_core` | ✓ | | One thread computes without a break. Reported only |
| `both_full` | | ✓ | As `both`, with 5 products per submission and two submissions in flight, so that the GPU never waits for the host |

`host_wake` copies the median wake-up rate and CPU time per wake-up of the last five GPU-only loads
(`other` on the CPU, `own` on the GPU). Each process starts with five such loads, so that there is
something to copy. No time of a target is used.

## Size
- **A block** is all 14 preparations × 2 targets, 28 trials in shuffled order, about 23 s.
- **60 blocks,** in two processes of 30, with seeds 1 and 2. About 25 minutes.
- **Why 60:** with noise resampled from the oracle data, a single comparison with a true ratio of 1.0 is
  recognized as "no change" in over 99% of simulated runs, and one of 1.5 as a change in about 99%. With
  twice that noise the figures fall to 75–90% and 74–85%, but a ratio of 0.4 is still always found.
  "Enough" needs all four comparisons inside, so it is less likely than one of them: about a third in the
  worst of these cases.

## Statistics
- **Ratio** = median time after one preparation / median time after another, over the clean blocks.
- **Intervals are 99%:** percentile bootstrap, 10 000 draws, whole blocks resampled within each process.
  99% rather than 95% because each device has four comparisons.
- **Share of the effect** that a preparation X reproduces: ln(X / reference) / ln(effect / reference).
  1 means all of it, 0 none.

## Decision rules
**The limit is a ratio of 1.25 in either direction (0.80 to 1.25).** The same placement timed twice in
the oracle differed by up to 27%, so a smaller effect could not be told from noise in use.

**Q1 and Q2.** Four comparisons per device: {`other` / `idle`, `both` / `own`} × {`add`, `matmul`}.

| Verdict | Condition |
|---|---|
| **Not enough** (one state per device) | At least one interval lies wholly outside 0.80–1.25 |
| **Enough** | All four lie inside |
| **Inconclusive** | Otherwise |

**Q3** is asked for each target op whose `other` / `idle` interval lies wholly outside the limits. The
reference is `idle`, the effect `other`. A preparation is **sufficient** if the interval of its share lies
at or above 0.5, and **not sufficient** if it lies below 0.5.

| `host_wake` | `gpu_few` | Reading |
|---|---|---|
| Sufficient | Not | Host activity explains it. The tracker misses CPU work that it could count |
| Not | Sufficient | GPU activity explains it. The devices are coupled |
| Sufficient | Sufficient | Either is enough |
| Any other combination | | Cause not resolved |

**Q4** is asked for each target op whose `both` / `own` interval on the GPU lies wholly outside. The
reference is `own`, the effect `both`, and the preparation `both_full`:
- **sufficient:** the change remains with a fully busy GPU, so the devices affect each other;
- **not sufficient:** the GPU was underfed. The `warm` label is then wrong, and nothing shows coupling.

If the two target ops give different readings, both are reported and no single cause is named.

## Checks
A failed check makes the questions named "not measured". None is relaxed afterwards.

| Check | If it fails |
|---|---|
| `own` / `idle` lies wholly below 0.80 for both ops: the known warm-up is visible | That device's questions |
| `idle2` / `idle` contains 1 for both ops | That device's questions |
| At least 95% of the labels are as intended in each of `idle`, `own`, `other`, `both`: `cold` without load on the target, `warm` with it | That device's questions |
| `gpu_few`: GPU busy time at least 90% of `other`'s, process CPU time at most 50% | Q3 |
| `host_wake`: process CPU time and number of wake-ups within 25% of `other`'s | Q3 |
| `both_full`: GPU busy for at least 95% of the load time | Q4 |
| Every output is correct | The attempt |

## Conditions
- **Quiet-machine limits:** as in `../tracker_variants_m4/AMENDMENT_1.md`. Before each process: load below
  4, no process above 50% CPU, all others together at most 150%. During it: the two CPU limits, every 5 s.
- **Outside work** drops the block it falls in. A block also owns the 10 s after it, because `ps` lags.
  At most 3 blocks per process may be lost.
- **Outside work before the first block** makes the attempt invalid.
- **Unplugging the power, or the machine going to sleep,** during a process makes the attempt invalid.
- **Attempts:** at most 3. The first complete one is the result. All are kept and reported.
- None of these conditions looks at a measured time of a target.

## Second machine
The result of this protocol is the one from the laptop on which the effect was seen. If a second machine
with the same chip ("Apple M4") becomes available, the same test may be run there too, under the same
rules and with its own three attempts. It goes to `second_machine/`.
- It is a replication, not a retry. **It cannot replace or change the first result,** whatever either says.
- Both are reported, side by side. The data is never pooled.
- It is run whether or not the first result is known. A machine with another chip is outside this protocol.

## What each outcome would mean
| Outcome | Consequence |
|---|---|
| Enough, both devices | ADR-03 can keep one state per device. The oracle observation is reported as not reproduced |
| Not enough, CPU, host activity | Candidate: count host work as CPU busy time. It would need its own test |
| Not enough, coupling | Candidate: condition on the pair of states. That needs up to 9 tables instead of 3 for each device and op, so more calibration |
| GPU underfed | Candidate: judge `warm` by how continuous the load was, not by busy time alone |
| Inconclusive or not measured | The question stays open. ADR-03 keeps saying so |

**No outcome changes the runtime,** which is frozen at v0.1. No outcome changes a level, a gate or the
oracle's verdicts.

## Known before registration
- **The effect has been seen** in the oracle and in pass 6. For Q1 and Q2 this is a confirmation on new
  data. The oracle data is not pooled with it.
- The thresholds were chosen with those numbers known. An effect as large as the one seen (0.26) would
  pass any reasonable limit.
- **Two trials of the preparations** (seven blocks, 2026-12-29) launched no target. They showed:

| Preparation | Seen | Limit |
|---|---|---|
| `gpu_few` | GPU busy 1.2 to 1.3 times `other`'s; 0.11 to 0.12 of its process CPU time | ≥ 0.90; ≤ 0.50 |
| `both_full` | GPU busy 99.5% of the load time | ≥ 95% |
| `host_wake`, rate fixed at the start | 0.68 of the CPU time: **missed** | 0.75 to 1.25 |
| `host_wake`, as now | 1.10 of the CPU time, 0.96 of the wake-ups | 0.75 to 1.25 |

- **The trials hint at Q4.** One product of the *load* took the GPU 1.1 to 1.6 ms in `own`, 1.7 to 3.6 ms in
  `both` and 0.8 to 0.9 ms in `both_full`. That points to an underfed GPU. The rules for Q4 were written
  before this was seen and have not changed.
- A run with 5 ms of idling and 20 ms of load checked that the timing path works. Only the number of rows
  and the correctness of the outputs were looked at. It is not kept.

## Limits
- One machine (two at most), one session each, two ops, one kind of load, one length of load.
- It shows what is sufficient for the change, not the mechanism. No clock or power reading is taken.
- `gpu_few` also gives the GPU more work than `other`, about twice the products. If it is sufficient, that
  shows what GPU activity can do, not that the amount in `other` was enough.
- In `both_full` the CPU load stops up to about 10 products before the timed launch, a little earlier than
  in `both`.
- Work done by the GPU driver outside this process is not counted in the host's CPU time.
- GPU use by other programs is not measured.
- Metal and CPU share memory and power here. Nothing carries over to a discrete GPU.

## Running it
About 30 minutes on AC power with nobody using the Mac, from a clean checkout.

```bash
bash scripts/vector/clock_coupling_run.sh
```

After a complete attempt `<n>`:

```bash
python3 python/experiments/clock_coupling_eval.py --data results_runtime/clock_coupling_m4/attempt_<n> --json results_runtime/clock_coupling_m4/attempt_<n>/report.json
```
