# Vector compute measurement protocol and VC0–VC3 definitions (draft v1)

Status: **proposal for independent review.** No threshold here is an acceptance requirement until
the reviewer rules on it. The thresholds marked *(proposed)* are starting points chosen from the
existing M4 pilots. They are not derived from a requirement.

This protocol governs the compute track only. It does not apply to, and gives no credit toward,
graphics gates G1/G2 or any frozen Phase 0 file (`RESEARCH_TRACKS.md` §2, separation rules).

## 1. Why this protocol exists
The M4 pilots show three ways a compute measurement can mislead:
- **Clock state:** cold and warm timings of the same op differ 1.1–6.4×
  (`results_runtime/computemesh_export_m4/`).
- **Outside load:** the second export (load average 1.9 → 12.9) disagreed with the first by a
  median 1.6× on CPU groups. One group labelled warm ran at the cold time.
- **Small samples:** X1 used n = 3 with no interval, and pass 6 is one run pair.

Every rule below answers one of these.

## 2. Run record (required for every result)
A result without a complete run record is reported as a pilot. It is never cited as gate
evidence.

| Field | Content | Existing source |
|---|---|---|
| Source revision | Full commit SHA; `dirty: false` required for gate evidence | `--source-commit`, `source_commit.txt` |
| Binary | sha256 of every executable used | `binary.sha256` |
| Hardware identity | CPU model and core layout, GPU model, memory size, PCI ids where available | `constellation devices`, topology |
| Software | OS version and build, driver versions, runtime (CUDA/Metal/…) versions, Rust and Python versions | to be added per experiment |
| Clock configuration | Power mode, whether any overclock/undervolt is active. Recorded, never changed | X3–X5 runbook step 0 |
| Conditions | Load average at start and end; thermal state where readable; memory pressure; list of top CPU processes at start and end | partial: `run.log` |
| Configuration | Every parameter, environment variable and its value | experiment JSON `protocol` blocks |
| Order | The execution order of configurations and repetitions | raw JSONL order |
| Raw observations | Every sample, in order, with its timestamp and clock-state label | `*.jsonl`, export `samples` |
| Negative results | Failed runs, aborted runs, discarded runs and the reason | results READMEs |

Personal paths and host names are never written to the public repository. The hardware
identity is recorded through device model and core layout, not the host name.

## 3. Measurement rules
1. **Pre-registration.** Before a gate run, commit the following, at least one commit before
   the data:
   - the workload set;
   - the held-out split;
   - the statistic;
   - the threshold δ;
   - the sample size;
   - the exclusion rules.

   Criteria never change mid-experiment. A change starts a new experiment, and the old data is
   kept.
2. **Cold and warm reported separately.** No pooled timing is reported as a single number
   unless the pooling itself is the object of study.
3. **Idle conditions** *(proposed)*:
   - 1-minute load average ≤ 0.25 × logical cores at start and end;
   - no process above 20% CPU other than the experiment.
   - A run that violates this is kept and flagged. It is excluded from gate statistics, never
     deleted.
4. **Interleaving.** Configurations are interleaved within repetitions and rotated across
   them (as in X1 and X2 attempt 2). They are never run in blocks.
5. **End-to-end timing.** Every comparison of placements includes:
   - host↔device transfers;
   - first-use initialization (reported separately as cold start);
   - synchronization;
   - scheduling overhead.
6. **Strongest baseline.** Compare against the best single device running the strongest
   available implementation: a vendor library, llama.cpp or MLX. Constellation's own
   single-device path is not enough on its own.
7. **Correctness oracle.** Every output is checked against an independent oracle before its
   timing counts. For portable ops, this is `core::reference` within `reference::tolerance`.
   For LLM workloads, it is the same backend's single-worker output (greedy) or a logit
   comparison.
8. **Label check.** Before state-conditional results are used, the run must show that its
   clock-state labels agree with the protocol state. This is open problem C1-R1 (roadmap §4).

## 4. Statistics
- **Point estimates:**
  - the median and mean of per-sample times;
  - for throughput, total work divided by makespan.
- **Intervals:**
  - Use a percentile bootstrap (10 000 resamples) over repetitions, not over samples within a
    repetition.
  - Resampling is paired whenever configurations share a repetition.
  - Report 95% intervals.
- **Gain statistic** (the roadmap's admission rule, applied to experiments):
  - G = T_best_single − T_heterogeneous, measured end to end.
  - The claim "heterogeneous is better" requires LCB95(G) > δ, with δ fixed in
    pre-registration.
- **Sample size:**
  - Choose it from a pilot so that the expected 95% interval half-width is ≤ δ / 2.
  - Repetitions needed ≈ (2 · 1.96 · s / δ)², where s is the pilot standard deviation of G
    across repetitions.
  - Minimum 10 repetitions *(proposed)*.
  - If the pilot variance makes this infeasible, report it as infeasible. Don't lower the bar.
- **Multiple comparisons:** when a gate is evaluated over a workload set, the set-level
  statistic is pre-registered: the mean over the set, with a bootstrap over workloads and
  repetitions. Per-workload results are reported but don't decide the gate.

## 5. Gate definitions (proposed)
These definitions refine `RESEARCH_TRACKS.md` §4. They do not replace it until the reviewer
rules.

### VC0: reproducible measurement
- **Passes when**, on each machine claimed:
  1. every result carries a complete run record (§2);
  2. two independent runs of the same pre-registered configuration agree, meaning each
     headline statistic of run 2 lies within run 1's 95% interval;
  3. clock-state labels agree with the protocol state in ≥ 99% of samples *(proposed)*, under
     the idle conditions of §3.
- **Negative control:**
  - a deliberately loaded run (a fixed synthetic background load, recorded) is flagged by the
    run record's conditions check;
  - or its label disagreement is detected and reported.
  - The negative control passes if the perturbation is detected, not if the numbers happen to
    match.
- **Current state (M4):**
  - Not met.
  - The label rate was 1615/1616 in the estimator study, but under a different protocol.
  - Export pairs (`computemesh_export_m4/`):
    - Under load, the pair failed condition 2.
    - A low-load back-to-back pair passed (spread ≤ 1.23×), and every sample landed in the
      state its pass intended.
    - That run did not meet the §3 idle rule, so it counts as a pilot.
    - Cold CPU timings differ up to 4.6× between sessions. Condition 2 should therefore be
      tested on runs from different sessions.
    - A later-session export (session 3) kept correct labels. Against the low-load pair, cold
      Metal stayed within 0.87–1.16×, but 26 of 40 cold CPU groups moved by more than 25%.
      Across sessions the pair fails condition 2 on CPU 64³ warm (1.46).
  - **Negative control, run** (`results_runtime/label_load_m4/`): synthetic CPU saturation
    was detected as a Metal label shift (M1 0.26–0.50). GPU-only load was not detected,
    because the labels stayed correct. The perturbation detector works for host load only.

### VC1: placement decisions
- **Passes when**, on a pre-registered graph set of ≥ 30 graphs *(proposed)* that includes
  mixed-state cases:
  - mean regret of the planner's choice against the measured best placement is ≤ 5%
    *(proposed)*;
  - LCB95 of (state-blind regret − planner regret) > 0.
- **Negative control:**
  - a pre-registered transfer-dominated set where the correct answer is a single device;
  - pass condition: zero false admits.
- **Current state (M4):**
  - Pilot only. Pass 6: 40 cases, one run pair, mean regret ~2% vs ~14.5%, no interval.
  - Every-placement test (`results_runtime/placement_oracle_m4/`, 48 cases): regret not usable, because
    95.3% of labels were as intended and 99% was required.
  - Estimator study: conditional estimators 0.8–3% regret, under a pre-registered protocol.
  - Its pre-registered interval addendum gives:
    - conditional estimators: 95% intervals for mean regret of [0.0, 6.0]%;
    - LCB95 of the reduction from conditioning: > 0 at every budget.
    - That is on 24 cases from one machine, and it is not yet a VC1 pass: VC1 calls for
      ≥ 30 graphs.

### VC2: independent-workload throughput
- **Passes when**, on one machine with ≥ 2 devices, running independent requests across the
  devices gives LCB95(throughput gain over the best single device) ≥ δ.
  - The comparison is against the best single device running the strongest runtime, at equal
    request count.
  - Two further conditions:
    - p95 request latency regresses by no more than a pre-registered bound;
    - outputs equal the oracle.
- **Required control:** the same-device concurrency control (two workers on the best device,
  as MM in X1). The gain must also be reported against this control.
- **Negative controls:**
  - (a) one device saturated by recorded outside load: the planner must revert to one device;
  - (b) a model where the second device is much slower (X1 3B): the placement must decline the
    slow device or weight the queue by measured speed.
- **Current state (M4):**
  - Pilot only. 0.5B: +39–62% over the best single device, +10–35% over MM, n = 3.
  - 3B: a naive queue loses in all three repetitions, and no rule was in the loop.

### VC3: partitioned model execution
- **Passes when** layer placement across devices beats the best single-device runtime
  (llama.cpp or MLX on the same machine) with LCB95(G) > δ, and outputs match the oracle.
- **Negative control:** a placement forcing a cross-device hop per layer is declined by the
  planner.
- **Current state:** not attempted. It needs v0.3+ residency and a discrete-GPU machine to be
  meaningful.

## 6. Evidence classes
Every result is labelled with exactly one class. Classes are never pooled.

| Class | Meaning | Counts toward VC gates |
|---|---|---|
| `physical` | Real hardware, real driver, this protocol followed | Yes |
| `physical-pilot` | Real hardware, protocol incomplete (no interval, not idle, n too small) | No |
| `compile-only` | Built or type-checked for a target; nothing executed | No |
| `semantic-proxy` | Kernel logic executed on a different API (e.g. WGSL on Metal) | No |
| `injected-fault` | A real device wrapped with `FaultyDevice` | No (resilience evidence only) |
| `virtual` | Throttled virtual CPUs or reference devices | No |
| `simulated` | Output of a deterministic simulation engine | No |

## 7. What this protocol does not do
- It does not authorize runs on any machine. Each experiment still needs the owner's go-ahead,
  and the PC needs the owner present.
- It does not change any driver, firmware, power or clock setting. It records them.
- It does not make any agent a reviewer. Gate rulings belong to the independent reviewer.
