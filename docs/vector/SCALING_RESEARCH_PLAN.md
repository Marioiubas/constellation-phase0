# Scaling research plan (draft v1)

Status: **research plan, not authorization.** Stages after stage 2 need hardware that doesn't
exist here or isn't yet characterized. No stage here changes the v0.1 runtime freeze.

**Governing question at every stage:** does adding a device or machine improve net completion
time or throughput at bounded latency, measured end to end against the strongest single-device
baseline? If not, the correct outcome is to **decline**, and a well-measured decline is a
result.

## 1. Stages
Each stage qualifies one capability. A stage starts only after the previous stage's question
is answered, positively or negatively.

| Stage | Scope | Question | Hardware | Gate (protocol) | State |
|---|---|---|---|---|---|
| 1 | Single device | Is each backend correct, and competitive with the vendor's own path? | M4 (CPU, Metal); PC (CUDA) | L2 then L4 (validation matrix); per-op comparison against vendor libraries | M4: L3. PC: not started |
| 2 | One heterogeneous machine | Does local placement across CPU + GPU beat the best single device, and does the planner decline when it doesn't? | M4 (unified); PC (discrete) | VC0, VC1, VC2 | M4: pilots only. PC: not started |
| 3 | Multiple discrete GPUs | Do independent workloads and peer or host-staged transfers scale across dissimilar GPUs? | **None available** | VC2 on ≥ 2 discrete GPUs; peer-transfer curves | Blocked on hardware |
| 4 | Small ComputeMesh cluster (2–4 machines) | Does job-level parallelism through ComputeMesh, with Constellation's export informing placement, beat running the jobs on the best single machine? | M4 + PC | X6 round trip, then a job-throughput comparison | Not started; ComputeMesh owns this |
| 5 | Heterogeneous fleet | Is resource-aware scheduling across many nodes reliable? | None | Defined only after stage 4 | Research only |

**Boundary:** in stages 4–5, ComputeMesh decides which machine runs which job.
- Constellation's role is the capability export and node-local execution.
- Constellation never splits a single operator across machines.

## 2. Parallelization techniques, in order
A technique is attempted only after the one before it is measured on the target hardware.

| Order | Technique | Why this position | First experiment | Decline condition |
|---|---|---|---|---|
| 1 | Independent workload parallelism | No intra-request communication; the cheapest way to use a second device | X1 (M4, done as a pilot); VC2 on M4 and PC | A device whose throughput is low enough to raise the makespan (X1 3B) is excluded or speed-weighted |
| 2 | Batch / data parallelism | Communication only at batch boundaries | After VC2: split a batch across devices in proportion to calibrated throughput | Predicted gain LCB ≤ δ once a gather and per-device setup are counted |
| 3 | Pipeline / layer parallelism | One activation transfer per stage boundary | After v0.3 residency: two-stage pipeline on the PC (CPU and CUDA) | Per-boundary transfer time × stages ≥ compute saved |
| 4 | Intra-operator partitioning | A transfer and a sync per operator | The existing admission probe (pass 6) is this. 2 of 280 admitted on the M4 | Already the default outcome on the M4, though a later test found faster splits that it did not take (`placement_oracle_m4/`). Needs discrete-GPU data before more work |
| 5 | Tensor parallelism | Collective communication inside every layer | Not planned | Research-gated. Not attempted over PCIe-only consumer hardware without peer data |
| — | Distributed training collectives | Out of scope for Constellation | None | — |

## 3. Scaling metrics
Every scaling result reports:
- **Speedup** S = T_best_single / T_multi, end to end, with the 95% interval (protocol §4).
- **Efficiency against additive capacity.** E_add = measured throughput / Σ single-device
  throughputs (measured, not advertised). For dissimilar devices this replaces "N × one
  device".
- **Same-device control.** Concurrency on the best device alone (e.g. two workers). This
  separates the device gain from the concurrency gain.
- **Latency.** p50/p95/p99 per request. A throughput gain that breaks the latency bound fails.
- **Resources.** Peak memory per device and transfer volume.
- **Decline rate.** How often the planner chose one device, and whether that was correct.

**Worked example from the X1 pilot** (M4, 0.5B; pilot, n = 3, no interval). E_add was 87%, 77%
and 71% in the three repetitions:

| Repetition | Metal + CPU (tok/s) | Metal alone + CPU alone (tok/s) | E_add |
|---|---|---|---|
| 0 | 222.9 | 119.5 + 137.3 = 256.8 | 0.868 |
| 1 | 213.4 | 147.6 + 131.1 = 278.7 | 0.766 |
| 2 | 199.0 | 143.7 + 135.0 = 278.7 | 0.714 |

The missing 13–29% is the cost of sharing one memory system and power budget. That cost is
specific to unified memory and can't be assumed for discrete GPUs.

### Note on the illustrative Amdahl calculator
The supervisory recommendation's calculator uses S = 1 / ((1 − p) + p/N + c).

- **Its numbers check out.** With p = 0.95, N = 4 and c = 0.05: S = 1 / 0.3375 = 2.96 and
  efficiency 74%. These are the calculator's assumptions, not a Constellation measurement.
- **Dissimilar devices.** Replace N with Σ rᵢ, where rᵢ is each device's measured speed relative
  to the fastest. A slow second device adds little: in the X1 3B case the CPU ran at
  0.22–0.73 of Metal (8.7/39.8, 19.1/31.3, 23.1/31.8).
- **Communication.** c is not constant. It grows with the transfer volume per unit of work, and
  that growth is what decides the technique order in §2.

## 4. Hardware decisions
- **Stage 3 needs ≥ 2 discrete GPUs in one machine. None exists.** A purchase decision should
  wait until stage 2 on the PC shows whether discrete placement helps at all.
- If a purchase is considered, the question it answers must be named first. Examples: "Do
  dissimilar consumer GPUs gain from independent-workload parallelism over PCIe 3.0?", or
  "Is peer access available between them?"
- Procurement needs the owner's explicit authorization. This plan doesn't request it.
- The same hardware would also serve G1/G2 under the graphics track's own protocol. Shared
  hardware does not mean shared credit (`RESEARCH_TRACKS.md` §2).

## 5. Claims this plan forbids
- Fleet-scale or multi-GPU claims from single-machine results.
- "Pooled VRAM" or "shared memory across GPUs". Residency (roadmap v0.3) manages separate
  memories with explicit, measured transfers.
- Utilization as a success metric.
- Any speedup without an end-to-end baseline and an interval.
