# Constellation research tracks: Graphics and Compute (draft v0)

Status: **tracks and scope decided by the owner (section 6); compute gates VC0–VC3 are
proposals awaiting independent review**. Written 2026-12-20, prompted by an external strategy review
("Constellation — The future of Noetform Vector") that inspected `main` at `e17169a`. The review's
names (Vector, Fabric, Forma, …) are its proposals; this document uses them only as labels. Nothing
here changes, re-rules or reinterprets any frozen Phase 0 file, gate or authorization.

## 1. What the review saw vs what exists

The review inspected the public `main` (`e17169a`, 2026-12-14 snapshot). It could not see the local
branch `runtime-rust`, which has 9 commits on top of `e17169a` and **has never been pushed**:

| Commit | Content |
|---|---|
| `63b902c`, `b621e10` | Rust runtime v0.1: graph IR, cost model, HEFT scheduler, net-margin admission, memory planner, generation-safe executor, C ABI, Python bindings, ComputeMesh adapter; backends CPU and Metal hardware-validated on the M4, CUDA/HIP/Level Zero/Vulkan/D3D12 compile-only |
| `420cba3` | Phase C: single-device LLM baseline on M4 (llama.cpp, Metal vs CPU, 0.5B and 3B) |
| `76ee074` … `46c73cc` | Cost-model calibration passes 1–6 on M4, ending with a multi-op admission probe |

Two of the review's statements therefore describe `main` only:

- "Constellation has not advanced beyond its December 14 snapshot." On `main`, true; on the
  local branch, it has.
- "Do not turn Constellation into a large Rust/CUDA runtime before measuring the hardware
  substrate." A Rust runtime v0.1 **already exists** on the local branch. Its evidence is
  single-machine (Apple M4: CPU + Metal). Its CUDA, HIP, Level Zero, Vulkan and D3D12 backends
  compile but have **never run on their hardware**. This is recorded as a tension, not resolved
  here. See section 6, decision 1.

The review's G1/G2 statements stand. G1 is not passed, G2 is not passed, the Round-8 v3 bench
protocol awaits an independent ruling, and no topology is accepted. Nothing on `runtime-rust`
changes that.

## 2. The two tracks

| | Graphics track | Compute track |
|---|---|---|
| Scope | Original Phase 0: dissimilar-GPU rendering, split-frame, sample-parallel RT, D3D12 cross-adapter, frame time | Hardware-aware heterogeneous compute: device placement for AI and general compute within one machine, measured transfer costs, decline decisions |
| Governing record | `docs/phase0/*` (frozen), source-freeze Round-8 v1–v3, `phase0-execution-authorization-v1.yaml` | This document (draft) and a future `VECTOR_COMPUTE_PROTOCOL.md` |
| Gates | G1/G2 exactly as frozen | Separate VC gates (section 4, draft) |
| Code | Frozen Phase 0 simulators, probe, validator on `main` | `crates/*` runtime on `runtime-rust` |
| Hardware needed for its gates | ≥2 dissimilar discrete GPUs per Lab A/B/C manifests | Starts on one machine; any device pair |

Separation rules, binding on both tracks:

1. **No cross-crediting.** No compute-track result counts as evidence for any G1/G2 criterion,
   topology acceptance or bench ruling, and the reverse also holds. A shared measurement (for
   example a PCIe bandwidth curve) can be cited by both tracks only if its own run record
   satisfies each track's protocol separately.
2. **Frozen stays frozen.** Compute-track work never edits pinned Phase 0 files. Shared needs
   go into new files.
3. **Outreach, procurement and review authority are unchanged.** M2/M5 outreach stays
   SEND_LOCKED. Purchases need the owner's approval. Rulings belong to the independent
   reviewer, never to an agent.
4. **One scheduler per level.** ComputeMesh schedules across machines; Constellation places work
   across devices *within* one machine and publishes measured device information. The existing
   adapter (`constellation-computemesh`, ARCHITECTURE §12) only advertises capability and runs
   a task; it holds no leases and picks no machines. Keep it that way.

## 3. Compute-track evidence that already exists (Apple M4, one machine)

All measured on one Apple M4 (4P + 6E cores, 10-core GPU, 16 GB unified memory), usually with
host load average 2–5. **None of it is a multi-GPU result.**

| Evidence | Where | What it shows | What it does not show |
|---|---|---|---|
| CPU and Metal backends match the reference for all 10 portable ops | `docs/runtime/STATUS.md` §1–2 | Correctness on two devices of one SoC | Anything about discrete GPUs or PCIe |
| Single-device LLM baseline (llama.cpp, 0.5B/3B) | `results_runtime/LLM_BASELINE_M4.md` | The bar any placement must beat. 3B: Metal ~41–45 tok/s decode | No Constellation placement in the loop |
| Calibrated cost model, clock-state input | `results_runtime/COST_MODEL_CALIBRATION_M4.md` passes 1–5 | Per-op prediction error; idle vs sustained clocks matter (GPU ~4×, CPU ~5×) | Generalisation beyond M4 |
| Multi-op admission probe | same file, pass 6; `results_runtime/admission_m4/` | With device state in the model, choices beat state-blind (7/7 differing decisions; mean regret ~2% vs ~14.5%) | A split was admitted 2 of 280 times. **Gains came from choosing the right single device, not from splitting work.** |
| Every-placement test | `results_runtime/placement_oracle_m4/` | Whether pass 6 compared enough placements: **inconclusive** (gap 3.8%, 95% interval 0.9–9.1%). No control graph was split | The planner's regret: too many labels failed for that part to count |
| Clock-coupling test | `results_runtime/clock_coupling_m4/` | A CPU labelled `cold` takes 0.17 of its cold time after GPU activity: one state per device is **not enough** for the CPU | The same question for the GPU (not measured: labels failed); the mechanism; any other chip |
| A4 negative control | `crates/constellation-integration/tests/a4_admission.rs` | The net-margin rule declines a transfer-dominated graph on real hardware | Adverse PCIe topologies (none available) |

The pass-6 finding is the most important for the review's thesis. In its five graphs,
heterogeneous *splits* almost never beat the best single device. The conservative rule cost
one missed 17% gain in 280 plans. That is the "know when not to distribute" behaviour the
review asks for, measured on one machine.

**The every-placement test of 2026-12-29 narrows this** (descriptive, not registered). In 5 of its 48
cases a split was clearly faster than the best single device, by 11–57%, and the planner chose none
of them. It also admitted one split that was 27–63% slower. Knowing when *not* to distribute is
therefore not yet shown in general, even on this machine.

## 4. Compute-track gates (submitted for independent review; not yet acceptance requirements)

These gates are proposed, unapproved and unmeasured. They follow the review's shape: start
with independent workloads and explicit placement.

| Gate | Passes when | Negative control |
|---|---|---|
| **VC0: reproducible measurement** | Every result binds hardware identity, OS/driver/runtime versions, source digest and configuration. A second run of the same configuration reproduces the headline within its own reported interval | A deliberately perturbed run (background load) is detected and either flagged or discarded |
| **VC1: placement decisions** | On ≥1 machine, the planner's choice vs an oracle-measured best placement: mean regret ≤5% and LCB95(regret reduction vs state-blind or naive) > 0 over a pre-registered graph set | A transfer-dominated graph set where the correct answer is "do not split": zero false admits |
| **VC2: independent-workload throughput** | Running independent requests across ≥2 devices of one machine beats the best single device: LCB95(throughput gain) ≥ δ (δ fixed before the run), p95 latency regression bounded, outputs equal to reference | Same workload when one device is saturated by other load: the planner reverts to one device |
| **VC3: partitioned model execution** | Layer placement across devices beats the best single-device runtime (llama.cpp/MLX) under the same LCB rule | Placement that forces a cross-device hop per layer is declined |

VC2 and VC3 compare against established runtimes, never against Constellation's own
single-device path alone.

## 5. Smallest physical experiments on hardware that exists now

**Inventory.**
- The Apple M4 is confirmed: it is this development machine.
- A Windows PC with a GTX 1080. The owner's last-known configuration is in
  `X3_X5_WINDOWS_RUNBOOK.md`. Earlier this was mentioned only by the review and **not recorded in this repo**,
  and nothing here has run on it. Its configuration needs confirming (CPU, PCIe slot and
  negotiated link, driver, CUDA version) before experiments are chosen for it.
- No dual-discrete-GPU machine exists. G1/G2 and device-to-device PCIe experiments are
  therefore **not runnable** on current hardware.

Ranked by information per effort.

| # | Machine | Experiment | Establishes | Cannot establish | Effort |
|---|---|---|---|---|---|
| X1 | M4 | **Independent requests, Metal + CPU.** Two llama.cpp request streams concurrently (one on Metal, one on CPU) vs both on Metal, using the existing `python/experiments/llm_baseline.py` setup | First VC2-shaped result: whether a second device adds throughput when the devices share one memory and power budget | Discrete-GPU behaviour; PCIe | Small: script exists |
| X2 | M4 | **CPU kernel work split** (in progress). Static vs dynamic chunking on 4P + 6E cores | Whether the 4× cold-CPU bimodality (2 vs 8 ms for a 512 matmul) comes from static chunking | Anything off Apple Silicon | In progress |
| X3 | GTX 1080 PC | **CUDA backend first light.** `cargo test -p constellation-cuda --test hardware -- --ignored --nocapture`, then the op suite vs reference | First non-Apple hardware validation; NVRTC compile on a real driver (Pascal, sm_61) | Multi-GPU anything | Small, needs the owner at the PC |
| X4 | GTX 1080 PC | **Host↔device transfer curve** (review V01), both directions, pinned and pageable, 4 KB–1 GB, with the negotiated PCIe link read from the driver | Replaces the review's *assumed* bandwidth table with one measured route; checks advertised vs negotiated link | Device↔device peer bandwidth (needs two GPUs) | Small after X3 |
| X5 | GTX 1080 PC | **CPU vs CUDA placement on one PC.** Rerun the pass-6 admission probe with the PC's CPU and the 1080 | VC1 on a second, very different machine: discrete memory, PCIe transfers are real, so splits may behave differently than on unified memory | Dissimilar-GPU pairs | Medium |
| X6 | M4 + PC | **Two independent jobs via ComputeMesh**, one per machine, using the existing adapter | That the adapter's capability report round-trips through ComputeMesh | Any local-placement claim (that is ComputeMesh's job, not Constellation's) | Medium; ComputeMesh repo is read-only to this project |

**Not possible without new hardware:** G1/G2; any peer PCIe or cross-adapter measurement; VC3
on discrete GPUs; dissimilar-GPU tensor parallelism. A purchase decision should wait until X1–X5
show which question actually needs it.

## 6. Owner decisions (2026-12-20)

The questions this section originally raised were answered by the owner on 2026-12-20:

1. **Runtime scope.** The existing runtime is frozen at **v0.1** as the compute-track research
   harness. It gets no new runtime features until the current evidence has been independently
   reviewed. Measurement tools, diagnostics and fixes found by measurement remain in scope.
2. **Publishing.** Push `runtime-rust` as a separate development branch so the independent
   reviewer can inspect it. No merge into `main`, no force-push, no release tag. History and the
   frozen Phase 0 files are preserved.
3. **Experiments.** Proceed with X1–X5 in the order of section 5. The PC's last known
   configuration is recorded in `X3_X5_WINDOWS_RUNBOOK.md`. Before any benchmark there, its
   hardware fingerprint and clock configuration are established, and drivers, firmware and
   overclock settings are not changed.
4. **Names.** *Constellation* stays the engineering project name. *Vector* is the Noetform
   commercial capability name.
5. **Gates.** VC0–VC3 stay separate from G1/G2. They are **submitted for independent review**
   and are not acceptance requirements until that review rules on them.
6. **Estimators.** Subsequent controlled experiments compare the median, arithmetic mean,
   trimmed mean and, where the observations support it, a conditional cold/warm estimator. They
   evaluate prediction error on held-out workloads and report:
   - median error;
   - one-sided cost underprediction;
   - tail latency;
   - false admissions and false rejections;
   - total calibration cost.

   No estimator is assumed better because the timing distribution is bimodal.
7. **After X1–X5**, the priority is a measured hardware capability and calibration export for
   ComputeMesh. Integration interfaces for NeuralSurgeon (workload profiling), deterministic
   simulation engines (calibrated simulation) and CodeProof (performance evaluation) are prepared as interfaces
   only.

The owner granted no graphics gate credit, no release authorization and no change to the frozen
Phase 0 program.

## 7. Not done here

> **Update (2026-12-20, later):** in response to a supervisory roadmap recommendation, the
> following drafts now exist. They are all proposals for independent review:
> - `CONSTELLATION_ENGINEERING_ROADMAP.md`
> - `VECTOR_COMPUTE_PROTOCOL.md`
> - `HARDWARE_VALIDATION_MATRIX.md`
> - `SCALING_RESEARCH_PLAN.md`
> - `REVIEWER_PACKAGE_V0_1.md`
>
> The export proposal is `COMPUTEMESH_EXPORT.md`. The paragraph below describes the state when
> this document was first written.

The review lists 14 deliverables and an 11-phase plan. This document covers only its stated
first step: the two tracks and the smallest available experiments. No roadmap, architecture,
protocol, ComputeMesh contract or reviewer package has been written. No Round-8 ruling is
offered.
