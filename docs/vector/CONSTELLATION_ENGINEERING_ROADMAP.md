# Constellation engineering roadmap (draft v1)

Status: **proposal for independent review and owner decision.** This roadmap is written in
response to the supervisory recommendation of 2026-12-20. It authorizes nothing by itself.
- The v0.1 runtime scope freeze stands.
- v0.2–v1.0 are held until independent review and owner approval.
- No graphics gate credit, release, hardware procurement or cross-repository change is implied.
- The milestone ids here (C0–C5, v0.2–v1.0) are new proposals. They do not replace Phase 0,
  A1–A14, G1/G2 or VC0–VC3.

**Central principle.** Constellation must know when to distribute computation and when
distributing is the wrong decision. The objective is net workload improvement (completion time,
throughput at bounded latency), never device utilization.

**Companion documents:**
- [VECTOR_COMPUTE_PROTOCOL.md](VECTOR_COMPUTE_PROTOCOL.md): measurement protocol and VC0–VC3
  definitions.
- [HARDWARE_VALIDATION_MATRIX.md](HARDWARE_VALIDATION_MATRIX.md)
- [SCALING_RESEARCH_PLAN.md](SCALING_RESEARCH_PLAN.md)
- [COMPUTEMESH_EXPORT.md](COMPUTEMESH_EXPORT.md): capability export proposal (v1).
- [REVIEWER_PACKAGE_V0_1.md](REVIEWER_PACKAGE_V0_1.md)
- [ADAPTIVE_COMPUTE_PROPOSAL_MAPPING.md](ADAPTIVE_COMPUTE_PROPOSAL_MAPPING.md): how the proposal
  of 2026-12-25 maps to this roadmap.

## 1. Current state, checked against the repository
The supervisory assessment is accurate in outline. The table restates it with the
repository's own evidence and corrects or qualifies three points.

| Component | State | Evidence |
|---|---|---|
| Rust runtime | v0.1, scope frozen | `docs/runtime/STATUS.md` header |
| CPU, Metal | Hardware-validated on one Apple M4 (all 10 ops vs reference, async contract, integration) | STATUS §1, A2, A3 |
| CUDA, HIP | Implemented. Kernel sources pass clang front ends; never compiled by NVRTC/hiprtc, never run | STATUS §1, A10 |
| Level Zero | Implemented. SPIR-V checked structurally only; **no execution-based validation of its kernels at all** | STATUS §1 |
| Vulkan | Implemented. WGSL kernel *semantics* validated by translating them to MSL and running them on the M4; the Vulkan API path ran only on a software driver, in CI, never on a GPU. Known BAR-heap placement issue, not fixed | STATUS §1, §4 |
| D3D12 | Implemented. Compiled and run only on the Windows software renderer, in CI, never on a GPU | STATUS §1 |
| Graph IR, HEFT scheduler, net-margin admission | Implemented. HEFT is non-insertion; links don't contend | ARCHITECTURE §6, §8; STATUS §4 |
| Memory planner | Implemented (24-op chain peaks at 512 KiB vs 6.25 MiB naive) | A6 |
| Fault recovery and quarantine | Implemented; **injected faults only** (a real GPU fault never observed) | A5, STATUS §1 |
| ComputeMesh adapter | Implemented, plus the capability export; never run under a real `cmesh worker` | A11, `COMPUTEMESH_EXPORT.md` |
| NeuralSurgeon integration | Topology events and op offload tested against a real NeuralSurgeon checkout (2 passed, 1 skipped) | A8 |
| Multi-discrete-GPU execution | Unverified. No such machine exists | RESEARCH_TRACKS §5 |
| Graphics G1/G2 | Not passed | RESEARCH_TRACKS §1 |

**Qualifications:**
1. **The "14.5% → 2% regret" finding is narrower than the headline.**
   - Source: `results_runtime/COST_MODEL_CALIBRATION_M4.md`, pass 6. It was measured over 40
     cases on one M4, in one pair of runs, on a busy host.
   - The state-aware and state-blind models chose differently in only **7 of 40** cases.
     State-aware was right in all 7, and every one was a mixed-state case (one device warm, one
     cold).
   - The "~86% relative reduction" is arithmetic on those means, with no confidence interval.
     It is a strong pilot signal, not an established effect size.
   - "Best" meant the fastest of at most four placements (all-GPU, all-CPU and the two planners'
     choices), and the cost model kept learning during the run. True regret could be higher.
   - A test against every placement ran on 2026-12-29 (`results_runtime/placement_oracle_m4/`). Whether
     four candidates were enough is **inconclusive**, and its regret figures are **not usable**: 95.3% of
     labels were as intended, and 99% was required.
2. **The controlled estimator study supports the same direction under a pre-registered protocol.**
   - Source: `results_runtime/estimators_m4/`.
   - Pooled estimators had 22–39% placement regret; clock-state-conditional ones had 0.8–3%.
   - The cold/warm difference was significant in 29 of 32 cells.
   - A pre-registered bootstrap addendum gives 95% intervals. Conditioning reduces regret by
     20–37 points, with every lower bound > 0. No centre is distinguishable.
   - Also on one M4.
3. **Clock-state labels are not yet reliable under load.**
   - Source: `results_runtime/computemesh_export_m4/README.md`, second export.
   - Under desktop load (load average up to 12.9), the tracker labelled warm-pass Metal samples
     `cooling`/`cold`.
   - One group labelled warm ran at the cold time.
   - Any milestone that relies on state-aware placement inherits this open problem (§4, C1-R1).
4. **A correct label may still not give the speed, even on a quiet host.**
   - Source: `results_runtime/placement_oracle_m4/README.md` (descriptive); also visible in pass 6.
   - A CPU labelled `cold` ran about four times faster than cold when only the GPU had been heated.
   - **Confirmed for the CPU by a registered test** (`results_runtime/clock_coupling_m4/`, 2026-12-29): 0.17
     of its cold time, explained by GPU activity. One clock state is not enough for the CPU on this chip.
   - The GPU half of that test was not measured, because too many labels failed.

**Accepted as an engineering principle** (pending review): most of the measured benefit came
from choosing the right single device, not from splitting work. A split was admitted 2 of 280
times. The one split that measured fastest was declined by the conservative rule, a missed 17%
gain rather than a harmful offload.

**This principle is weaker since 2026-12-29** (`results_runtime/placement_oracle_m4/`, descriptive). On
graphs with several matrix products, some splits beat the best single device by 11–57% and were not
chosen, and one admitted split was harmful.

## 2. Target architecture (v1.0) mapped to what exists
The seven layers are labels for responsibilities. Most of them exist as v0.1 modules and should
grow in place, not be rewritten.

| Layer | v0.1 home | What it lacks (from §1 and STATUS §4) |
|---|---|---|
| 01 Workload compiler | `core::graph` (ARCHITECTURE §6), `GRAPH_FORMAT.md` | Fusion, precision variants, partitioning beyond whole ops |
| 02 Hardware intelligence | `core::calibrate`, `core::cost`, clock-state tracker, topology (§7, §12), `constellation-computemesh::capability` | Persisted, versioned calibration registry; reliable state labels under load; memory profiling; peer-link discovery |
| 03 Placement engine | `core::scheduler`, `core::admission` (§8) | Insertion HEFT, link contention, memory-constrained placement, quantile/LCB-aware costs |
| 04 Memory engine | `core::memory` (§9), backend buffers | Tensor residency across devices, pools, staging queues, peer copies, budgets, eviction |
| 05 Execution engine | `core::executor` (§10) | Concurrent runs (runs are serialized today), multiple queues, overlap, backpressure, deadlines |
| 06 Resilience engine | `core::fault`, generation fencing, quarantine (§10) | Real-fault evidence; long-duration stability; resource accounting |
| 07 Backend abstraction | `core::device` contract (§3), 7 backend crates | Hardware validation of 5 of 7 backends; native libraries (BLAS/cuBLAS/MPS) |

**Boundaries (binding, unchanged):**
- ComputeMesh schedules across machines. Constellation places work across devices within one
  machine and publishes measured device information.
- Constellation introduces no cluster scheduler, policy engine, verification engine or
  cryptographic subsystem.
- Cross-repository interfaces are proposals until the owning project accepts them. Their
  canonical home is the owner's IntelligenceOS contracts directory.

## 3. Milestone template
Every milestone below states six things:
- **Dependencies:** what must be true before work starts.
- **Acceptance criteria:** what must be measured, against which baseline, with which
  statistic. Thresholds come from `VECTOR_COMPUTE_PROTOCOL.md` and are fixed before the run.
- **Negative controls:** cases where the correct outcome is "decline", "no effect" or "detect
  the perturbation".
- **Known risks.**
- **Rollback:** how to return to the previous behaviour if the milestone fails or regresses.
- **Required physical evidence:** the hardware runs that must exist. Virtual devices, compile
  checks and injected faults are recorded separately and never count as physical evidence.

**Default rollback for any runtime milestone:**
- New behaviour lands behind an off-by-default switch, and the v0.1 path stays as the baseline.
- Persisted artefacts (calibration files, exports) are versioned, and old versions stay readable.
- If acceptance fails, the switch stays off and the commit range is reverted, not force-pushed.
- The negative result is kept.

## 4. Milestones

### C0: Independent validation and hardware characterization (now, inside the v0.1 freeze)
**Status of the directive's C0 items:**

| # | Item | State |
|---|---|---|
| 1 | Exact revision for independent review | Pinned by full SHA in `REVIEWER_PACKAGE_V0_1.md`. No tag (tags are not authorized) |
| 2 | X1–X5 in order | X1 pilot done (`results_runtime/x1_m4/`); X2 done (`CPU_WORK_SPLIT_M4.md`); X3–X5 need the Windows PC (`X3_X5_WINDOWS_RUNBOOK.md`) |
| 3 | A1–A14 reviewer package | `REVIEWER_PACKAGE_V0_1.md` |
| 4 | Measurement protocol and VC0–VC3 definitions | `VECTOR_COMPUTE_PROTOCOL.md` (thresholds proposed, not ruled) |
| 5 | Windows PC inventory without changing drivers, firmware or clocks | Runbook step 0; needs the owner at the PC |
| 6 | CUDA first light on the GTX 1080 | X3; needs authorized hardware access |
| 7 | Host↔device transfer curves; discrete placement | X4, X5 |
| 8 | Calibration mispredictions and estimator alternatives | Estimator study done (`estimators_m4/`). Interval estimates need a pre-registered addendum. Label reliability under load is open |
| 9 | Preserve raw observations and negative results | Standing practice; see `results_runtime/*/README.md` |
| 10 | ComputeMesh capability export | Done as v1 draft; two M4 exports, CodeProof gate tested at v0.36.0 |

- **Dependencies:** none beyond the owner's presence at the PC for items 5–7.
- **Acceptance:** each X experiment meets its pre-registered protocol. The reviewer package
  reproduces on a clean checkout (`scripts/check_all.sh` exit 0, Phase 0 digests unchanged).
- **Negative controls:**
  - the A4 decline case;
  - X1 3B (a second device makes throughput worse);
  - a perturbed-load run (VC0).
- **Risks:**
  - the PC's configuration differs from the last known one;
  - load contamination (seen in X1 3B and in the second export).
- **Rollback:** not applicable; these are measurements.
- **Physical evidence:** M4 runs (exist); GTX 1080 runs X3–X5 (pending).

### C1: Architecture preparation (design only, inside the freeze)
These ADRs are written as design deliverables only. None is implemented until the freeze is
lifted.

| ADR | Question it must answer | Evidence it must cite |
|---|---|---|
| ADR-01 Hardware capability and calibration registry | How calibrations are persisted, versioned, bound to hardware identity and driver, invalidated and exported | `COMPUTEMESH_EXPORT.md`; the two M4 exports (group sets differ between runs) |
| ADR-02 Topology-aware placement | How link topology (PCIe, NUMA, unified memory, peer access) enters placement | X4 (pending); D3D12 `luid:` fallback problem |
| [ADR-03 Confidence-aware cost prediction](adr/ADR-03-confidence-aware-cost-prediction.md) (draft) | Which estimator, conditional on what, with what uncertainty, and how the LCB is computed | `estimators_m4/` (no centre wins; under-rate >50% for all conditional estimators) |
| [ADR-04 Memory residency and transfers](adr/ADR-04-memory-residency-and-transfers.md) (draft) | Logical tensor identity, valid copies, staging, budgets; how to avoid implying pooled VRAM | A6; the Vulkan BAR finding |
| ADR-05 Concurrent graph execution | Ownership, synchronization and fault isolation when runs are no longer serialized | ARCHITECTURE §10 |
| ADR-06 Workload compiler and graph optimization | Fusion and precision variants within the IR | `GRAPH_FORMAT.md` |
| ADR-07 Native optimized kernels | When to call vendor libraries vs portable kernels; the benchmark gate | LLM baseline (`LLM_BASELINE_M4.md`) |
| ADR-08 Multi-device partitioning | Which partitioning forms, in which order, under which admission rule | `SCALING_RESEARCH_PLAN.md`; pass 6 (2/280) |
| ADR-09 Resource accounting and fault containment | Per-run memory and queue accounting; isolation of a faulting device | A5; STATUS §4 teardown notes |
| ADR-10 Stable external interfaces | C ABI, Python, export and contract versioning | ARCHITECTURE §13–14; `interfaces/` |

**Known open risk C1-R1:** clock-state labels under load.
- **Progress:** a low-load pair of exports had correct labels and agreed within 1.23×
  (`computemesh_export_m4/README.md`). Labels can therefore be correct at low load.
- **Pre-registered load experiment** (`results_runtime/label_load_m4/`):
  - Metal warm labels were reliable under GPU-only load.
  - They were unreliable when the host CPU was saturated: 26–50% of warm-pass samples were
    labelled `cooling` or `cold` (mostly `cold` in three of the four loaded exports).
  - Cold-pass samples kept their label in every condition, but under CPU load `cold` groups
    also contain warm-pass samples.
- **Still needed before ADR-03 is final:**
  - **Gap probe result** (`results_runtime/gap_probe_m4/`; pre-registered verdict "mixed"):
    - `cooling` under host saturation is mostly an artefact. 91–98% of those samples were fast,
      and host delays exceed the 3 ms GPU `settle`.
    - `cold` reflects a heat phase thinned by host delays, so the device really is only partly
      warm.
    - Candidate tracker changes for ADR-03: a longer GPU `settle`, idle measured from device
      timestamps, and heating to a busy-time target. Each needs its own pre-registered test.
    - Test of two of those variants (`results_runtime/tracker_variants_m4/`). The first run was
      contaminated. The rerun of 2026-12-28 is valid:
      - **`settle`:** the candidate is 10 ms. It removes the false `cooling` labels on fast
        samples, but 22–29% of samples keep a `cold` label. Its cost is unmeasured.
      - **Busy-target heating: no effect** on speed. It removes the `cold` labels, but a fifth of
        the samples are then slow and mostly labelled `warm`.
      - Neither makes labels trustworthy on a saturated host. C1-R1 stays open.
  - the CPU-load level at which labels fail.
  - Until then, state-conditional placement should be considered valid only on an unsaturated
    host.
- **Cross-session export comparison, done** (`computemesh_export_m4/`, session 3):
  - Labels held, and cold Metal is stable (0.87–1.16×).
  - Cold CPU is not stable across sessions: 26 of 40 groups moved by more than 25%, and the
    cold 512³ matmul has at least three levels (2.0, 6.0 and 8.0 ms).
  - The CodeProof gate blocks the cross-session pair on CPU 64³ warm (1.46).

- **Dependencies:** C0 items 1, 3, 4.
- **Acceptance:** each ADR is reviewed independently, and every claim in it cites repository
  evidence or is labelled a hypothesis.
- **Negative control:** each ADR records at least one rejected alternative and why.
- **Risks:** designing ahead of evidence (e.g. memory pools before discrete-GPU data).
- **Rollback:** not applicable; these are documents.
- **Physical evidence:** none new.

### v0.2: Hardware intelligence (held)
- **Dependencies:**
  - C1 ADR-01, ADR-03;
  - X3–X5 done;
  - label reliability resolved (C1-R1);
  - freeze lifted by the owner.
- **Scope:**
  - measured topology and capability descriptors;
  - state-aware calibration with a persistence and versioning registry;
  - export v1 → v2 only if a field's meaning changes;
  - reliable placement decisions.
- **Acceptance:**
  - VC0 on ≥2 machines (M4 and the GTX 1080 PC);
  - VC1 on both;
  - persisted calibration reloads and reproduces decisions within the VC0 interval.
- **Negative controls:**
  - a perturbed-load run is flagged;
  - a stale calibration (driver or version change) is refused, not silently used;
  - the transfer-dominated set: zero false admits.
- **Risks:**
  - state estimation stays unreliable under load;
  - calibration cost grows with sizes × states × devices (55–310 s on M4 in the estimator
    study).
- **Rollback:** registry and new estimators off by default; v0.1 in-memory calibration remains.
- **Physical evidence:** M4 and GTX 1080 PC runs; raw samples retained.

### v0.3: Memory and transfers (held)
- **Dependencies:**
  - ADR-04;
  - v0.2;
  - X4 transfer curves;
  - Vulkan BAR issue investigated on a discrete Vulkan GPU before broader memory work.
- **Scope:**
  - explicit tensor residency;
  - device-local pools;
  - transfer queues and staging;
  - memory budgets;
  - peer-copy capability discovery;
  - safe reclamation.
- **Acceptance:**
  - correctness vs reference;
  - measured peak memory ≤ planned budget;
  - transfer cost predictions within protocol error bounds on the PC;
  - no use-after-free under injected faults (existing A5/A6 tests extended).
- **Negative controls:**
  - a graph whose working set exceeds a device budget is placed elsewhere or refused, never
    over-committed;
  - a peer copy is not used where discovery says it's absent.
- **Risks:**
  - discrete-GPU memory behaviour can only be tested on the one PC;
  - allocation-order effects (Vulkan BAR).
- **Rollback:** residency layer off; v0.1 per-run allocation remains.
- **Physical evidence:** GTX 1080 PC; M4 (unified memory) as the contrasting case.

### v0.4: Scheduling and execution (held)
- **Dependencies:** ADR-03, ADR-05; v0.2; v0.3.
- **Scope:**
  - insertion HEFT and critical-path improvements, each adopted only after an experimental
    comparison against the v0.1 scheduler on pre-registered graphs;
  - link-contention modelling;
  - concurrent runs, asynchronous queues, backpressure;
  - bounded resources.
- **Acceptance:**
  - VC1 regret no worse than v0.1, with an LCB95 improvement on the pre-registered set;
  - under concurrency, p95 latency bounded as fixed in the protocol;
  - no starvation in a fairness test.
- **Negative controls:**
  - a saturated device triggers reverting to one device (VC2 control);
  - concurrent runs with conflicting memory are serialized, not corrupted.
- **Risks:** the change of ownership model (ARCHITECTURE §10) is the largest correctness risk
  in the plan.
- **Rollback:** the scheduler is selectable; serialized runs remain the default until
  acceptance.
- **Physical evidence:** M4 and PC; concurrency tests on real devices, not only reference
  devices.

### v0.5: AI workload optimization (held)
- **Dependencies:** ADR-06, ADR-07; v0.2; a benchmark of established libraries first.
- **Scope:**
  - FP16/BF16, capability-aware;
  - native matmul (Accelerate/MPS, cuBLAS);
  - RMSNorm/LayerNorm, GELU/SiLU, batched matmul, attention, RoPE;
  - INT8/INT4 later.
- **Acceptance:**
  - each operator matches an independent numerical oracle within documented tolerances;
  - performance is reported against the strongest available baseline (vendor library,
    llama.cpp, MLX), never against Constellation's own portable kernel alone.
- **Negative control:** a custom kernel that doesn't beat the vendor library is not adopted.
- **Risks:** scope growth into a general inference runtime. NeuralSurgeon op coverage is
  unmeasured: the coverage example in `interfaces/` is synthetic.
- **Rollback:** new ops are additive; the portable set is unchanged.
- **Physical evidence:** M4 and PC per backend that claims an op.

### v0.6: Multi-device scaling (held)
- **Dependencies:** v0.2–v0.4; `SCALING_RESEARCH_PLAN.md` stages 2–3 qualified.
- **Scope:**
  - independent workloads, then batch parallelism;
  - pipeline and intra-operator partitioning only after physical measurements show feasibility;
  - tensor parallelism stays research-gated.
- **Acceptance:** VC2, then VC3, as defined in the protocol.
- **Negative controls:**
  - X1-3B-type cases (slow second device) are declined or speed-weighted;
  - a forced per-layer cross-device hop is declined.
- **Risks:** no dual-discrete-GPU machine exists; stage 3 can't be qualified without one
  (procurement needs authorization).
- **Rollback:** multi-device admission off; single best device.
- **Physical evidence:** stage-specific (see the scaling plan).

### v0.7: Production resilience (held)
- **Dependencies:** v0.4.
- **Scope:**
  - isolation, generation fencing, cancellation, timeouts, resource accounting;
  - long-duration stability;
  - deterministic fault campaigns run with a deterministic simulation engine, using the
    calibration table interface.
- **Acceptance:**
  - a soak test of fixed duration on real devices with zero leaks or hangs;
  - every injected fault class recovered or reported as specified.
- **Negative control:** a hung device is quarantined and its buffers are never freed under
  in-flight work (existing rule).
- **Risks:** real GPU faults are rare and hard to provoke; evidence stays mostly injected.
- **Rollback:** not applicable; hardening.
- **Physical evidence:** soak runs on M4 and PC, labelled separately from injected-fault and
  simulation results.

### v0.8: Noetform integration (held)
- **Dependencies:** v0.2; accepted interface proposals.
- **Scope:**
  - ComputeMesh adapter against real workers (X6);
  - one bounded NeuralSurgeon workload that measurably benefits;
  - CodeProof-compatible performance evidence (mapping exists; gate tested at v0.36.0);
  - canonical contracts in IntelligenceOS.
- **Acceptance:**
  - the X6 round-trip;
  - the NeuralSurgeon workload beats its PyTorch baseline under the protocol;
  - a CodeProof policy evaluates sealed evidence.
- **Negative control:** NeuralSurgeon workloads with low coverage are not offloaded.
- **Risks:** dependencies on other projects' roadmaps.
- **Rollback:** integrations are optional; Constellation runs standalone.
- **Physical evidence:** real ComputeMesh workers; real NeuralSurgeon runs.

### v0.9: Scaling qualification (held)
- **Dependencies:** v0.6, v0.8.
- **Scope:** a compatibility and scalability campaign across validated backends, workload
  classes, device combinations and ComputeMesh clusters.
- **Acceptance:** the hardware validation matrix is filled to the "characterized" level for
  every backend that is claimed as supported.
- **Negative control:** an unsupported combination is reported as unsupported, not
  extrapolated.
- **Risks:** hardware availability.
- **Rollback:** not applicable.
- **Physical evidence:** every claimed combination.

### v1.0: Qualified candidate (held)
- **Dependencies:** all of the above.
- **Scope:** stable APIs, reproducible benchmarks, independent correctness verification,
  defined performance envelopes, supported-hardware documentation.
- **Acceptance:** owner-controlled release acceptance on an independent review. Not
  self-accepted.

## 5. Decisions requested
1. **Review revision:** confirm the pinned revision in `REVIEWER_PACKAGE_V0_1.md` as the review
   target.
2. **VC0–VC3:** the reviewer rules on the definitions and proposed thresholds in
   `VECTOR_COMPUTE_PROTOCOL.md`.
3. **Clean export pair:** the owner schedules a pair of exports on an idle M4 (about 9 minutes)
   to settle C1-R1. Taken on 2026-12-28 (`results_runtime/idle_pair_m4/`), but both exports broke the
   idle rule, very likely through their own work. The reviewer's ruling on that rule comes first.
4. **X3–X5:** the owner schedules access to the Windows PC.
5. **ADRs:** confirm that C1 ADRs should be written now, as documents only.
