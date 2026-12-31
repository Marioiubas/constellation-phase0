# Reconciliation of v0.1 (2026-12-25)

Status: **the author's inventory, for the independent reviewer. It rules on nothing, raises no level
and changes no threshold.** Definitions are those of this repository. A third-party proposal of
2026-12-25 asked for this inventory as its milestone "V0"; part 4 lists where it and the repository
disagree.

Commit examined: `0a79ab6d9687f99741bb6ffa5a01f73dfde3a4a3`. Check results and logs:
`results_runtime/check_runs/`.

## 1. In brief
- A1–A14: every check that can run on the M4 passes, after one setup fault in the check script was
  fixed (part 2).
- VC0–VC3: none is met. The thresholds are still proposals.
- X1 is a pilot and X2 is done. X3–X6 have not run.
- G1 and G2 have not run and cannot run on any machine this project has.
- **Nothing has been independently reproduced.** All evidence comes from the author's agent, on one
  Apple M4 and on hosted CI machines.

## 2. Inventory
"Missing" is the independent or physical evidence that does not exist yet. The missing item common
to every row is a run by someone other than the author.

### Acceptance criteria (`docs/runtime/STATUS.md` §2)
| Id | Code | Run record | Status | Missing |
|---|---|---|---|---|
| A1 build, lint, tests | workspace | 253 passed, 0 failed, 8 ignored at `0a79ab6` (254 at `57825a7`); CI run 51837302235 on Linux, Windows, macOS | Passes | The 8 ignored tests need NVIDIA, AMD, Intel or Vulkan hardware |
| A2 Metal ops match the reference | `constellation-metal` | Same run; `metal_ops`, `metal_contract` | Passes, M4 GPU | A second Apple GPU model |
| A3 heterogeneous plan | `constellation-core` executor; `constellation-integration` | `a3_heterogeneous` | Passes; one of the three devices is virtual | Two different physical GPUs |
| A4 admission declines and admits | `constellation-core` scheduler | `a4_admission` | Passes; the admitted case uses two CPU peers | An admitted split between different physical devices |
| A5 fault recovery | `constellation-core` executor | `a5_faults`, `executor_faults`, `fault.c` | Passes with **injected** faults | A real GPU fault |
| A6 memory reuse | `constellation-core` memory planner | `a6_memory`, 200 random graphs | Passes | Discrete memory |
| A7 C ABI | `constellation-ffi`, `examples/c` | `run_c_examples.sh`; CI on Linux and macOS | Passes | Static linking; the C programs on Windows |
| A8 Python and NeuralSurgeon | `constellation-py`, `python/` | 61 passed, 1 skipped; NeuralSurgeon path 2 passed, 1 skipped | Passes, **after the script fault below** | A real NeuralSurgeon workload |
| A9 cross-target compile | workspace | `cargo check` for Windows and Linux; CI also runs the tests there | Passes. CI now gives more than compile-only evidence for the portable parts | GPU code on those systems |
| A10 kernel sources | CUDA, HIP, Vulkan, Level Zero, D3D12 crates | Front-end checks; Vulkan and D3D12 ran on **software** renderers in CI | Passes as "sources exist and parse" | A vendor compiler and GPU for each. Level Zero kernels have never executed anywhere |
| A11 ComputeMesh adapter | `constellation-computemesh` | Unit tests; `mesh-tags`, `mesh-run` | Passes, no live cluster | A run under a real worker (X6) |
| A12 command line | `constellation-cli` | `devices`, `run --demo`, `bench` | Passes | None beyond a second person |
| A13 Phase 0 frozen | 39 files | Digests match; no difference from `e17169a` | Passes | None beyond a second person |
| A14 documentation | `docs/` | n/a | STATUS and the reviewer package had stale parts, corrected with this document | The reviewer's reading |

### Compute gates (`VECTOR_COMPUTE_PROTOCOL.md` §5, all *proposed*)
| Id | Code | Run record | Status | Missing |
|---|---|---|---|---|
| VC0 reproducible measurement | `mesh-capabilities`; heat tracker | `computemesh_export_m4/`, `idle_pair_m4/`, `label_load_m4/` | **Not met** (part 3). Negative control: host load is detected, GPU-only load is not | A pair inside the idle rule; a ruling on that rule and the thresholds |
| VC1 placement decisions | scheduler, cost model | Pass 6 (40 cases), `estimators_m4/` (24 cases), `placement_oracle_m4/` (48 cases) | **Not met**: fewer than 30 graphs in each. In `placement_oracle_m4/` the regret part is not usable, because too many labels failed | A registered set of ≥ 30 graphs with an interval; labels that match the speed; VC0 first |
| VC2 independent requests | none in the runtime (llama.cpp script) | `x1_m4/` | **Not met**: pilot, n = 3. Gain with 0.5B, **loss with 3B** | ≥ 10 repetitions, a fixed δ, latency bound, idle host |
| VC3 model split over devices | none | none | **Not started** | Everything |

### Experiments (`RESEARCH_TRACKS.md` §5)
| Id | Code | Run record | Status | Missing |
|---|---|---|---|---|
| X1 two request streams, M4 | `llm_baseline.py`, `llm_independent.py` | `x1_m4/` | Pilot done | A larger registered run on an idle host |
| X2 CPU work split, M4 | CPU backend | `CPU_WORK_SPLIT_M4.md` | Done. Static chunking is not the cause of the two timing modes | A second machine |
| X3 CUDA first light | `constellation-cuda` | none | Not run; needs the PC | Everything physical |
| X4 host↔device curve | `transfer_probe` (runtime path), `pinned_probe` (driver, pinned and pageable; added 2026-12-27, tested only against a stand-in driver) | none | Not run | The run |
| X5 CPU against CUDA | `admission_probe` (`GPU_BACKEND`, added 2026-12-27) | none | Not run | Review of the probe change, then the run |
| X6 two jobs through ComputeMesh | adapter | none | Not run | Two machines and a live cluster |

### Milestones (`CONSTELLATION_ENGINEERING_ROADMAP.md` §4)
| Id | Code | Run record | Status | Missing |
|---|---|---|---|---|
| C0 validation and characterization | measurement tools | Items 1–4 and 8–10 have records | Open: items 5–7 need the PC; the reviewer has not ruled | X3–X5, a pair inside the idle rule, the review |
| C1 architecture decisions | none (design only) | ADR-03 and ADR-04 are drafts | 2 of 10 drafted; C1-R1 (labels on a loaded host) is open | A fix for C1-R1 (the two variants tested do not solve it, `tracker_variants_m4/`); X4 for ADR-02 |

### Graphics gates (`docs/phase0/07-go-no-go.md`, D3D12 only)
| Id | Code | Run record | Status | Missing |
|---|---|---|---|---|
| G1 cross-adapter substrate | `tools/probe` | none | **Not run.** Nothing in this branch counts toward it | G1.1–G1.6 on two-GPU Windows benches. None exists |
| G2 multi-GPU creates value | simulators only | `results/` holds simulations | **Not run** | G1 first; then ≥ 2 serviceable benches |

### The script fault
On a fresh clone, `scripts/check_all.sh` stopped in A8. The NeuralSurgeon step needs `torch` and
`pyarrow`, and the script installed neither. The development environment had both, added by hand, so
earlier runs did not show it. A reviewer with a NeuralSurgeon checkout would have hit the same stop.
The script now installs them into the local `.venv`. No runtime code was involved.

### Negative controls the proposal asks for
| Control | Test here |
|---|---|
| Non-finite parameter | `Graph::to_json` rejects it; `non_finite_lower_bound_never_admits` |
| Zero-duration calibration sample | `a_zero_duration_sample_does_not_take_over_a_relative_fit` |
| Malformed graph | `graph_validation.rs`; `run_task_errors_on_malformed_files` |
| Missing driver | Probe tests in every GPU backend crate |
| Old calibration file | `snapshot_round_trips_and_old_versions_are_dropped` |
| Incompatible binary | `c_programs_built_for_another_abi_stop_at_once` (added 2026-12-27; before that the examples reported a mismatch and carried on, or did not check). It covers C programs that check; the library cannot stop one that does not |

## 3. Idle pair on the M4
**No export meets the requirement, including the new pair of 2026-12-28.** The older ones:

| Export | Load, start → end (limit 2.5) | Other processes above 20% CPU |
|---|---|---|
| `idle_a` | 2.16 → **3.52** | **At the start:** XprotectService 34.6%, a desktop app 24.9% |
| `idle_b` | **3.52** → **4.68** | None at the start or end |
| `session3` | **3.55** → **6.98** | **At both:** suggestd ~100%, a sync client 53–72% |

- **Condition 1 (complete record): not met.** Exports keep summaries, not samples, and the source
  revision is a short hash.
- **Condition 2 (agreement within a 95% interval): cannot be computed**, for the same reason.
  Descriptively, `idle_a` and `idle_b` agree within 1.23×, but they ran back to back. Against
  `session3`, from a later session, 25 of 40 cold CPU groups and 11 of 40 warm Metal groups moved by
  more than 25% from `idle_a`.
- **Condition 3 (labels): all correct in all three,** but not under idle conditions, so it does not
  count.

**What was done.** A new pair is registered in `results_runtime/idle_pair_m4/PROTOCOL.md`, with the
existing rules and limits. `mesh-capabilities --raw-out` now writes every sample.

**Result (2026-12-28, `results_runtime/idle_pair_m4/`).** Both exports broke the idle rule, so the pair
is not gate evidence.
- **Idle rule:** the load ended at 3.71 and 3.77. One reading in export 1 showed another process at
  28.8% CPU.
- **Condition 1:** met.
- **Condition 2:** not met. One of four statistics agrees. Warm Metal was 24.7% slower in the second
  export, because of 12 of its 40 groups.
- **Condition 3:** met, 100% in both. The slow groups were labelled `warm` too: the condition checks
  the label against the pass, not against the speed.

**For the reviewer.**
1. None of the 15 exports so far ended at or below 2.5. In the new pair the load passed the limit only
   when the export's own warm CPU pass began, with all other processes together at 3% and 12% CPU. The
   limit stays as it is. Should end load be judged this way for a run that loads the machine itself?
2. Condition 2 is strict. Two runs of an unchanged machine agree on one statistic about 83% of the
   time, and on four independent ones about 48%.
3. Should condition 3 also check speed? Today a group that runs 2 to 4 times slower than before still
   counts as correctly labelled. `placement_oracle_m4/` adds a second example: a CPU labelled `cold` ran
   at warm speed when only the GPU had been heated. `clock_coupling_m4/` confirms that one in a registered
   test, and adds a third (descriptive): with both devices loaded, slow GPUs were labelled `warm`.

## 4. Where the proposal and the repository disagree
| Proposal | Repository |
|---|---|
| Milestones V0–V9 | C0, C1, v0.2–v1.0. These ids stay in use |
| Review and measure `facb0dd` | The head is `0a79ab6`. The tracker rerun was measured on the revision it was registered with, `b6a04a3` |
| "2 of 280 graphs" were split | 280 is decisions: 5 graphs in 40 cases, 7 rounds each |
| 2% regret for state-aware placement | True against at most four placements per case. The test against all placements (2026-12-29) gave no usable regret |
| At a larger size the CPU "may" slow the workload | It did, in all three repetitions of X1 3B. The host was busy |
| "Complete" X1 and X2 | X2 is done; X1 has a pilot |
| Placement can rely on device state | Metal's warm labels fail when the host CPU is saturated (C1-R1). The proposal does not mention it |
| X4 measures pinned and pageable | Same definition here. Until 2026-12-27 no probe measured pinned memory |
| Software Vulkan and D3D12 runs stay software evidence | Agreed |
| Gates and levels are not changed | Agreed |

## 5. The proposal's V2 to V9
None is started. The author's view:

| Milestone | Would do it? | Why |
|---|---|---|
| V2 prediction and uncertainty | **Measurement part next; code later** | The every-placement test has run (2026-12-29) and was inconclusive. Next would be a registered test of whether one clock state per device is enough. Scheduler changes wait for the review |
| V3 residency and memory safety | Later | First measure what repeated uploads cost. On unified memory it may be little, so X4 decides |
| V4 independent workloads, local scheduler | Later | X1 is n = 3 and negative for the larger model. A properly sized VC2 run comes first |
| V5 NeuralSurgeon weight operations | Profile only, later | No real profile exists. If the supported operators are a small share of the time, there is nothing to speed up |
| V6 LLM serving and memory tiers | Later, with llama.cpp as the workload. **An own serving stack: not at all** | Established runtimes already do this, and Constellation has no quantized or attention kernels |
| V7 multi-device and fleet | Later | Blocked: no machine has two GPUs. X6 could come sooner, after X3 |
| V8 recovery and security | Later | Only injected faults exist, and a real device must work before its failures can be studied |
| V9 product and publication | Later | Needs an independent reproduction and at least one L4 machine; there is neither |
