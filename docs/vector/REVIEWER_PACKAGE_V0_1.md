# Constellation v0.1: independent reviewer package

Status: **prepared for an independent reviewer. Not self-accepted.** This package collects
what the reviewer needs to reproduce, inspect and rule on the v0.1 runtime and the compute-track
evidence. Nothing here is an acceptance ruling. An agent wrote this package; it carries no
human sign-off.

## 1. Review target
| Item | Value |
|---|---|
| Repository | `constellation-phase0`, branch `runtime-rust` (public) |
| Code and evidence revision | `b1eff5f822cb66253142dfd3a822c4356820523b` |
| Phase 0 base (frozen) | `e17169a` (`main`, unchanged) |
| Documents-only commits after it | This package and its companions (`docs/vector/*.md`). This stopped being true later on 2026-12-20: see "Code after the pin" below |
| Tags | None. Release tags are not authorized |

**Code after the pin (added 2026-12-25).** Bug fixes and measurement tools were committed after
`b1eff5f`, so the head is no longer the reviewed code. List them with
`git log --oneline b1eff5f..HEAD -- crates python scripts include examples`. The main ones are
`e8bcb74`, `b6a04a3`, `3b678be` and `facb0dd`. The review target has **not** been moved: whether to
review the pin or the head is for the owner and the reviewer to decide. The current inventory is
[V0_RECONCILIATION.md](V0_RECONCILIATION.md).

The branch also holds local-only backup refs (`backup/runtime-rust-prescrub`, `refs/original`)
from the commit-message scrub. They were never pushed, and they are not part of the review.

## 2. Reproduce
On an Apple Silicon Mac (the only hardware with L2+ evidence):

```bash
git clone https://github.com/Marioiubas/constellation-phase0.git
cd constellation-phase0
git checkout b1eff5f822cb66253142dfd3a822c4356820523b
sh scripts/check_all.sh
```

`check_all.sh` stops at the first failure. It runs, in order:
1. the Phase 0 digests (A13);
2. build, fmt and clippy;
3. the workspace tests;
4. the WGSL-on-Metal check;
5. the Windows and Linux cross-checks;
6. the C examples;
7. the Python tests, which need a local `.venv` with maturin as STATUS §3 describes.

The author's latest run on the review revision is recorded in §6.

Hardware tests the reviewer cannot run on a Mac are listed in STATUS §3. They have **never**
been run (`HARDWARE_VALIDATION_MATRIX.md`).

## 3. Acceptance criteria A1–A14
Source: `docs/runtime/STATUS.md` §2, which holds each command and its last recorded result.
The reviewer's job is to check that each command proves the stated claim, not just that it
exits 0.

| Id | Claim | Evidence class | What to scrutinise |
|---|---|---|---|
| A1 | Workspace builds, tests pass, clippy and fmt are clean | physical (M4) | Count of ignored tests (the hardware tests); flake history |
| A2 | Metal ops match the reference | physical | `reference::tolerance` derivation; GPU-time assertion |
| A3 | Heterogeneous HEFT plan over ≥ 2 dissimilar devices equals the reference | physical + `virtual` | One device in the 3-device test is a throttled virtual CPU |
| A4 | Net-margin admission declines a transfer-dominated graph and admits a heavy one | physical | The admitted case uses two identical CPU peers, and the calibration-quality gate retries up to 4× |
| A5 | Fault recovery: quarantine, generation fencing, stale-result rejection | `injected-fault` | No real GPU fault has ever been observed |
| A6 | Memory planner peak below naive; no live aliasing | physical + property test | The 200-DAG property test uses reference devices |
| A7 | C ABI examples | physical | Dynamic linking only |
| A8 | Python bindings; NeuralSurgeon offload path | physical | The NeuralSurgeon test skips unless a checkout is on `PYTHONPATH` |
| A9 | Cross-target compile for Windows and Linux | `compile-only` | Nothing executed off macOS |
| A10 | Kernel sources for CUDA, HIP, Vulkan, Level Zero, D3D12 | `compile-only` / `semantic-proxy` | Front-end checks only; Level Zero has no execution evidence at all |
| A11 | ComputeMesh adapter: tags, task entry, submit line | unit tests | Never run under a real `cmesh worker` |
| A12 | CLI devices, demo, bench | physical | The demo's bound is a smoke check (STATUS A12 note) |
| A13 | Phase 0 files byte-identical | digest | 39 files; `git diff e17169a -- docs/phase0 tools src results tests` must be empty |
| A14 | Documentation | n/a | Whether STATUS claims match the code |

## 4. Compute-track evidence (all on one M4)
Each result directory has a README with its protocol, raw data and limits. In this table,
"pre-reg." means pre-registered: the protocol was committed before the data. Every row was
measured by the author's agent, and none has been independently reproduced.

| Evidence | Location | Commit | Class | Headline | Main limitation |
|---|---|---|---|---|---|
| Single-device LLM baseline | `LLM_BASELINE_M4.md` | `420cba3` | physical-pilot | 3B Metal ~41–45 tok/s decode | llama.cpp only; no Constellation placement |
| Cost-model calibration passes 1–5 | `COST_MODEL_CALIBRATION_M4.md`, `clock_state_m4/`, `heat_model_m4/`, `sustained_load_m4/` | `76ee074`…`77da612` | physical-pilot | Idle vs sustained clocks: GPU ~4×, CPU ~5× | Busy host; no intervals |
| Admission probe (pass 6) | same file; `admission_m4/` | `46c73cc` | physical-pilot | Choices differed in 7 of 40 cases, and state-aware won all 7; mean regret ~2% vs ~14.5%; 2 of 280 splits admitted | One run pair; no interval |
| CPU work split (X2) | `CPU_WORK_SPLIT_M4.md`, `cpu_split_m4.jsonl` | `ba026c5` | physical-pilot | The bimodality is not caused by static chunking; dynamic split ~10% faster warm | Attempt 1 confounded (kept, superseded) |
| Cold-timing A/B | `cold_fix_m4/` | `86b1b2b` | physical-pilot | **Negative / inconclusive**: the trimmed-mean + dynamic-split bundle did not reduce cold/cold regret | Two builds compared; no interval |
| X1 independent requests | `x1_m4/` | `234abd7` | physical-pilot | 0.5B: +39–62% over the best single device; **3B: negative** | n = 3; 3B load-contaminated |
| Estimator comparison | `estimators_m4/` | `b68cb9a` (protocol), `ef038ec` (data) | physical, pre-reg. | Conditioning on state matters: conditional 0.8–3% regret vs pooled 22–39%; no centre wins | No intervals; one machine |
| Capability export, 2 runs | `computemesh_export_m4/` | `0d22ada`, `b1eff5f` | physical-pilot | Run-to-run spread; **labels unreliable under load** (negative) | Second run under load 1.9 → 12.9 |
| CodeProof gate compatibility | `codeproof_gate_v0.36.0/` | `90ba1a5`, `b1eff5f` | tool test | Gate v0.36.0 evaluates the reports; both real exports → block | Reports unsealed; policy digest not pinned |

Studies added after the pin, with their own READMEs: `label_load_m4/` (labels fail on a saturated
host), `gap_probe_m4/` (mixed), `tracker_variants_m4/` (first run contaminated, two rerun attempts
invalid, the third valid: `settle` candidate 10 ms, busy-target heating no effect),
`idle_pair_m4/` (both exports broke the idle rule; warm Metal differed by 25%),
`placement_oracle_m4/` (every placement of 12 small graphs: Q1 inconclusive, Q2 not usable, Q3 pass; a
"cold" CPU ran at warm speed when the GPU was busy),
`clock_coupling_m4/` (registered test of that: confirmed for the CPU, not measured for the GPU).

## 5. Questions the reviewer is asked to rule on
1. **A1–A14:** whether each criterion is met as stated, and whether any STATUS claim
   overstates its evidence.
2. **VC0–VC3:** whether the definitions and proposed thresholds in
   `VECTOR_COMPUTE_PROTOCOL.md` §5 are acceptable, or what replaces them.
3. **Evidence classes:** whether the classification in §4 is right. In particular, whether
   any "physical-pilot" result may be cited as more than a pilot.
4. **Freeze:** whether the evidence justifies lifting the v0.1 freeze for v0.2 (roadmap §4),
   or which experiments must come first. The author's recommendation is that it does not,
   until X3–X5 and an export pair inside the idle rule (C1-R1) exist.
5. **Interfaces:** whether the capability export (`COMPUTEMESH_EXPORT.md`) and the interface
   drafts (`interfaces/`) are acceptable as proposals to their owning projects.

## 6. Known gaps (stated up front)
- Five of seven backends have never executed on their hardware.
- No discrete GPU, no PCIe transfer and no multi-GPU result exists.
- **Clock-state labels (C1-R1):**
  - They are reliable at low load and under GPU-only load.
  - Metal warm labels are unreliable when the host CPU is saturated (`label_load_m4/`). The two
    fixes tested do not solve this (`tracker_variants_m4/`).
  - These results were added after the review revision `b1eff5f`. They are data and
    documentation only: no code changed.
- **Confidence intervals:**
  - Up to the pin, only the estimator study has them, from a pre-registered addendum
    (`estimators_m4/ci.json`).
  - Of the later studies, `idle_pair_m4/`, `placement_oracle_m4/` and `clock_coupling_m4/` have them.
- Graphics G1/G2 are not passed. Nothing in this package bears on them.

**Latest `check_all.sh` on the review revision** (author's run, 2026-12-20, M4, load average
3–6): exit 0, "all checks passed".
- Rust workspace: 242 passed, 0 failed, 8 ignored. The ignored tests are the hardware tests for
  CUDA ×3, HIP ×3, Level Zero ×1 and Vulkan ×1.
- Python: 38 passed and 1 skipped (the NeuralSurgeon offload test, without a checkout); then
  2 passed and 1 skipped.
- Phase 0 digests: OK.

STATUS.md §2 still records the 2026-12-14 counts (203 passed). The difference is tests added by
later commits on this branch.
