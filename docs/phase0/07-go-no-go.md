# Item 10 — Strict G1/G2 Go/No-Go Report

The only two gates Phase 0 answers. Passing G1 authorizes the experiments; the G2 verdict
decides whether the full product exists. Utilization screenshots are not evidence
(blueprint "Definition of progress").

## G1 — Cross-adapter substrate is trustworthy

**Scope (board ruling v0.2): G1 and G2 are D3D12-only.** Vulkan appears in Phase 0 only
as capability bits in the topology manifest (informational, no gate weight); the Vulkan
interchange matrix is a post-G2 research spike.

Required evidence, all from lab benches with run manifests:

| # | Evidence | Bar |
|---|----------|-----|
| G1.1 | Topology manifests for every bench | Complete, correlated (no `unresolved` devices on supported pairs), `--verify` clean across sessions |
| G1.2 | Bidirectional copy matrix (item 4) | Every pair × route × class × direction measured, idle + contended; zero validation errors, zero device removals |
| G1.3 | Route measurement (correction N2) | System-memory/L0 placement **confirmed** (it is Microsoft's documented contract — measurement cannot contradict it); actual producer-to-consumer route, effective bandwidth, latency, copy count, DRAM traffic, and layout-conversion cost measured per topology |
| G1.4 | Fence distributions (item 5) | **D3D12 shared-fence** signal-to-wait distributions, including p99.9, under idle and contention (Vulkan carries no G1/G2 weight) |
| G1.5 | Reproducibility | Curves stable across two sessions on different days, ±10% at median |
| G1.6a | Synthetic stalled-fence escape (no TDR) | Secondary work stalled artificially, no device fault: escape-fence CPU-signal releases the primary queue; primary substitute output used; generation tags block a later-resuming secondary from writing into reused memory; fallback completes at a one-frame boundary. Fence-authority rule proven: each fence timeline has **one authoritative signaler** or strictly partitioned value ranges (the CPU escape signal uses a reserved range or a dedicated escape fence — never racing/rewinding the device's own values) |
| G1.6b | Actual TDR / device removal | On an **isolated, disposable Windows installation**: real secondary hang → TDR. Required: diagnostic capture (DRED/vendor), no silent corruption, controlled teardown of the removed adapter's objects, and successful primary-only reconstruction **or clean process restart**. One-frame recovery is *not* required here. (No repeated-hang loops: Windows bugchecks on the sixth GPU hang when five occur within 60 s — repetition is a hazard to document, not a test to run) |
| G1.6c | Dual removal / driver update | Live driver update (or forced dual-adapter removal) during the workload. Required: clean shutdown, state preservation, successful restart after the update — **not** uninterrupted gameplay |

**G1 verdict**: pass/fail per bench pair. A pair failing G1 is excluded from G2 rather
than blocking the program (LAB-C failing G1.6, for example, is itself a product finding).

## G2 — Multi-GPU can create value

### Verdict structure (board ruling v0.2 — three separate tracks)

| Track | Question | Evidence | A failure kills… |
|-------|----------|----------|------------------|
| **Technical** | Is the substrate + scheduler honest? | Rule lines 3–5 (correctness, stability, model honesty + correct declines) | …the program |
| **Workload** | Do the experiments win? | Rule lines 1–2 per experiment × bench × scene | …the affected workload's scope claims |
| **Commercial** | Can anyone receive the value? | Market evidence pack M1–M5 | …the **commercial product track only** — the research track continues under explicit re-authorization |

The three verdicts are reported independently and never averaged; a GO requires the
technical and workload tracks to pass, and the commercial verdict determines *what* is
built next, not *whether* the measurement was true.

### Decision rule (normative, v0.3 — statistically enforceable)

Performance and rejection are judged on **different benches** — the earlier form's
contradiction (requiring gain on a bench the scheduler is expected to decline) is
removed:

- The performance requirement must pass on **≥ 2 serviceable heterogeneous
  configurations**, at least one **LAB-A-class**, in **≥ 2 GPU-bound scenes**, by
  **either** experiment.
- **LAB-C is evaluated separately for correct rejection** — the scheduler's arithmetic
  must decline offload there with its reasoning logged. LAB-C never contributes to, nor
  counts against, the gain requirement.
- **Exactly one serviceable configuration passing ⇒ CONDITIONAL GO.**

```
1. Gain:         LCB95( median frame-time gain vs primary-only twin ) >= 15%
                 (strong GO when LCB95 >= 20%)
2. Tail:         UCB95( Δp99 ) <= 0
                 Confidence bounds by BLOCK BOOTSTRAP — frame times are
                 autocorrelated; i.i.d. intervals are invalid here.
3. Correctness:  zero observed errors across the preregistered corpus and soak
                 duration (validation layers, device removals, image tiers T1/T2,
                 seam, temporal). Report the tested frame count and the binomial
                 upper confidence bound it implies (~3/n at 95%) — "zero observed"
                 is a bounded claim, not proof of absence.
4. Stability:    >= 30 min sustained offload at thermal steady state per
                 configuration, no fallback oscillation, G1.6a repeatable during the
                 workload — PLUS one extended 6–8 h soak of the winning plan.
5. Model:        (a) median absolute percentage error <= 20%;
                 (b) one-sided cost-UNDERprediction p95 below the defined limit
                     (a good median can hide a dangerous expensive tail);
                 (c) zero false-admit decisions on the preregistered validation set;
                 (d) false rejects reported separately — they cost performance but
                     preserve safety, and must not be netted against false admits.
```

Both-GPUs-busy, average-FPS gains with worse p99, or wins only in non-representative
synthetic scenes do **not** satisfy the rule.

### Verdict space

| Verdict | Condition | Consequence |
|---------|-----------|-------------|
| GO | Rule met on ≥2 serviceable configs; LAB-C rejection evidence clean | Phase 1+ authorized: scheduler productization, Unreal pilot planning |
| CONDITIONAL GO | Exactly one serviceable configuration passes; or rule met only on PCIe 5.0 ×8/×8-class links; or only for EXP-RT | Product retargets (enthusiast segment / RT-workload-only scope); blueprint scope re-cut before Phase 1 |
| NO-GO | Rule unmet after full sweeps; or LAB-C rejection logic fails (admits plans the numbers don't close) | Program stops or pivots per §39 kill criteria; evidence pack published internally either way |

### Kill-criteria mapping (blueprint §39)

Each kill criterion gets an explicit line in the report: no workload ≥15–20% on clean
×8/×8 after optimization · p99/latency regression persists · duplication exceeds
secondary budgets in representative scenes · profiles invalidate faster than testable ·
hardware economics inferior to a single-GPU upgrade. The report must affirm or refute
each with block-level evidence.

## Market evidence pack (adversarial-review A6 — parallel to G1/G2, gated at G2)

The technical program measures whether multi-GPU *can* create value; nothing in the
blueprint measures whether anyone can receive it. These run in parallel with the lab
work at near-zero engineering cost, and their results are **mandatory lines in the G2
report**:

| # | Evidence | Method | Kill/condition trigger |
|---|----------|--------|------------------------|
| M1 | Serviceable-base estimate | Adapter-census probe (fold into item 3, community-seeded) + top-50 selling AM5/LGA1851 boards surveyed for second-slot electrical config | No-go for the gamer SKU if serviceable base falls below the agreed floor; creator/laptop SKUs re-scoped separately |
| M2 | Studio willingness | Structured interviews with 8–10 studios + postmortems with shipped-DX12-mGPU developers; target 2 conditional LOIs gated on the G2 demo | **No external studio commitment by G3 kills the commercial product track** (research continues only under explicit re-authorization) |
| M3 | Incumbent context | Lossless Scaling dual-GPU benchmarked on the exact LAB-A pair across the G2 scenes (fps, input-to-display latency, image quality) | Context, not equivalence: interpolation raises displayed FPS without reducing simulation, rendering, or input-to-photon latency. The report presents both metric sets side by side and states Constellation's latency advantage explicitly; no single smoothness beat-criterion |
| M4 | Economics criterion | Live model: software $/percent-gain vs sell-secondary-and-upgrade $/percent-gain, top-10 pairings, trailing-12-month window | Mechanical kill trigger replaces the blueprint's undecidable §39 wording |
| M5 | Anti-cheat position | Written inquiries to EAC/BattlEye (+ one publisher) on signed in-build module + companion-service IPC + out-of-band profile updates | A written refusal at week 3 re-scopes the protected-title market before Phase 1 spend |

## Report template

1. **Verdict** — one page: G1 table, G2 rule line-by-line with pass/fail, verdict,
   signatories (graphics, math/scheduling, QA, security owners per §43).
2. **Topology & calibration summary** — benches, manifests, link tables (N1 re-derived
   from measurement), route findings (N2), fence distributions.
3. **Experiment results** — per experiment × bench × scene: frame-time CDFs,
   Δmedian/Δp99 tables, correctness evidence, power, memory, duplication ledger,
   controller behavior (EXP-SFR), decline decisions with their arithmetic.
4. **Model reconciliation** — predicted vs measured transfer/sync costs: MAPE,
   one-sided underprediction p95, false-admit count (must be zero), false rejects
   listed separately.
5. **Negative results** — every rejected plan and failed configuration, per §35.
6. **Threats to validity** — thermal, driver, scene-representativeness, sample sizes.
7. **Recommendation** — GO/CONDITIONAL/NO-GO with the specific Phase 1 scope or the
   specific pivot/stop rationale.

Every table cell references run-manifest hashes (item 9). A claim without a block
directory behind it does not appear in the report.
