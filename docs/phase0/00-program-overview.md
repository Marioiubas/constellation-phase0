# Phase 0/1 Feasibility Program — Overview

**Project Constellation — controlled feasibility validation before any product build.**
Derived from `Heterogeneous_Multi_GPU_Runtime_Blueprint.pdf` v0.1 (17 Aug 2026), amended by
review-board direction of 17 Aug 2026.

## Program stance

Do **not** start building the full `/constellation` runtime. Convert the blueprint into a
tightly controlled Phase 0/1 feasibility program. The full product proceeds only if the
experiments demonstrate, on **at least two serviceable heterogeneous configurations**
(≥1 LAB-A-class; the adverse LAB-C bench is judged separately on correct *rejection*,
never on gain — exactly one serviceable configuration passing yields CONDITIONAL GO):

```
LCB95( median frame-time gain )  >= 15%        [E1] GO threshold; the "strong GO"
                                                designation applies at >= 20%
UCB95( Δp99 frame time )         <= 0          (block-bootstrap bounds — frames
                                                are autocorrelated)
observed correctness errors       = 0          (over the preregistered corpus + soak;
                                                frame count and binomial UCB reported)
```

High utilization on both GPUs is explicitly **not** evidence of success.

## Normative corrections to the blueprint

These two corrections are binding on every document in this package:

- **N1 — Link-budget realism.** The blueprint's 15.93 GB/s one-way figure (§34,
  HDR+depth+motion at 4K/120) exceeds a PCIe 4.0 ×8 path outright after encoding/protocol
  overhead, but fits a PCIe 5.0 ×8 path with headroom. Chipset-attached ×4 secondary
  slots — behind the platform's chipset uplink (Intel DMI or AMD chipset link; width and
  generation vary by platform and generation) — are substantially worse in both bandwidth
  and latency. All transfer budgets must therefore be stated per link class, never as a
  single number. See [03-transfer-benchmarks.md](03-transfer-benchmarks.md).
- **N2 — Measure the route, not the placement (refined v0.3).** Cross-adapter resources
  are **contractually system-memory/L0** per Microsoft's shared-heaps specification —
  measurement cannot contradict placement. What must be measured per adapter pair, driver
  set, and topology is everything the contract does *not* fix: the actual
  producer-to-consumer route, effective bandwidth, latency, copy count, DRAM traffic, and
  layout-conversion cost.

## Package contents

| # | Deliverable | Document | Type |
|---|-------------|----------|------|
| 1 | Adversarial review of load-bearing assumptions | [adversarial-review.md](adversarial-review.md) | Analysis |
| 2 | Windows 11 hardware laboratory definition | [01-hardware-lab.md](01-hardware-lab.md) | Spec |
| 3 | Topology probe (DXGI/Vulkan/CUDA correlation) | [02-topology-probe.md](02-topology-probe.md) | Spec |
| 4 | Bidirectional copy benchmarks | [03-transfer-benchmarks.md](03-transfer-benchmarks.md) | Spec |
| 5 | Cross-adapter fence/semaphore latency distributions | [03-transfer-benchmarks.md](03-transfer-benchmarks.md) | Spec |
| 6 | Deterministic single-GPU reference renderer | [04-reference-renderer.md](04-reference-renderer.md) | Spec |
| 7 | Sample-parallel ray-tracing experiment | [05-experiments.md](05-experiments.md) | Spec |
| 8 | Dynamically weighted split-frame experiment | [05-experiments.md](05-experiments.md) | Spec |
| 9 | Correctness, latency, power, memory, transfer accounting | [06-measurement-accounting.md](06-measurement-accounting.md) | Spec |
| 10 | Strict G1/G2 go/no-go report | [07-go-no-go.md](07-go-no-go.md) | Template + decision rule |

## Where work happens

| Environment | Allowed | Not possible |
|-------------|---------|--------------|
| macOS (current) | Repository planning, specs, reviews, JSON schemas, analysis tooling, CI configuration, cross-platform scaffolding | Meaningful D3D12/Vulkan-on-Windows development, PIX/GPUView/Nsight profiling, WDDM/TDR behavior, driver recovery, real topology testing |
| Windows 11 lab (see item 2) | All builds, measurements, experiments, gate evidence | — |

Every performance or correctness claim in a gate review must originate from a lab machine
under the controlled conditions of [01-hardware-lab.md](01-hardware-lab.md).

## Review outcome (item 1 — v0.2 board ruling, 18 Aug 2026)

56 findings across 8 domains; 28 passed adversarial agent verification (17 upheld, 11
adjusted), then a board audit — agent agreement is corroboration, not verification —
confirmed every critical conclusion while correcting the two-hop transfer arithmetic
that had survived the agent pass. Board rulings now binding on this package:

- **Scheduler**: the §17 inequality is replaced by the net-margin rule
  `LCB(T_saved − T_secondary − T_transfer − T_sync − T_redundant) > δ` with
  autocorrelation-aware bounds, hysteresis, separate p99/correctness constraints, and
  regime-change reversion; the lower bound becomes assignment-aware DAG critical-path.
- **Backend**: Phase 0 (G1/G2) is **D3D12-only**. Vulkan is a capability probe now and a
  post-G2 research spike; the D3D12-bridge idea is an experiment, not a fix.
- **Transfer arithmetic**: for the 132.71 MB set, the slow Gen4 ×8 leg alone is
  8.42 ms theoretical / ~9.83 ms effective — over the 8.33 ms frame; sequential legs
  16.8–19.7 ms; pipelining converges only to the slower leg.
- **Fallback**: generation-tagged resources/fences, buffered handoff surfaces, and
  quarantine of timed-out resources join the substitute-output rule.
- **Verdicts**: G2 splits into technical / workload / **commercial** tracks; the
  studio-LOI kill applies to the commercial track; market and shipped-game claims are
  hypotheses requiring sourced evidence.

Details and the ruling table: [adversarial-review.md](adversarial-review.md).

## Sequencing

1. Adversarial review (item 1) — resolves which assumptions Phase 0 must test first.
2. Lab procurement + topology probe + calibration benchmarks (items 2–5) → **G1**:
   the cross-adapter substrate is trustworthy (zero hazards, measured routes, fingerprints).
3. Reference renderer + two experiments + accounting (items 6–9) → **G2**:
   the go/no-go evidence pack.
4. Go/no-go review (item 10). Only a GO authorizes Phase 1+ (scheduler, Unreal, product).

Indicative effort: 6–10 weeks with 2–3 engineers once the lab exists. The virtual-driver
track from blueprint §30 stays out of scope entirely.
