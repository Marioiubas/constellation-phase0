# How the adaptive-compute proposal maps to this roadmap

Status: **reading aid. It authorizes nothing and adds no milestone.**

A proposal dated 2026-12-25 suggests a "Calibrated Admission and Residency Engine" (CARE) and
milestones V0–V9. Most of it is already in
[CONSTELLATION_ENGINEERING_ROADMAP.md](CONSTELLATION_ENGINEERING_ROADMAP.md) under other names.
**The roadmap's ids stay in use.** The proposal's V-numbers appear only in this table, because they
are easily confused with the gates VC0–VC3.

| Proposal | Here | State | What it adds |
|---|---|---|---|
| V0 Reconcile and freeze | C0; `REVIEWER_PACKAGE_V0_1.md` | Inventory in [V0_RECONCILIATION.md](V0_RECONCILIATION.md); independent review pending | Nothing new |
| V1 Hardware characterization | C0; X1–X5 | M4: pilots. PC: not started | Nothing new |
| V2 Prediction and uncertainty | C1 ADR-03, then v0.2 | [Draft](adr/ADR-03-confidence-aware-cost-prediction.md) | Intervals judged by their coverage; whole graphs held out; a comparison with every placement (`results_runtime/placement_oracle_m4/`) |
| V3 Residency and memory safety | C1 ADR-04, then v0.3 | [Draft](adr/ADR-04-memory-residency-and-transfers.md); code held | A state for every copy; budgets |
| V4 Independent workloads, local scheduler | VC2, v0.4, v0.6 | X1 pilot only; code held | Arrival rates, deadlines and fairness as test conditions |
| V5 NeuralSurgeon weight operations | v0.8; `interfaces/NEURALSURGEON.md` | No real profile exists | **New:** a concrete candidate, low-rank weight updates. Profile first |
| V6 Model serving and memory tiers | v0.5, VC3 | Held | Fitting a larger model is a capacity result, not a speedup |
| V7 Multi-device and fleet | v0.6, v0.9, X6; `SCALING_RESEARCH_PLAN.md` | Blocked on hardware | Nothing new |
| V8 Recovery and security | v0.7 | Held; injected faults only | GPU memory, staging files and crash dumps as sensitive data |
| V9 Product and publication | v0.8–v1.0 | Held | A package for independent reproduction |

## Taken up now, inside the freeze
- The every-placement test: run on 2026-12-29, inconclusive (`results_runtime/placement_oracle_m4/`).
- Drafts of ADR-03 and ADR-04.

## Where this repository differs from the proposal
1. **Clock-state labels.** The proposal's planner relies on device state but does not mention that
   Metal's warm labels fail on a saturated host (open problem C1-R1). State-aware placement stays
   limited to an unsaturated host until that is solved.
2. **The 2% regret figure.** It compares against at most four placements per case, not against all of
   them.
3. **X1 with the 3B model.** The proposal says the CPU *may* slow the combined workload. It did, in
   all three repetitions (`results_runtime/x1_m4/`; the host was busy during that run).
4. **Which code to measure.** The proposal wants the fixes of 2026-12-25 in the next measurement.
   The tracker-variants rerun was measured on the revision it was queued with. New experiments use the
   fixed code.

## Not adopted
- New gates or thresholds. VC0–VC3 stay as proposed, awaiting the reviewer's ruling.
- Any v0.2+ code, new public schema, or change to another repository.
