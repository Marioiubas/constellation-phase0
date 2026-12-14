# Items 7 & 8 — The Two Feasibility Experiments

Both experiments are additions to the reference renderer (item 6), executed on the lab
benches (item 2), consuming measured curves (items 4–5), reported per item 9, judged per
item 10. Each has a primary-only twin configuration that differs **only** in offload.

## EXP-RT — Sample-parallel ray tracing (item 7)

Blueprint §21's "cleanest first demonstration", made falsifiable.

### Design

- **Work split**: per-pixel sample ranges are disjoint by device — primary computes
  samples `[0, k)`, secondary `[k, k+m)`. Counter-based RNG (keyed by sample index)
  makes **sample identity** deterministic regardless of where a sample ran. Floating-point
  accumulation is **not** order-independent, so the blend must use one of: a canonical
  reduction order (per-pixel local sums combined in a fixed device order), fixed-point
  accumulation, or evaluation strictly under the T1 epsilon contract — never a claim of
  bitwise order-independence.
- **Data placement** (per §21 table): static geometry/textures duplicated once at load,
  versioned by asset hash; BLAS built locally on each device (no cross-vendor BVH-layout
  transfer assumptions); TLAS refit/rebuilt locally from compact instance transforms sent
  per frame; per-device acceleration-structure build cost measured and charged to the plan.
- **Return path** [E6]: secondary produces compact tiles copied via the best measured
  route from item 4; primary blends and runs tonemap/denoise/present (denoiser stays on
  the primary per §21). Format discipline: an accumulated radiance **sum** must not be
  stored in RGBA16F without a proven range/precision bound — prefer RGBA16F **mean** +
  sample-count, compensated/FP32 accumulation, or ship the format only after an explicit
  error-bound test against an FP32 reference.
- **Split policy**: start with the static ratio implied by calibration
  (`m/k ≈ measured_secondary_throughput / measured_primary_throughput` on this scene
  class); one EWMA variant may adjust the ratio at scene boundaries only. No ML.

### Sweeps

Sample ratio (0 → calibrated → beyond), resolution (1440p/4K), scene (all three),
bounce depth, tile size for the return copy, and — critically — the same matrix on
LAB-C where the expectation is that the runtime's arithmetic **declines** the offload.

### Review-driven arms (adversarial-review A7)

- **ReSTIR-lite arm**: shipped PT titles run 1–2 spp ReSTIR + denoiser, not progressive
  accumulation — so accumulation results are class-A/creator evidence only. This arm
  measures whether secondary contributions can merge **pre-denoise within one 60 fps
  frame** including cross-adapter fence latency, on a 1–2 spp ReSTIR-lite + open
  denoiser path. If it fails, sample-parallel PT is formally re-scoped as a
  creator/benchmark feature in the go/no-go report, not a gaming feature.
- **T_redundant accounting**: per-frame BLAS refit + TLAS rebuild time measured on both
  adapters for the dynamic scene and charged explicitly against the offload saving in
  every reported result (the review found §17's arithmetic never charges duplicated
  builds; ~1.7× wall-time on a 0.6×-throughput secondary).
- **VRAM census (prep, no rig needed)**: peak committed VRAM of 2–3 shipped PT titles
  plus the demo scenes at 1080p/1440p/4K, against an 8/12/16 GB secondary matrix under
  the OS budget — determines the fraction of the market where the memory filter would
  admit the flagship workload at all.

### Correctness gates

- Equal total sample counts vs primary-only twin ⇒ accumulation must match within
  determinism tier T1 (documented epsilon); SSIM ≥ 0.999 on tonemapped output; zero
  NaN/Inf pixels; zero validation-layer errors or device removals.

### Success shape

End-to-end frame time (not per-pass utilization) beats the primary-only twin at equal
quality by the go/no-go margins, and the measured transfer bytes match the §34-style
prediction re-derived from item 4 curves within ±20%.

## EXP-SFR — Dynamically weighted split-frame rendering (item 8)

Blueprint §20's controller, restricted to what Phase 0 can prove.

### Design

- **Split**: single horizontal boundary (two tiles). Primary renders the region containing
  UI-heavy screen areas; composite and present always on primary.
- **Boundary controller** [E2]: measured per-macrotile (32–64 px) cost histograms, EWMA
  over 2–5 frames. Composite runs *after* the join, so it is not charged to the
  secondary's side; the boundary optimizes

  ```
  b* = argmin_b [ max( T_P(b), T_S(b) + T_xfer(b) ) + T_composite(b) + T_serial ]
  ```

  where `T_serial` (UI, final post-processing, frame generation, presentation) lives
  entirely on the primary. The §20 completion-time equality
  `∫₀ᵇ costP ≈ ∫ᵇᵂ costS + transfer_and_composite(b)` is retained only as the initial
  heuristic for seeding `b`. Movement clamped per frame; hysteresis before adopting a
  new boundary; controller decisions logged with their inputs for replay.
- **Guard bands**: kernels sampling across the boundary (SSAO, bloom taps) get an overlap
  band; band width measured and charged as duplicated work.
- **Temporal policy (Phase 0 restriction)**: TAA is the known hard case. Run two arms:
  (a) TAA disabled (MSAA or no-AA) — isolates the spatial-split question;
  (b) TAA with per-side history + guard-band reprojection — measures the temporal tax.
  Ship-blocking conclusions may only cite arm (a); arm (b) exists to price the tax.
  Arm (b) must price boundary movement fully: **history ownership migration** (columns
  changing sides carry or rebuild their history), **history invalidation**, and
  **repair cost** for newly acquired regions — guard-band rendering alone does not
  cover a moving boundary.
- **Secondary output**: color region only, one direction, compact format; no depth/motion
  return in Phase 0 (keeps the payload inside even a 4.0 ×8 budget per N1).

### Sweeps

Static 50/50 vs calibrated static vs dynamic controller; resolution; scenes 1–3 (scene 2's
moving hotspot is the controller stress test); deliberate load perturbation (dial-a-load
hotspot migration) to measure controller settle time and oscillation.

### Correctness gates

- Seam metric: gradient-discontinuity along the boundary vs single-GPU reference below
  per-scene threshold; no visible boundary in flip-book review at any controller state.
- Temporal stability: per-pixel delta variance across a 120-frame window within tolerance
  of the single-GPU reference (catches boundary shimmer).
- Zero validation errors; composite waits on the secondary's fence **or** takes the
  generation-safe escape path with the primary substitute (G1.6a semantics) — never an
  unconditional wait, and never a torn tile.

## Decline-logic simulation (adversarial-review A1/A2 — pure simulation, no rig)

**FINAL LEDGER (board ruling 20 Aug 2026) — the complete zero-hardware
technical chain is CLOSED:**

| Gate | Verdict |
|------|---------|
| DLS-0 defect demonstration | PASS |
| DLS-1 framework/kernel | PASS |
| Production randomized-probe policy | PASS |
| Runtime-fidelity/carryover handling | PASS |
| SFR E2 kernel | PASS |
| Observation-faithful controller | PASS |
| Closed-loop admission integration | PASS |
| Pointwise null/certificate | PASS |
| Canonical C3 estimand | PASS |

This authorizes the simulator evidence for Phase 0 planning. It does **not**
establish real GPU performance, p99 stability, visual correctness, or transfer
feasibility — those remain Windows-lab questions. No further statistical design
cycle is justified before hardware data exists. Remaining desk work: M2 studio
drafts and M5 anti-cheat inquiries ([m2-studio-outreach.md](m2-studio-outreach.md),
[m5-anticheat-inquiries.md](m5-anticheat-inquiries.md)); the critical path is
then LAB-A/LAB-C procurement and the D3D12 G1 measurements.

**Status (18 Aug 2026, DLS-1B-P pass)** — `src/decline_sim.py`,
`src/decline_policies.py`, `src/decline_episode.py`; 15 tests.

- **DLS-0 — demonstrate §17 failure: PASS** (closed).
- **DLS-1A — sequential simulation framework: PASS** (closed).
- **DLS-1B-K — betting e-process mathematics: PASS** (closed).
- **DLS-1B-P-STAT — randomized-probe admission design: PASS** (closed).
- **DLS-1B-P-RUNTIME: PASS. DLS-1 IS CLOSED** (board ruling 19 Aug 2026).
  Authoritative admission policy: randomized paired probes + arm-level bounded
  utility + envelope debit + fail-closed guard. Empirical-mixture results may
  prioritize candidates but never authorize offload. The 1796/3554-frame reversal
  latencies are path-faithful simulator results for this cadence and envelope —
  not hardware predictions. Production requirements recorded in code: envelope
  exceedance (M > M_max or τ > τ_max) triggers fail-closed disable or a new
  statistical generation; the sliding-window disable monitor carries an explicit
  finite-generation false-disable budget (it is operationally calibrated, not
  time-uniform). Four closure cleanups applied: dead `evolve_carry` removed;
  monolithic-vs-split carry-equivalence test added (randomized boundaries, both
  signs); C2 documentation states validity comes from the debit with the
  diagnostic only detecting envelope violations; W=16 documented as the
  conservative quantized default (W=14 is minimal for the 0.05 ms budget at L=16).

**SFR simulator — kernel PASS (ruled); integration evidence complete (v2)**
(`src/sfr_sim.py` kernel + `src/sfr_admission.py` engine, 9 tests). The ruled
Level-0 leaks are removed and the earlier 100%/0% "admission" claim stands
withdrawn (it was a DLS bridge smoke test). The integration engine is
observation-faithful: separate per-tile primary/secondary cost models in native
units (secondary observes ~ρc, never c); ρ̂ learned only from tiles both devices
actually rendered, kept identifiable by a charged ±1-tile boundary dither with
freshness ages, from a deliberately wrong prior; initialization from a charged
primary-only calibration period (density, deadline anchor, and L are all
measured); and the randomized admission arms execute the REAL controller state
machine with defined semantics — state persists across dual segments, boundary/
ρ̂/dither freeze during primary segments while ewma_p updates from full-frame
observations, the delay-3 readback queue runs continuously, timestamp loss
drops whole readbacks. A no-leak test proves decisions cannot depend on
unobserved tile costs (two worlds differing only in ρ(x) on never-secondary
tiles produce identical scores, decisions, boundaries). Mechanical fixes: b=NT
pays no composite/transfer/sync; `best_boundary` signature cleaned
(plateau-center documented); oscillation measured over the response interval on
the commanded boundary (the executed boundary's ±1 flips are designed,
charged excitation).
**Admission-safety gate v3 (board blockers closed): every unsafe cell now
carries a MACHINE-CHECKED NULL CERTIFICATE before its zero-event count means
anything.** The scalar time-averaged handicap was replaced by the pointwise
construction `H_t(ω) = S_oracle(t, ω) − S_target` on the exact executed
timeline with realized AR(1) noise, so every frame, boundary, and dither
satisfies the pairwise conditional null by construction. World draws are
coin-independent (keyed by (world-seed, frame)); each pair is simulated down
BOTH order branches from the same persisted controller state, and the
certificate `max_pair (S_AB + S_BA)/2 ≤ target + 1e-6` is emitted with each
run. Per-episode L restores independent Wilson trials. Corrected count: 15
cells + 2 adversarial construction checks.
**C3 estimand order (final closure item):** the engine now computes the
canonical DLS-1 estimand — `mean(arm_cost(ft, deadline))` per measured window,
clipping PER FRAME before averaging — identically in both certificate branches
and the mixed-coin evidence path, with no re-clip afterwards; raw means feed
only the saturation/distortion ledger. A non-commutation regression test
scripts a window where `mean(clip) = 0.4` vs `clip(mean) = 1.0` through the
real accumulation path and asserts the left-hand side to 1e-9. Non-blocking
cleanups applied: freeze semantics documented as executed ("execution freezes
during primary segments; delayed dual readbacks may retire"); trace oracle
per-episode under the realized frame multiplier; `cert_max` reported as the
upper envelope of conditional pair scores with realized mean saving as the
power explanation.
**Results (canonical estimand): all 12 gated unsafe cells certified OK and
0/1200** (δ−ε and δ × static/step/ramp; spikes, ρ-drift, nonuniform ρ, 30%
ts-loss, wrong prior; adversarial-pointwise). The adversarial construction
check performs as required: the legacy scalar handicap **VIOLATES the
certificate (cert_max +0.81 vs δ) and falsely enables 1.3%** — a mislabeled
"unsafe" cell that zero-event counting alone would have blessed. Win cells:
static/ramp detect 92.3%/97.4% @4096 (realized mean saving ≈ +0.48/+0.43 ms of
the +0.70 oracle target); the step scene's transients cap realized saving at
≈ +0.25–0.27 ms, deferring detection (0% @4096 → 96.2% @8192). Certificate-side
note: the branch-score sign bug was caught BY the certificate on its first
run — the check validates the executed code path, as intended.

- **DLS-1B-P-RUNTIME v0.6 evidence (as ruled on):**
  (a) **Residual carryover is now charged, not just measured** — every probe score
  is tested against `DELTA + B_carry(W, L)` where
  `B = M_max·e^(−W/τ_max)·(1−e^(−L/τ_max))/(L(1−e^(−1/τ_max)))` is the
  supported-envelope, measured-window bias (declared envelope M≤0.6 ms, τ≤8
  frames; B(16, L) = 0.013–0.037 ms, within the preregistered 0.05 ms budget that
  selects W=16). The order-asymmetry diagnostic is demoted to a fail-closed guard
  at fixed Bonferroni-spent checkpoints — no repeated pointwise certification
  anywhere. The long-horizon regression proves the point: at a thin washout the
  unadjusted policy admits >25% of exactly-δ episodes while the debited policy
  admits ~0; and the W=0 exhibits show the diagnostic alone cannot save an
  unwashed protocol (57–58% false enables — washout + debit are the controls).
  (b) **Post-enable is now a path-dependent simulation** (`decline_probe.py`):
  dense randomized pairs until enable, then dual-only slots with real randomized
  probe pairs at the 1-in-4 cadence, carryover state inherited at the enable
  frame and evolved through every intervening frame, disable monitor seeded ONLY
  with post-enable probes, probe completion frames stored directly.
  The withdrawn latencies are replaced by path-faithful ones: reversal disable
  **p50 ≈ 1796 / p99 ≈ 3554 frames** (~30/59 s at 60 fps), 96.5% of
  active-at-change episodes disabled, 1 false pre-change disable in 10,000.
  **Gate: 29 unsafe cells × 10k episodes — probe passes every cell** (incl.
  debited supported-carry cells and a 16,384-frame supported-carry cell).
  Cost: +0.50 wins detect in 63.1% of 4096-frame windows (median ≈ 3528 frames
  ≈ 59 s), zero false-sticky; +0.30 requires multi-minute evaluation windows. (1) Blocking now uses only the OBSERVED primary-only burn-in —
  a hidden-counterfactual test proves net cannot influence L. (2) The bound is
  applied per arm, per frame (`arm_cost = clip(frame − deadline, ±1 ms)`) BEFORE
  differencing, so the score is exactly unbiased for the declared bounded-utility
  effect; the ledger reports arm saturation, raw-vs-bounded distortion (max 2.68 ms,
  p99 0.75 ms), and pairs touching a bound. (3) The probe protocol is now
  coin → switch → washout W → measure L → switch → washout → measure, with a
  preregistered carryover gate; carryover environments show the hazard vividly —
  W=0 with the gate off: **58.2% false enables** at the δ boundary; gate on: 36.7%
  (the AB-vs-BA diagnostic sees only the asymmetric ~¼ of the bias — **washout is
  the primary control**, rule W ≥ 2τ, diagnostic is the residual guard); supported
  cells (τ8/W16, τ16/W32, cache) hold the budget. Post-enable probing is sparse
  (1-in-4): reversal disable latency is honestly **p50 ≈ 1889 / p99 ≈ 3615 frames**
  (~31–60 s at 60 fps), 0 pre-change disables miscounted.
  **Gate: 28 unsafe cells × 10k episodes — probe passes every cell with 0 false
  enables in 280,000 episodes.** Cost of full protocol fidelity: +0.50 wins detect
  in 60.6% of 4096-frame windows (median ~3326 frames ≈ 55 s); +0.30 needs
  multi-minute or cross-session evaluation windows. A legitimate production pairing:
  probe as the sole authoritative admission, the empirical mixture as a
  non-authoritative prioritizer of which plans to probe first.
  Production candidate: **`policy_probe`** — a betting e-process on
  **order-randomized paired probe scores** (blueprint §35's interleaved-A/B blocks as
  the source of validity). The coin is independent of the past and slot drift cancels
  across each pair in expectation, so the martingale null
  `E[S_k − δ | F_{k−1}] ≤ 0` holds **by construction** — no dependence assumption on
  block means (C2 true by randomization, not calibration). The direct block-mean
  e-process and the empirical mixture boundary are retained strictly as
  calibration-only comparators with oracle net observability.
  Contract v0.4: per-episode L frozen from each episode's **own** burn-in (no
  cross-episode pooling — episodes are independent trials for the Wilson gate; L
  affects power only, never validity); estimand is the **deadline-censored net
  saving** (scores censored at ±1.5 ms by declared operational bound, censor ledger
  reported: 2.7k low / 8.1k high censors, max 16.7% of one episode's pairs).
  **Per-cell gates (25 unsafe env × φ × level cells × 10k episodes, 1% budget, no
  pooling): probe PASSES every cell — 1 false enable in 250,000 unsafe episodes** —
  including heavy-tail/hetero at φ=0.8, forced under/over-blocking (same 1% budget,
  no doubled allowance), φ-shift, and the 4096-frame horizon.
  Cost of design-based validity (2048-frame win cells): +0.50 detected in 69.4%
  (median ~1220 frames), +0.30 in 43.0% (median ~1856) — production admission
  windows must be ≥30–60 s at 60 fps; false-sticky ≤0.05%; uptime 97.7–100%.
  Reversal: 7127/7212 active episodes disabled post-change, latency p50 ≈ 318 /
  p99 ≈ 621 frames, **0 pre-change disables miscounted**; the marginal drifting plan
  is never admitted at all (correct conservatism).

Before either experiment runs, the corrected scheduler arithmetic is validated offline:

- Synthetic pass timings with known true net saving (positive and negative cases) and
  realistic **serial correlation** (AR(1)-class noise — i.i.d. samples would hide that
  naive confidence intervals are too narrow); count false offloads vs missed offloads
  under the blueprint's original inequality (`upper_conf(saving) > lower_conf(cost)`)
  and the board-ruled net-margin form
  `LCB(T_saved − T_secondary − T_transfer − T_sync − T_redundant) > δ` with minimum
  sample count, block-bootstrap or autocorrelation-aware bounds, positive margin δ,
  enable/disable hysteresis, and p99/correctness held as separate constraints. The
  original form must be shown approving expected regressions at small n — this is the
  regression test that keeps the inverted rule from ever shipping.
- The additive lower bound vs the DAG critical-path bound on 5 representative frame
  DAGs, with a 3-pass D3D12 microbenchmark (dependent chain + independent filler)
  demonstrating measured T_dual below the blueprint's additive "lower bound".
- The EXP-SFR boundary controller closed-loop on recorded per-tile cost histograms:
  step/ramp disturbances, settle < 10 frames, bounded cycling, and the corrected
  balance equation (composite charged to the primary side) A/B'd against §20's form.

## Shared A/B protocol (both experiments)

- Interleaved blocks: primary-only vs candidate, ≥5 min per block, ≥3 repetitions, at
  thermal steady state (rolling clock variance < threshold before a block counts).
- Same binary, same manifest, offload toggled by config — nothing else may differ.
- All results attributed per blueprint §35: distributions not averages; negative results
  and runtime-rejected plans are first-class published outputs (rejection accuracy is a
  product feature, §35).
