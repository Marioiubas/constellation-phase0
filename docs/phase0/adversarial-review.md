# Item 1 — Adversarial Review of Load-Bearing Assumptions

**Source**: `Heterogeneous_Multi_GPU_Runtime_Blueprint.pdf` v0.1 (17 Aug 2026).
**Method**: 8 independent domain reviewers (PCIe/transfer, D3D12, Vulkan, scheduling math,
workloads, Unreal, Windows platform, validation/market) each stress-tested their domain's
load-bearing assumptions against the PDF and external authoritative sources (Microsoft,
Khronos, vendor documentation, market data). All 28 contested or high-impact findings then
went to an adversarial verification pass instructed to *refute* them. Result: **56
findings — 3 hold cleanly, 36 hold with caveats, 13 contested, 4 wrong**. Of the 28
verified: 17 upheld, 11 adjusted, 0 overturned by the agent pass.

**Status: v0.2 — board-audited, 18 Aug 2026.** Agent agreement is corroboration, not
verification; the specifications and arithmetic are what count. The board audit confirmed
every critical finding's conclusion, but corrected the two-hop transfer arithmetic that
survived the agent verification pass (see A4), re-scoped two remedies (A3, A6), and
tightened the corrected scheduler rule (A1). This is why the review does not carry a
"fully verified" stamp.

## Board ruling on the critical findings

| Finding | Ruling | Required adjustment |
|---|---|---|
| A1 — confidence rule inverted | Confirmed, critical | Adopt corrected net-margin rule immediately |
| A2 — claimed lower bound invalid | Confirmed in principle | Assignment-aware DAG critical-path analysis |
| A3 — Vulkan path impossible | Direct Vulkan path confirmed broken | D3D12 bridge remains **experimental**; Phase 0 is D3D12-only |
| A4 — transfer budget kills flagship payload | Confirmed; the 6.4 ms figure was wrong | Two-hop timing model corrected (below) |
| A5 — fallback requires architecture | Confirmed | Add resource quarantine and generation control |
| A6 — market thesis | Valid concern, not technically "verified" | Treat as a **commercial gate**, separate from technical verdicts |
| A7 — demo relevance | Strong hypothesis | Phase 0 must measure it |

**Overall verdict**: the blueprint's engineering discipline is real — its pessimistic
calls (no VRAM pooling, cache-GPU "Reject", WDDM virtual driver "research only",
anti-cheat posture) all survived review. The defects concentrate in four places: two
mathematical errors in the scheduling core, a dead-on-arrival Vulkan interchange design,
unpriced consequences of its own transfer arithmetic on its own flagship hardware, and a
market thesis with no measurement anywhere in the program. Everything found is fixable
on paper now or resolvable by a named Phase 0 test.

---

## A. The seven program-changing findings

### A1. The §17 offload rule is inverted — the safety property is false as written  ⟨critical · upheld⟩

Blueprint: `offload i only if upper_confidence(T_saved) > lower_confidence(T_transfer +
T_sync + T_secondary)`. That is the **widest possible acceptance region**: the most
optimistic saving against the most optimistic (lowest) cost. Worked example: true saving
0.8 ms, true cost 1.0 ms (a net regression), σ = 0.5 ms, n = 9 → 95% bounds approve the
offload, and approval probability *rises* as samples shrink. The adjacent instruction to
"use conservative confidence bounds during warm-up" therefore *loosens* the gate exactly
when data is scarcest — inverting the mission statement ("decline whenever measured cost
erases the gain").
**Fix (board-ruled form)**: bound the **net margin** directly — saving and cost estimates
share frame context and are correlated, so one bound on the net is tighter and correct:

```
LCB( T_saved − T_secondary − T_transfer − T_sync − T_redundant ) > δ,   δ > 0
```

with: a minimum sample count; block-bootstrap or autocorrelation-aware confidence bounds
(frame times are serially correlated — i.i.d. intervals are too narrow); enable/disable
hysteresis; **p99 and correctness as separate constraints**, never folded into the mean
bound; and forced reversion to primary-only during topology, temperature, clock, driver,
or scene transitions. **Phase 0**: simulation on synthetic *autocorrelated* timings
counting false offloads under the original and corrected forms
([05-experiments.md](05-experiments.md) decline-logic arm).

### A2. The §17 lower bound is not a lower bound  ⟨high · upheld⟩

`T_dual >= max(W0/P0, W1/P1) + T_critical_transfer + T_critical_sync` ignores
transfer/compute overlap: copy engines run in parallel with 3D/compute, so a legal
overlapped schedule beats the "bound" (verified counterexample). Scalar `W/P` is also
undefined for dissimilar GPUs — the 4060 Ti/5070 ratio is 0.71 in FP32 but 0.43 in
memory bandwidth, a ~65% spread by pass class.
**Fix (board-ruled)**: assignment-aware DAG critical-path analysis —
`T_dual(x) >= max(W0(x)/P0_class, W1(x)/P1_class, CP(G, x))`, computed per candidate
assignment `x`, where `CP` charges transfer + sync only on the edges that assignment
actually cuts, and `P` is a per-pass-class throughput, never a scalar. Ideal-speedup
ceilings published per class, plus an Amdahl correction for the non-offloadable primary
tail (post/UI/present ≈ 3 ms/frame caps realistic H2 speedup near 1.3–1.4× before
transfer costs).

### A3. The Vulkan separate-devices path is dead on arrival; the device-group path is dead code  ⟨critical · confirmed with correction⟩

The Vulkan external-memory and external-semaphore compatibility tables require matching
`driverUUID` **and** `deviceUUID` for every Win32 handle type — two different physical
GPUs can never satisfy them. §14's "separate devices + `VK_KHR_external_memory_win32`"
row will fail its own bidirectional release gate on essentially all target hardware.
Meanwhile device groups never contain unlinked/heterogeneous adapters (single-vendor,
driver-linked only; SLI/NVLink is gone from consumer hardware), so the "preferred"
branch fires with probability ~0 — yet §41 staffs it and §42 gives it a repo directory.
**Fix (board-ruled): Phase 0 is D3D12-only.** The candidate replacements are experiments,
not fixes: the D3D12 cross-adapter-heap bridge (heap opened per adapter, imported
same-adapter into each Vulkan device) may still be rejected on allocation-identity rules,
and `VK_EXT_external_memory_host` is host-memory import/staging, not high-performance
heterogeneous GPU sharing. Vulkan is demoted to a capability/enumeration probe during
Phase 0 (informational only) and a **post-G2 research spike** running the handle-type ×
direction × vendor matrix in [03-transfer-benchmarks.md](03-transfer-benchmarks.md)
(functional round-trip with checksums, not capability queries — capability bits do not
attest cross-driver validity, and validation layers cannot see cross-device races).
Device groups: enumeration probe only.

### A4. The blueprint's own flagship hardware can't carry its own headline payload  ⟨high · upheld⟩

The RTX 4060 Ti — the named H2 secondary — is electrically PCIe 4.0 ×8 (~13.5 GB/s
effective) in any slot, on any board. The §34 full-resolution temporal set (15.93 GB/s
one-way) *exceeds* that link outright; "an ×8-class link can be consumed" is understated,
and the document never connects the two facts. Further (adjusted finding): every unlinked
handoff is a two-hop system-memory bounce — payload crosses each GPU's link once and
DRAM twice (~32 GB/s of DRAM traffic for the full set at 120 Hz, 35–50% of desktop DDR5
practical bandwidth, contending with the CPU simulation) — and neither the two-leg
composition rule nor a DRAM-contention term exists in §19's cost model.
**Corrected two-hop arithmetic (v0.2)** — the earlier synthesis wrongly applied a
single-surface round trip (66.36 MB RGBA16F: ~5.1 + ~1.3 ≈ 6.4 ms) to the full set. For
the 132.71 MB temporal set: one traversal of a Gen4 ×8 link takes **8.42 ms theoretical**
(15.754 GB/s post-encoding) and **~9.83 ms** at ~13.5 GB/s effective — the slow leg alone
exceeds the 8.33 ms frame. Sequential two legs: ~16.8–19.7 ms on ×8-class pairs
(~12.5 ms on H2's asymmetric links). Perfect chunk-pipelining converges only to the
slower leg, ≥ 8.4–9.8 ms, before sync and DRAM effects — and steady-state 120 fps needs
15.93 GB/s through *both* legs while the slow leg supplies ~13.5 GB/s. Infeasible however
scheduled.
**Fix**: per-link-class budgets (normative rule N1), a composed two-hop admission rule
with derate `payload <= k × encoded_rate` (k ≈ 0.7 pending measurement), a latency
axis in the early-rejection filter (a plan can be bandwidth-feasible and still one frame
late), and DRAM counters in the calibration suite. All already encoded in
[03-transfer-benchmarks.md](03-transfer-benchmarks.md).

### A5. Fallback-on-fault is an architecture requirement, not a policy line  ⟨critical · adjusted⟩

Per-adapter TDR survival is real at the API level, but: a primary queue GPU-waiting on a
shared fence the hung secondary will never signal has **no cancel API** — recovery
requires an app watchdog CPU-signal plus a substitute output for every offloaded pass
(nowhere required by the blueprint); VidMm purges the reset adapter's allocations; the
0x142 process-level block may hit the *game process* since the runtime is in-process; and
the flagship dual-NVIDIA pairing shares one KMD instance, where sibling-adapter survival
is undocumented. A driver update (monthly cadence) removes devices on **both** adapters
simultaneously — a case no blueprint section addresses. (Verification corrected one
critique claim: §23/§27 disablement is already hard-sticky, so the 5-hangs-in-60s
bugcheck risk reduces to classifying Device-class errors correctly.)
**Fix (board-ruled invariants)**: a CPU-signaled escape fence is unsafe alone — a
secondary that later *resumes* can write into resources the primary has already reused.
Every offload therefore carries: a valid primary substitute output;
**generation-tagged resources and fences**; double- or triple-buffered handoff surfaces;
**quarantine of timed-out resources** with no reuse until device-removal or fence state
resolves; primary-only reconstruction at the next safe frame boundary; per-adapter handle
tracking with teardown order; and a dual-removal response. **Phase 0 (v0.3 split)**: the
three G1.6 drills in [07-go-no-go.md](07-go-no-go.md), run on same-vendor and
cross-vendor benches — G1.6a synthetic stalled-fence escape (no TDR; includes the
resume-after-escape write test and the one-authoritative-signaler fence rule), G1.6b real
TDR/device removal on an isolated disposable Windows install (diagnostics, no silent
corruption, reconstruction *or* clean restart — no one-frame requirement), and G1.6c
dual-removal/driver update (clean shutdown, state preservation, restart). Repeated-hang
loops are documented as a hazard, not run as a test — Windows bugchecks on the sixth GPU
hang within a minute.

### A6. The market thesis is unmeasured, and the modal real topology is the one the runtime rejects  ⟨critical · upheld⟩

Steam's survey doesn't report secondary adapters; SLI-era dual-GPU peaked at 1–2%;
the modal Steam machine is now a hybrid laptop (H4, where ideal speedup is ~1.05–1.15×);
and mainstream boards offer exactly the H5 chipset-×4 topology the blueprint's own
scheduler is designed to *reject*. The serviceable gamer base — (dual-dGPU) ∩ (×8/×8
boards) ∩ (PSU/thermal headroom) — is plausibly well under 1%. Every structurally
identical predecessor (DX12 explicit multi-adapter, SLI profiles, CrossFire, Intel Deep
Link) died, and the program requires no studio-commitment evidence until after 36–58
weeks of spend. The $7 universal competitor (Lossless Scaling dual-GPU frame generation)
is never named, and G2 benchmarks only against primary-only.
**Fix (board-ruled)**: a **commercial gate, separate from the technical verdicts**.
Adapter census probe, top-50 motherboard second-slot survey, studio letters of intent —
where "no LOI by G3" kills the *commercial product track*, not the underlying research —
a mechanical economics criterion (trailing-12-month price window), and a Lossless Scaling
**context** benchmark: LS is not an equivalent product, because interpolation raises
displayed FPS without reducing simulation, rendering, or input-to-photon latency — the
axis Constellation must win — so the report presents both metrics side by side rather
than a single smoothness beat-criterion. All market-size and adoption claims remain
**hypotheses requiring sourced evidence** until the census returns. In
[07-go-no-go.md](07-go-no-go.md) as the market evidence pack.

### A7. The two demo workloads are weaker consumer evidence than rated  ⟨high · upheld⟩

Sample-parallel accumulating path tracing — the §6 "Best" — is the player-facing mode of
approximately **zero** shipped titles; the ~10-12 shipped PT games run 1–2 spp ReSTIR +
vendor denoiser + temporal history, which is hostile to the split (pre-denoise same-frame
merge deadline; vendor-locked denoiser; reservoir state not mergeable as independent
samples). VRAM duplication compounds it: shipped PT content needs 12–16 GB, so the §18
memory filter correctly rejects the offload on exactly the content where PT matters
(adverse selection; the blueprint's §39 kill criterion anticipates this but §6 never
quantifies it). Dynamic scenes also pay a duplicated BLAS/TLAS build tax on the weaker
GPU (~1.7× wall time) that §17's arithmetic never charges. Split-frame "Strong" is
honest only for forward-ish renderers: TAA history reprojection defeats any fixed guard
band, SSR is unbounded across the seam, and the pre-TAA half-frame payload sits at the
ceiling of common links — "Conditional" is the honest rating for deferred+TAA engines.
**Fix**: keep both experiments but re-scope the claims: EXP-RT is class-A/creator
evidence unless the ReSTIR-lite arm passes; add `T_redundant` to the offload inequality;
run the VRAM census; EXP-SFR ships with the TAA-off arm as the citable result and the
TAA arm as the priced tax — all already in [05-experiments.md](05-experiments.md).
Board note: the title census and pipeline-hostility claims are themselves **strong
hypotheses that Phase 0 must measure and source**, not settled facts — the ReSTIR-lite
arm exists precisely to decide them.

---

## B. Findings register (by domain)

Verdicts are post-verification. ⟪test⟫ names the Phase 0 item that resolves the finding.

### PCIe topology & transfer arithmetic
| Verdict | Sev | Finding |
|---|---|---|
| holds | low | §34 payload arithmetic re-derived and correct; keep as unit tests in the cost model |
| upheld | high | H2 secondary is Gen4 ×8 electrical; full-res temporal set exceeds it outright (→ A4) ⟪item 4⟫ |
| adjusted | high | One-way counting: two-hop bounce + DRAM double-cost real; §34 is rejection-only so failure mode is a too-loose filter + missing DRAM term, not systematic admission (→ A4) ⟪item 4⟫ |
| holds+cav | med | Bandwidth-only rejection admits latency-infeasible plans; add transfer-time axis ⟪item 4⟫ |
| holds+cav | med | H5 chipset-×4 is plausibly the *modal* consumer dual-slot topology, not an edge case (→ A6) ⟪market pack⟫ |
| holds+cav | med | No planning derate: adopt `k×encoded_rate` rejection with measured k; budget WDDM paging + game streaming ⟪item 4⟫ |

### D3D12 unlinked multi-adapter
| Verdict | Sev | Finding |
|---|---|---|
| holds | med | Cross-adapter heaps in system memory is Microsoft's documented contract (L0), not just a conservative model — placement is guaranteed; *performance* of the route still must be measured (refines N2); on H4 the iGPU side is zero-crossing local DRAM |
| adjusted | high | §34 single-leg filter vs composed cost: full-set slow leg alone is 8.4–9.8 ms > the 8.33 ms frame; sequential legs 16.8–19.7 ms on ×8-class pairs (board-corrected v0.2 — an earlier 6.4 ms figure conflated a single surface with the full set) ⟪item 4⟫ |
| holds+cav | med | `CrossAdapterRowMajorTextureSupported` is typically FALSE on discrete consumer parts → copy-only floor, tiled↔linear conversion both ways; enumerate on fleet ⟪item 3⟫ |
| upheld | high | Cross-adapter fence "no CPU wait" is app-API-level only: pre-WDDM 3.2 native fences, the OS scheduler CPU-mediates each release; fence value lives in sysmem; p99/p99.9 unmeasured ⟪item 5⟫ |
| holds+cav | med | Residency: budgets are advisory and move with other processes; cross-adapter heaps drain the shared non-local budget; H4 double-counts one physical pool ⟪items 4, 9⟫ |
| holds+cav | med | Copy-queue choice: engine contention with title streaming, iGPU blit-engine asymmetry, push-vs-pull asymmetry — all measurement axes ⟪item 4⟫ |
| holds+cav | med | Cross-vendor path is spec-clean but has ~zero driver QA exposure since 2016; per-driver-pair conformance gate required before enabling plans ⟪item 3 + G1⟫ |
| holds+cav | low | Agility SDK pinning stabilizes the API layer only; DXGI/WDDM/HAGS ride Windows Update — add OS build + HAGS to the fingerprint ⟪item 3⟫ |

### Vulkan backend
| Verdict | Sev | Finding |
|---|---|---|
| confirmed (adj) | crit | External memory cross-GPU has zero spec mechanism (deviceUUID must match); path DOA as specified (→ A3); correction: Khronos #614 is closed-unresolved, not open ⟪item 3 matrix⟫ |
| upheld | high | External semaphores identically restricted; viable fabrics are D3D12 shared-fence bridge or CPU relay (~0.3–0.5 ms/hop = ~10% of 120 Hz frame on 2–3 edges) ⟪item 5⟫ |
| upheld | high | Device groups never expose unlinked/heterogeneous adapters on 2026 hardware; "preferred" path is dead code — cut to enumeration probe (→ A3) |
| holds+cav | med | Capability queries ≠ cross-driver validity; gate must be functional round-trip with checksums per format class ⟪item 3⟫ |
| holds+cav | med | Validation layers are single-device; cross-device races invisible — runtime needs its own ownership/hazard checker; "zero validation errors" under-tests the novel failure class ⟪item 6 CI⟫ |
| holds+cav | low | Timeline semaphore `maxTimelineSemaphoreValueDifference` ≥ 2³¹−1 only — forbid bit-packing frame|pass into values ⟪spec rule⟫ |

### Scheduling mathematics
| Verdict | Sev | Finding |
|---|---|---|
| upheld | crit | Offload confidence rule inverted (→ A1) ⟪item 7 simulation⟫ |
| upheld | high | Lower bound invalid under overlap; scalar W/P undefined for unrelated machines (→ A2) |
| upheld | high | p99-first gate unenforceable predictively (~1000 samples ≈ 17 s per plan per context vs comparable thermal-drift timescale); honest form = offline priors + fast tail proxies + explicit exposure budget of K bad frames ⟪item 9 spec⟫ |
| holds+cav | med | Objective terms AddedInputLatency and Energy are below online telemetry resolution (NVML ~1 s averaging); objective is a design-time rubric, not the online loss — say so ⟪item 9⟫ |
| holds+cav | med | Ideal-speedup needs per-pass-class ratios; dGPU+iGPU ceiling 1.05–1.15× means render offload to iGPU is near-certainly not worth it ⟪item 4 per-class microbench⟫ |
| holds+cav | med | SFR controller: balance equation biases the split (composite mis-assigned), stability asserted not analyzed, and the counterfactual cost of the *other* GPU's unrendered region is never observed — needs per-class scale-factor model ⟪item 8 simulation⟫ |
| holds+cav | low | HEFT fine at this scale; exhaustive 2^k enumeration is exact and equally cheap — either works, re-time under contention-aware simulator |
| holds+cav | low | Bandit framing: actually an MDP with switching costs; minimum pull duration ≥ tail window; protected-session covariate shift — design note only |

### Workload feasibility
| Verdict | Sev | Finding |
|---|---|---|
| adjusted | high | VRAM duplication → §18 filter rejects flagship PT content on 8–12 GB secondaries (adverse selection); §39 already names the kill criterion — quantification is what's missing (→ A7) ⟪item 9 census⟫ |
| adjusted | high | Duplicated BLAS/TLAS build tax (~1.7× wall on 0.6× secondary) real; §33 measures it but §17 never charges it — add `T_redundant` term (→ A7) ⟪item 7⟫ |
| holds+cav | med | Accumulation "compact" holds at 1080p, conditional at 4K on real links; "deterministic" must read "reproducibly partitioned and unbiased"; per-tile splits leak per-vendor systematic differences as seams ⟪items 7, 9⟫ |
| upheld | high | Sample-parallel PT ≈ zero shipped consumer titles; ReSTIR pipeline hostile to the split (→ A7) ⟪item 7 ReSTIR-lite arm⟫ |
| upheld | high | SFR "Strong" → honest rating "Conditional" for deferred+TAA+SSR engines (→ A7) ⟪item 8⟫ |
| holds+cav | med | Amdahl: primary-only tail (post+UI+present) caps H2 speedup at ~1.3–1.4×; §17 ceiling is 20–40% optimistic — correct the formula ⟪item 9⟫ |
| holds+cav | low | Remaining §6 ratings well calibrated; split FG row into Reject (vendor SDK) / Risky (open FG); VR footnote on viewport row |

### Unreal integration
| Verdict | Sev | Finding |
|---|---|---|
| adjusted | crit | RDG plugins are add-only (no enumeration/ownership/redirection); command-list boundaries emergent; temporal state renderer-owned → general movability is engine surgery. Pilot-as-scoped is plausible; the mispricing is pilot→production extrapolation ⟪2-week extraction spike⟫ |
| holds+cav | med | RHI bridge genuinely holds (ID3D12DynamicRHI): device/queue/resource access, manual fences at submission-tail granularity — enables end-of-frame offload without patches ⟪1-week plugin spike⟫ |
| holds+cav | med | nDisplay precedent is misleading comfort: linked-node adapters only; Epic's answer to no-link was multi-process, not unlinked multi-adapter |
| upheld | high | Patchset rebase every ~6 months against actively churned RHI/RDG, × per-title pinned minors; 2 engineers also own plugin/tooling/QA — under-resourced ⟪churn measurement⟫ |
| adjusted | high | 12–20wk pilot plausible as narrowly scoped; zero contingency for the §29-acknowledged patchset branch (2× blowout if it fires) ⟪spike-then-re-estimate⟫ |
| adjusted | med | Upstreaming: no realistic path (low single digits); read "upstreamable boundaries" as rebase hygiene for a permanent fork; patchset reaches source-build licensees only — blueprint doesn't claim otherwise but should state both |
| adjusted | med | UE-first sequencing is defensible (go/no-go fires at G2/G3 first); cheap hedge = parallel cooperative-engine LOIs before committing Phase 4 ⟪market pack⟫ |

### Windows platform, drivers, security
| Verdict | Sev | Finding |
|---|---|---|
| adjusted | crit | TDR survival: API story holds; unaddressed = fence-wait cancel gap, substitute outputs, purged allocations, in-process 0x142, shared-KMD sibling survival, simultaneous dual-adapter removal on driver update (→ A5) ⟪G1.6 harness⟫ |
| upheld | high | Device-removed recovery is an architecture requirement (per-adapter handle tracking, teardown order); dual-removal has no stated response ⟪G1.6⟫ |
| upheld | high | Driver-change invalidation × real cadence (union of two vendors + Windows Update ≈ 2–4/month) → profiles invalid most of the time for most users; needs silent background recalibration or prior-with-widened-bounds — neither specified ⟪cross-driver delta measurement⟫ |
| upheld | high | Anti-cheat: SDK-only for protected titles (zero retrofit); IPC channel design must be pre-cleared per AC vendor; written inquiries are week-3 work, not G4 work ⟪market pack⟫ |
| holds | low | WDDM virtual composite adapter "research only" is correct — arguably already meets its own kill condition today |
| holds+cav | low | Telemetry: hardware fingerprint is pseudonymous personal data — salt per install; extend stripping to crash bundles; service does verification, not signing; LocalService + signed-update pinning ⟪privacy review⟫ |

### Validation program & market
| Verdict | Sev | Finding |
|---|---|---|
| upheld | crit | Serviceable market unmeasured and plausibly <1% for the gamer SKU; no market gate before Phase 1 (→ A6) ⟪market pack⟫ |
| adjusted | crit | Class B adoption: precedent uniformly negative (EMA/SLI/CrossFire/Deep Link — the latter's discontinuation reasons are inferred, not stated by Intel); no studio evidence required until Phase 5 → add LOI gate + kill criterion ⟪market pack⟫ |
| upheld | high | Lossless Scaling dual-GPU is the unnamed incumbent ($7, universal, ~3–5 ms added latency by community measurement); G2 needs a beat-criterion vs it ⟪market pack⟫ |
| upheld | high | H-matrix missing decisive axes: display-attach point (field-decisive per LS community), PCIe generation as explicit axis, ReBAR (hypothesis) ⟪item 2/4 sweeps⟫ |
| holds+cav | med | Gates: G2 image pass has no numeric threshold and scenes are team-selected; G3 "no oscillation" unfalsifiable; G5 has zero field-performance criterion — rewrite with numbers ⟪item 10, done⟫ |
| upheld | high | Kill list missing: anti-cheat/publisher veto, no-adoption, sustained power/thermal regression, present-path/display-topology failure, class A→B transfer gap ⟪item 10 additions⟫ |
| holds+cav | med | Economics kill criterion flips sign with GPU price cycles (Aug 2026 spike currently favors the product); needs a trailing-window mechanical definition ⟪market pack⟫ |
| holds+cav | med | Team sums to 16–17 not 15; QA lab thin for the matrix; no dev-rel role but G5 needs a partner title; ship the class-A demo publicly at G2–G3 as the early market probe |

---

## C. Blueprint amendments (paper fixes, cost ≈ zero, do before any code)

1. §17: replace the inverted inequality with the net-margin rule
   `LCB(T_saved − T_secondary − T_transfer − T_sync − T_redundant) > δ` — minimum sample
   count, autocorrelation-aware bounds, hysteresis, separate p99/correctness constraints,
   regime-change reversion (A1).
2. §17: replace the additive bound with the assignment-aware DAG critical-path bound;
   per-class throughput ratios; Amdahl-corrected ceiling
   `T_frame / (T_serial + (T_frame−T_serial)/(1+r))` (A2).
3. §17: `T_redundant` (duplicated AS builds, guard-band overlap) is a named term in the
   rule above.
4. §14: **Phase 0 backend is D3D12-only**; Vulkan demoted to capability probe now and a
   post-G2 research spike (D3D12 bridge and host staging are experiments, not fixes);
   device groups → enumeration probe (A3).
5. §34: per-link-class budget table; corrected two-hop composition (sequential legs sum,
   pipelined asymptote = slower leg); `k×encoded_rate` derate; latency axis;
   DRAM-contention line item (A4).
6. §12/§23/§27: substitute-output rule for every offloaded pass; watchdog CPU-signal;
   **generation-tagged resources and fences; buffered handoff surfaces; quarantine of
   timed-out resources until fence/device state resolves**; dual-adapter-removal
   response; classification discipline Device vs Transient (A5).
7. §9: add OS build + WDDM + HAGS state to the fingerprint; specify silent background
   recalibration or prior-widening instead of hard invalidation.
8. §6: PT row conditioned on VRAM census + ReSTIR result; SFR row → "Conditional";
   FG row split by SDK openness (A7).
9. §32: add display-attach, PCIe generation, ReBAR as matrix axes.
10. §36/§39: numeric G2 image thresholds + pre-registered scene manifest; objective G3
    oscillation bounds; G5 field-telemetry criterion; four new kill criteria; **G2
    verdict split into technical / workload / commercial tracks**, with the studio-LOI
    kill scoped to the commercial track and market claims held as sourced-evidence
    hypotheses (A6).
11. §16/§22: objective declared design-time rubric; exposure budget (K frames) written
    into §18; bandit note (pull duration ≥ tail window, switching costs).
12. §31: telemetry fingerprint salting; crash-bundle stripping; service privilege/update
    hardening.

## D. What survived unscathed

Worth stating, because it is most of the document: the render-graph contract (§10), the
resource-ownership model (§11), the data-path steps (§12), the D3D12 mechanism selection
(§13), cross-adapter-heaps-as-interchange-only, the process model (§8), adapter-identity
rules (§9), the "utilization is not the objective" stance, cache-GPU "Reject", AFR
exclusion, the virtual-driver firewall (§30), the anti-cheat posture (§31), benchmark
methodology (§35), and the existence and honesty of kill criteria (§39). The blueprint's
failure modes are almost all *unquantified consequences of things it already knows*, not
wrong instincts.

## E. Traceability

Every A-finding lands in a Phase 0 instrument: A1/A2 → item 7 simulations + spec fix;
A3 → item 3 correlation + item 4/5 functional matrix; A4 → item 4 composed-route
benchmarks; A5 → G1.6 drill; A6 → market evidence pack (item 10 addendum); A7 → items
7/8/9 as re-scoped. G2's decision rule kept its thresholds but was made statistically
enforceable in v0.3: LCB95(median gain) ≥ 15–20% and UCB95(Δp99) ≤ 0 under block
bootstrap, zero observed correctness errors with the binomial bound reported, a 6–8 h
soak of the winning plan, and a three-part cost-model criterion (MAPE ≤ 20%,
underprediction-p95 bound, zero false admits) — on ≥2 serviceable heterogeneous
configurations, with LAB-C judged separately on correct rejection. Plus, per A6, at
least one market-evidence line the program has never had.
