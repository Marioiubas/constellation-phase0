# Implementation Errata v0.3.1 — 18 Aug 2026

The v0.3 architecture freeze stands. These six mechanical corrections (plus one rename)
are implementation errata, not a design cycle. Each affected passage is patched in place
and tagged `[E#]`; this file is the authoritative change record.

| # | Erratum | Files patched |
|---|---------|---------------|
| E1 | **Unambiguous G2 threshold.** "≥ 15–20%" is not executable. GO threshold: `LCB95(median gain) ≥ 15%`; the "strong GO" designation applies at ≥ 20%. | [00-program-overview.md](00-program-overview.md) (07-go-no-go already carried the correct form) |
| E2 | **SFR optimization equation.** Composite runs after the join and is not charged to the secondary side: `b* = argmin_b [ max(T_P(b), T_S(b) + T_xfer(b)) + T_composite(b) + T_serial ]`, with UI, final post-processing, frame generation, and presentation in `T_serial` entirely on the primary. The §20 completion-time equality survives only as the initial seeding heuristic. | [05-experiments.md](05-experiments.md) |
| E3 | **L0 is confirmed by contract, not by `GetCustomHeapProperties`.** Record creation flags, `ID3D12Resource::GetHeapProperties`, and heap/resource descriptions as metadata. Microsoft explicitly warns `GetCustomHeapProperties` may suggest a different pool than where cross-adapter heaps live. | [03-transfer-benchmarks.md](03-transfer-benchmarks.md) |
| E4 | **60–95% bandwidth check is a diagnostic prior, not a gate.** It is defensible only for large-buffer, optimal, uncontended, single-leg DMA. Cross-adapter texture, PCIe-read (pull), chipset, R1 in-place, and layout-conversion paths may legitimately fall below 40%. Poor performance is evidence to record — never a reason to discard the run. | [03-transfer-benchmarks.md](03-transfer-benchmarks.md) |
| E5 | **No fixed clock-drift threshold.** `GetClockCalibration` samples GPU and CPU counters simultaneously but guarantees no drift rate. Calibrate before and after every measurement block, interpolate between calibration points, report residuals, and reject a block when timing uncertainty exceeds a pre-registered fraction of the measured handoff latency. | [03-transfer-benchmarks.md](03-transfer-benchmarks.md) |
| E6 | **Two hardware/data-format details.** (a) LAB-A slots may be Gen5 ×8 electrically, but the RTX 4060 Ti negotiates Gen4 ×8 — record each leg's *negotiated* width/generation separately. (b) Never store an accumulated radiance *sum* in RGBA16F without a proven range/precision bound — prefer RGBA16F mean + count, compensated/FP32 accumulation, or an explicit error-bound test. | [01-hardware-lab.md](01-hardware-lab.md), [05-experiments.md](05-experiments.md), [04-reference-renderer.md](04-reference-renderer.md) |
| — | **LAB-D purpose renamed** to "D3D12 cross-vendor substrate"; Vulkan compatibility is an optional post-G2 research purpose. | [01-hardware-lab.md](01-hardware-lab.md) |

With these recorded, v0.3 remains frozen and implementation begins with the
decline-logic simulator ([05-experiments.md](05-experiments.md), zero-hardware item).
