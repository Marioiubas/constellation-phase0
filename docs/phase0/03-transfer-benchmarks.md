# Items 4 & 5 — Cross-Adapter Transfer and Synchronization Benchmarks

Calibration, not competition: these benchmarks produce the measured curves that the cost
model, plan filters, and go/no-go arithmetic consume. Per normative correction **N2
(v0.3)**: cross-adapter placement is contractually system-memory/L0 and is *confirmed*,
not discovered; the benchmark's job is to measure everything the contract does not fix —
the actual producer-to-consumer route, effective bandwidth, latency, copy count, DRAM
traffic, and layout-conversion cost per adapter pair.

## Link-budget reference table (normative correction N1)

Raw = lane rate × width after 128b/130b encoding. Effective assumes 85–90% payload
efficiency for large DMA (TLP headers, flow control, completions).

| Link | Raw one-way | Effective (est.) | 15.93 GB/s payload (§34) fits? |
|------|------------|------------------|-------------------------------|
| PCIe 3.0 ×8 | 7.88 GB/s | ~6.7–7.1 GB/s | No — >2× over budget |
| PCIe 4.0 ×8 | 15.75 GB/s | ~13.4–14.2 GB/s | **No** — payload alone exceeds effective rate |
| PCIe 5.0 ×8 | 31.51 GB/s | ~26.8–28.4 GB/s | Yes — ~45% headroom |
| PCIe 4.0 ×4 (CPU) | 7.88 GB/s | ~6.7–7.1 GB/s | No |
| PCIe 4.0 ×4 (chipset) | 7.88 GB/s nominal | shares the chipset's CPU uplink with NVMe/USB/LAN (platform-specific: Intel DMI 4.0 ×8 on Z-series / ×4 on B-series; AMD Promontory Gen4 ×4) plus one hop of added latency | No, and latency-degraded |

Consequences: full-resolution temporal pipelines are PCIe 5.0 ×8-only at best; every plan
must be budgeted against the **measured** curve for its pair, and LAB-C exists to prove
the runtime *rejects* plans on chipset ×4 topologies.

## Item 4 — copy benchmarks

### Dimensions

| Axis | Values |
|------|--------|
| Payload size | 4 KB → 512 MB, power-of-2 ladder |
| Resource class | Buffer; Texture2D RGBA8, RGB10A2, RGBA16F, RG16F; depth surrogate (R32F) |
| Route | R1: producer writes cross-adapter heap directly, consumer reads in place · R2: local→cross-adapter copy, then cross→local copy (double hop) · R3: CPU-staged upload/readback baseline · R4: `cudaMemcpyPeerAsync` where available · R5: Vulkan external-memory import path (**post-G2 research spike only** — board ruling v0.2, Phase 0 is D3D12-only) |
| Direction | A→B and B→A (never assume symmetry) |
| Executing side | Producer-push vs consumer-pull (PCIe read and write rates differ; cache-exclusion rules make the same copy cost differently per side) |
| Queue | Dedicated copy queue vs direct queue (iGPU blit engines are often slower than their 3D queue — engine choice is a measured dimension) |
| Condition | Idle · GPU-contended (both adapters running calibrated ALU+raster load) · Link-contended (concurrent bidirectional copies; on LAB-C add NVMe traffic behind the chipset) · DRAM-contended (CPU memory-bandwidth antagonist running — the two-hop path costs system DRAM twice) · Streaming-contended (2 GB/s upload-heap traffic emulating title asset streaming) |
| System state | HAGS on/off · Resizable BAR on/off · display attached to primary vs secondary adapter — each recorded and swept at least once per pair (review findings: all three are hypothesized outcome-deciding axes) |

### Method

- GPU timestamp pairs around each copy plus fence-bracketed CPU wall time (QPC).
- ≥1000 repetitions for payloads <1 MB, ≥100 for larger; warm-up iterations discarded;
  condition order randomized; interleaved A/B blocks to expose drift.
- Effective GB/s = payload bytes / GPU-timed duration. Report median, p95, p99, IQR.
- **Route measurement per N2 (v0.3, [E3])**: L0 placement is established by the
  Microsoft contract, not by an API query — record creation flags,
  `ID3D12Resource::GetHeapProperties`, and the heap/resource descriptions as run
  **metadata**. Do not use `GetCustomHeapProperties` as confirmation: Microsoft
  explicitly warns it may suggest a different pool than where cross-adapter heaps
  actually live. Then, for each pair, compare R1 vs R2 vs R3 curves to establish the
  actual producer-to-consumer route and its costs — per-side read and write bandwidth
  into the cross-adapter heap, copy count, DRAM traffic, and whether layouts force
  row-major and what the conversion costs.
- **Composed two-hop metric** (adversarial-review A4): for each pair, the end-to-end
  producer-VRAM → cross-adapter heap → consumer-VRAM chain measured as one unit (GPU
  timestamps on both legs + fence propagation between them), with per-link PCIe RX/TX
  counters and DRAM bandwidth counters recorded. This — not the single-leg curve — is
  the admission-model input; the derate constant `k` in `payload <= k × encoded_rate`
  is fitted per topology from the contended variants.
- Diagnostic prior, not a gate [E4]: for a large-buffer, optimal, uncontended,
  single-leg DMA route, effective bandwidth is *expected* at 60–95% of the link's raw
  rate, and a result under 40% warrants investigation as a possible wrong route or
  driver problem. But a valid cross-adapter texture path, PCIe-read (pull) path, chipset
  route, R1 in-place consumption, or layout-conversion path may legitimately fall below
  40% — poor performance is evidence to record and annotate, never a reason to discard
  the run.

### Interop handle-type matrix (adversarial-review A3 — **post-G2 research spike**)

Board ruling v0.2: G1/G2 run **entirely on D3D12**. During Phase 0, Vulkan participation
is limited to the topology probe recording external-handle capability bits
(informational). This matrix runs as a research spike only after D3D12 passes G2 —
because the Vulkan spec forbids cross-GPU import of every Win32 handle type (deviceUUID
must match), and both candidate workarounds are unproven: the D3D12 cross-adapter-heap
bridge may be rejected on allocation-identity rules, and `VK_EXT_external_memory_host`
is host staging, not high-performance GPU sharing. For each lab pair, each direction,
run a **functional round-trip with checksum** — capability queries do not attest
cross-driver validity — over:
`{OPAQUE_WIN32, D3D11_TEXTURE, D3D12_HEAP, D3D12_RESOURCE, HOST_ALLOCATION}` ×
`{linear RGBA8, BC7, D32}`, plus the D3D12 cross-adapter heap → per-adapter Vulkan
import bridge and the D3D12 shared fence → `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE`
timeline import chain. Expected: pure Vulkan cross-GPU imports fail;
`VK_EXT_external_memory_host` and the D3D12 bridge are the candidate survivors. Whichever
paths pass, per vendor pair and driver set, **become the Vulkan backend architecture**;
record clean-error vs corruption vs TDR behavior for every failure. One deliberate
dedicated-allocation violation per driver characterizes error behavior.

### Output

`transfer_curves.json` keyed by `(pair, route, class, direction, queue, condition)` →
latency curve + effective-GB/s curve + variance, referencing the topology-manifest hash.
This file **is** the §19 transfer cost model input, and the §34 payload table is re-derived
against measured numbers.

## Item 5 — fence/semaphore latency distributions

### What is measured

1. **D3D12 shared fence, GPU→GPU**: producer `Signal` on adapter A; waiting queue on
   adapter B with a pre-recorded `Wait`; measure signal-to-first-consumer-instruction via
   timestamp pairs on both GPUs.
2. **CPU observation path**: `SetEventOnCompletion` latency for the same signals.
3. **Vulkan** (post-G2 research spike, with the interop matrix): D3D12 shared fence
   imported as a `D3D12_FENCE` timeline semaphore, equivalent of (1).
4. Each under idle and contended conditions from item 4's matrix.

### Clock-domain discipline

Cross-GPU timestamps are in different domains [E5]. `GetClockCalibration` samples the
GPU and CPU counters simultaneously but guarantees no particular drift rate, so no fixed
"< 1 μs/min" threshold is valid. Instead: calibrate on both adapters **before and after
every measurement block**, interpolate timestamp conversion between the two calibration
points, report the calibration residuals with the block, and **reject the block when the
timing uncertainty exceeds a chosen fraction of the measured handoff latency** (fraction
pre-registered per test, e.g. 5%). All cross-device deltas computed through QPC.

### Output and use

Full distributions (median, p95, p99, p99.9 — the tail is the frame-pacing killer), as
empirical conditional quantiles per §19. This is the `T_critical_sync` term in the §17
lower bound and directly bounds how small an offloaded pass can be before sync cost eats
the saving: a pass saving less than the measured **p99 of the joint end-to-end handoff
distribution** (transfer + sync measured together as one chain) never leaves the primary.
Summing marginal p99s is a conservative screen, but it is not the p99 of the sum — the
admission threshold uses the joint distribution.

## Exit condition (feeds G1)

The **D3D12** bidirectional copy/fence matrix is complete for every lab pair with zero
hazards (validation layers clean, no device removals), route identification is
unambiguous, and curves are reproducible across two sessions on different days within
±10% at the median. Vulkan capability bits are recorded but carry no gate weight.
