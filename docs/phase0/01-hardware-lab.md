# Item 2 — Windows 11 Hardware Laboratory Definition

All gate evidence originates here. macOS hosts planning only (see program overview).
Blueprint topology classes H1–H6 (§32) map onto four physical benches; H1 and H6 are
protocols on existing benches, not extra hardware.

## Benches

| Bench | Blueprint class | Configuration | Purpose |
|-------|-----------------|---------------|---------|
| LAB-A | H2 (primary target), H6 protocol | CPU-attached ×8/×8 bifurcation board (PCIe 5.0 ×16 → ×8/×8), faster + slower same-vendor pair, e.g. RTX 5070 + RTX 4060 Ti 16 GB. [E6] The slots may expose Gen5 ×8 electrically, but the 4060 Ti still negotiates Gen4 ×8 — record each leg's **negotiated** width/generation separately, never the slot's capability | Heterogeneous capability and throughput; sustained-load stability |
| LAB-B | H4 | CPU with capable iGPU + one dGPU (e.g. Ryzen 8000G-class or Core Ultra + mid dGPU) | Low-power auxiliary passes; hybrid-laptop proxy |
| LAB-C | H5 (adverse consumer) | Primary in CPU ×16; secondary in **chipset-attached ×4** slot | Automatic-rejection logic; worst-case consumer topology |
| LAB-D | H3 (stretch) | Cross-vendor pair (NVIDIA + AMD) on ×8/×8 | **D3D12 cross-vendor substrate**; Vulkan compatibility is an optional post-G2 research purpose |
| LAB-A′ | H1 protocol | Second identical primary-model card swapped into LAB-A | Upper-bound and regression baseline |

Minimum viable lab for the go/no-go (v0.3 rule): **LAB-A plus one more serviceable
heterogeneous bench** (LAB-B, LAB-D, or a second LAB-A-class variant) for the two-config
gain requirement, **plus LAB-C** — which is evaluated separately for correct rejection
and never contributes to the gain requirement.

## Platform requirements

- **Motherboard**: documented block diagram; must state which slots are CPU-attached vs
  chipset; ×8/×8 bifurcation for LAB-A/D. Record BIOS version and lock it.
- **PSU/thermal**: ≥1000 W (dual dGPU benches); case airflow able to hold both GPUs at
  sustained load without throttle in ≤25 °C ambient; fixed fan curves.
- **Display**: 4K 144 Hz VRR panel on the primary adapter, plus a 1080p60 fixed-refresh
  panel for control experiments. Present-path experiments run on the **local console** —
  never via RDP/streaming, which replaces the present path.
- **Storage**: NVMe on CPU lanes for LAB-A/B/D; on LAB-C deliberately place an NVMe on the
  chipset to create realistic chipset-uplink contention (Intel DMI / AMD chipset link,
  per platform) for the contended benchmark condition.

## Slot/link verification procedure (per bench, recorded in the lab manifest)

1. Physical: photograph slot population; note riser usage (none allowed).
2. Reported: `nvidia-smi -q | grep -A4 "GPU Link"` / AMD ADLX / GPU-Z — current and max
   link width and generation for each GPU, at idle and under load (link may downtrain).
3. Attach point: verify CPU vs chipset attachment against the board block diagram and the
   device tree (SetupAPI parent-bridge chain); corroborate with measured small-transfer
   latency (chipset path shows the extra hop; see 03-transfer-benchmarks).
4. Re-verify after any physical change; the topology-probe manifest (item 3) is regenerated
   and its hash recorded with every result set.

## Software control

| Layer | Policy |
|-------|--------|
| OS | Windows 11, one pinned build per program cycle (e.g. 24H2 + fixed CU). Updates paused during measurement windows; build recorded in every run manifest. |
| GPU drivers | Pinned matrix: one NVIDIA Game Ready + one NVIDIA Studio, one AMD Adrenalin, one Intel driver as applicable. Any driver change ⇒ recalibration (blueprint §9 invalidation rule). |
| Graphics runtime | Pinned DirectX Agility SDK + DXC versions; pinned Vulkan SDK; all recorded in the driver fingerprint. |
| System state | Recorded per run: HAGS on/off, Resizable BAR, VBS/HVCI state, power plan, Game Mode, overlays disabled (GeForce/Adrenalin/Xbox), Defender exclusions for the workload directory. |
| Background | Windows Update paused, no RGB/vendor utilities, no cloud sync agents during runs. |

## Instrumentation inventory

- **Capture/profiling**: PIX on Windows, GPUView/WPR (ETW), Nsight Systems + Nsight
  Graphics, RenderDoc, Radeon GPU Profiler + Radeon Memory Visualizer (LAB-D).
- **Present/latency**: PresentMon 2.x (service mode) on every run; optional hardware
  input-to-photon rig (LDAT-class or photodiode + microcontroller) on LAB-A.
- **Power**: per-GPU rail telemetry via NVML/ADLX at ≥10 Hz; wall power via a logging
  meter/smart plug (≥1 Hz) per bench; both streams timestamped for correlation.
- **Thermal**: HWiNFO64 logging (GPU edge/hotspot/memory, CPU, VRM) with fixed polling.
- **Ambient**: room temperature logged; runs annotated when ambient departs 25 ± 3 °C.

## Operating discipline

- Remote development: SSH/remote build agents are fine for compiles; **measurement runs
  execute from the local console** with the machine otherwise idle.
- Every run emits a run manifest (see 06-measurement-accounting) referencing the bench ID,
  topology-probe hash, driver fingerprint, and instrument versions.
- Benches are single-purpose during measurement windows; no interactive use.
- A dead-simple sanity workload (fixed spinning-cube + copy loop) runs before each session;
  results outside its historical band invalidate the session (catches silent downtraining,
  thermal faults, driver resets).
