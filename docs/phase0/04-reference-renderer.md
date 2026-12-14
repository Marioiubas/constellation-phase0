# Item 6 — Deterministic Single-GPU Reference Renderer

The controlled instrument every experiment compares against. It must be boring: no engine,
no abstraction ambitions, one D3D12 renderer whose every run is replayable and hashable.
This is the G0 evidence generator (blueprint §36) and the primary-only baseline for G2.

## Renderer modes

| Mode | Purpose | Phase |
|------|---------|-------|
| PT — compute path tracer with per-pixel accumulation | Sample-parallel experiment substrate (EXP-RT) | Required |
| HY — raster G-buffer + optional DXR ray pass + post chain | Split-frame experiment substrate (EXP-SFR) | Required |
| Both share: scene loader (glTF), camera scripting, instrumentation, output pipeline | | |

## Determinism contract

- **Frame-indexed, never wall-clock.** Camera paths, animation, and any dynamic state are
  functions of the frame index at a fixed simulated timestep. Rendering frame N twice must
  consume identical inputs.
- **Counter-based RNG** (Philox or PCG keyed by `(pixel, frame, sample_index)`) — no state
  carried between invocations, no atomics-order dependence in accumulation: each pixel
  accumulates locally in a deterministic loop order. [E6] Accumulation buffers are FP32
  (or compensated-sum); a quantized format (e.g. RGBA16F) may carry a *mean* + count for
  transfer only after an explicit error-bound test against the FP32 reference.
- **Determinism tiers** (blueprint §10 `determinism` made concrete):
  - T0 *bitwise*: same adapter + driver ⇒ identical accumulation-buffer hash at frame N.
    CI-enforced on every lab bench.
  - T1 *epsilon*: across adapters/vendors ⇒ per-channel tolerance (documented per scene,
    e.g. ≤ 2 ULP in accumulation space) — float contraction, FMA usage, and RT traversal
    order differ across architectures; the renderer minimizes but cannot eliminate this.
  - Any pass that cannot meet at least T1 must be declared `externally_stateful` and is
    ineligible for offload experiments.
- Run manifest records: scene hash, camera-script hash, seeds, resolution, sample counts,
  compiler (DXC) version, shader hashes, all pinned runtime versions.

## Scenes (minimum three)

1. **Static architectural** (Sponza-class, high texture load) — GPU-bound at 4K; the
   clean measurement scene.
2. **Dynamic objects** (animated instances, moving light) — exercises TLAS refit/rebuild
   and temporal effects; the hard scene for both experiments.
3. **Synthetic dial-a-load** — procedurally scalable cost (instance count, bounce count,
   ALU loops) to position workloads precisely at GPU-bound operating points and to sweep
   the offload-benefit curve.

## Instrumentation (all built-in, on by default)

- Per-pass GPU timestamps (begin/end), pipeline statistics, per-pass resident-bytes
  estimate; frame-indexed ETW markers matching the blueprint's stable-profiling-markers
  rule (§43).
- PresentMon-compatible present path; headless mode renders N frames off-screen and skips
  present for pure-throughput measurement.
- Output pipeline: EXR (accumulation) + PNG (tonemapped) + SHA-256 per frame; timing JSON
  per run keyed by run-manifest hash.
- Replay CLI: `refrender --scene s --camera c --frames 0..N --headless --out dir`
  produces bit-identical artifacts on the same bench (T0), enforced in CI.

## Explicit non-goals

No engine integration, no scheduler, no cross-adapter code in this deliverable (the
experiments in item 7/8 add the second adapter *on top of* this codebase), no
upscalers/frame generation, no UI beyond a debug overlay that can be disabled for
measurement runs.

## Exit condition (G0)

Deterministic replay proven (T0 hashes stable across 3 sessions), timestamps validated
against PIX captures within ±2%, present metrics clean, debug layer and GPU-based
validation silent, on every lab bench.
