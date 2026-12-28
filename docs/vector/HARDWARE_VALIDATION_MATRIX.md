# Hardware validation matrix (draft v1)

Status: **living record.** Every cell cites its evidence or says it has none. A cell moves up a
level only when that level's evidence exists in this repository. Evidence classes are those of
`VECTOR_COMPUTE_PROTOCOL.md` §6.

## 1. Levels
| Level | Name | Requires |
|---|---|---|
| L0 | Implemented | Builds for its target; reports `Unavailable` cleanly where the API is absent |
| L1 | Toolchain-compiled | Its kernels compiled by the real vendor toolchain or driver (NVRTC, hiprtc, DXC/FXC, a Vulkan driver's SPIR-V consumer, the Level Zero driver) |
| L2 | First light | Every portable op executed on the real device and matched `core::reference` within `reference::tolerance`; async submit/wait contract tests pass |
| L3 | Runtime-integrated | Heterogeneous runs, memory reuse and injected-fault recovery through the runtime on that device (A3/A5/A6-shaped tests) |
| L4 | Characterized | Protocol-compliant calibration (cold and warm), transfer curves both directions, VC0 met on that machine |

L4 is the minimum for a backend to be called "supported" in any external material.

## 2. Backend × hardware
Hardware that exists:
- the **M4**: Apple M4, 10-core GPU, 16 GB unified memory;
- the **PC**: i5-9600K with a GTX 1080, last-known configuration, unverified
  (`X3_X5_WINDOWS_RUNBOOK.md`).

| Backend | Hardware | Level | Evidence | Next step |
|---|---|---|---|---|
| CPU | M4 (4P + 6E) | **L3** (L4 partial) | STATUS A1–A6; calibration passes 1–6; estimator study; exports | VC0: an export pair inside the idle rule (`idle_pair_m4/` broke it); C1-R1 |
| Metal | M4 GPU | **L3** (L4 partial) | STATUS A2, A3, A5, A6; same calibration evidence | Same |
| CPU | PC (i5-9600K) | L0 | Cross-target `cargo check` (A9) | X3 runs the workspace tests on the PC |
| CUDA | PC (GTX 1080, sm_61) | **L0** | `ops.cu` passes clang's CUDA front end only (`compile-only`) | **X3**: `cargo test -p constellation-cuda --test hardware -- --ignored --nocapture` |
| D3D12 | PC (GTX 1080) | L0 | Type-checked for `x86_64-pc-windows-msvc`; never ran on a GPU (software adapter only, next row) | `cargo test -p constellation-d3d12 -- --ignored` on the PC. Not part of X3–X5; needs the owner's go-ahead |
| D3D12 (WARP) | PC (software adapter) | L0 | None on the PC. On a GitHub Windows runner the HLSL compiled and every op matched the reference (CI run 51381658618, `b6a04a3`, 2026-12-23); level unchanged because the raw output is not committed (§5) | `CST_D3D12_WARP=1`. Gives L1/L2 for the HLSL only, not for any GPU |
| Vulkan | PC (GTX 1080) | L0 (kernels: `semantic-proxy`) | WGSL kernels run on M4 via naga→MSL (`wgsl_on_metal`); the Vulkan API path ran only on the software driver lavapipe (CI run 51381658618, `b6a04a3`, 2026-12-23), never on a GPU driver. Open BAR-heap issue | `cargo test -p constellation-vulkan -- --ignored` on the PC, **only if a Vulkan loader is already installed** (no installs without the owner) |
| Level Zero | PC iGPU (UHD 630), if enabled | L0 | SPIR-V checked structurally only; **no execution evidence of any kind** | Unknown whether the iGPU is enabled or has a Level Zero driver. Record it in the fingerprint; do not enable it in BIOS |
| HIP | none | L0 | `ops.hip` passes clang's HIP front end only | **Not testable.** No AMD GPU exists. Would need procurement (not authorized) |
| Vulkan | M4 | not applicable | No native Vulkan driver. MoltenVK would be a translation layer, not driver validation | None |

## 3. Device combinations (heterogeneous)
| Combination | Machine | Memory model | Level | Evidence |
|---|---|---|---|---|
| CPU + Metal | M4 | Unified | L3 | A3, pass 6, X1 pilot |
| CPU + 1 virtual CPU (throttled) | M4 | Shared host | L3 (`virtual`) | A3, A4. Not physical evidence |
| CPU + CUDA | PC | Discrete over PCIe | none | X5 |
| CUDA + D3D12/Vulkan on the same GPU | PC | Same device, different APIs | none | Not planned. Two APIs on one GPU are not two devices; topology de-duplication by `physical_id` is meant to catch this |
| Two discrete GPUs | none | Discrete, peer or host-staged | none | **No such machine.** Needed for scaling stage 3 and for G1/G2. Procurement not authorized |
| M4 + PC through ComputeMesh | two machines | Network | none | X6. Job-level only. Constellation does not place across machines |

## 4. Workload classes
| Class | Op coverage today | Validated on | Notes |
|---|---|---|---|
| Portable elementwise (add, mul, scale, saxpy, relu, copy, fill) | Full, f32 | M4 CPU, M4 Metal | Launch overhead dominates small sizes. High MAPE on Metal for small ops (STATUS §4) |
| Reductions (reduce_sum, softmax_rows) | Full, f32 | M4 CPU, M4 Metal | Per-accumulation-class tolerances (STATUS §4) |
| matmul | f32, portable kernel | M4 CPU, M4 Metal | No vendor library yet (roadmap v0.5) |
| LLM inference (llama.cpp, not Constellation kernels) | n/a | M4 | X1 pilot, LLM baseline. Constellation only arranged the requests; it did not execute the model |
| NeuralSurgeon workloads | Coverage unmeasured on real profiles | M4 (A8: one op offload path) | The coverage report format exists (`interfaces/`); the example profile is synthetic |
| FP16/BF16, INT8/INT4, attention, norms | none | none | Roadmap v0.5, held |

## 5. Rules for updating this matrix
- A level change needs a commit containing the evidence (raw output, run record) and an update
  to this file in the same commit.
- A regression lowers the level in the same way; the old evidence stays in place.
- `compile-only`, `semantic-proxy`, `virtual` and `injected-fault` evidence never raises a
  hardware cell above L1, except that L3's fault-recovery part may use `injected-fault` evidence
  on top of a physical L2.
- No cell is filled from a specification sheet, an advertised figure or another project's
  benchmark.
