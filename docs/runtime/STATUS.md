# Constellation runtime: status (v0.1)

> **Scope frozen at v0.1 (owner decision, 2026-12-20).** This runtime is the compute track's
> research harness (see `docs/vector/RESEARCH_TRACKS.md`). No new runtime features until the
> current evidence has been independently reviewed. Measurement tools, diagnostics and fixes
> found by measurement remain in scope, each in its own commit. Nothing here counts toward
> graphics gates G1/G2.

Last full run: 2026-12-25 on the development Mac (Apple M4, macOS 26.5.2,
Rust 1.100.1), on a fresh clone of `0a79ab6` with no uncommitted changes.
Workspace tests: 253 passed, 0 failed, 8 ignored. `scripts/check_all.sh`
itself **exited 1** in A8, because a fresh `.venv` lacks `torch` and `pyarrow`;
the remaining steps passed once both were installed, and the script now
installs them. With that fix (`57825a7`) it exited 0. Results and logs: `results_runtime/check_runs/README.md`.
Counts in section 2 with a date are from that date. No NVIDIA, AMD or Intel
GPU was available, and no CUDA, ROCm, Level Zero or Vulkan loader. CI runs the
tests on hosted Linux, Windows and macOS machines.

**Honesty rule.** A backend is "hardware-validated" only when a test
executed it on real hardware here. Everything else is "implemented, not
hardware-validated": it compiles (natively or via `cargo check` for a cross
target), and on this Mac it reports `Unavailable` at runtime without
panicking.

## 1. Per-backend status

| Backend | Crate | Kernels | Hardware-validated here | Implemented only (not hardware-validated) |
|---|---|---|---|---|
| Metal (Apple) | `constellation-metal` | MSL in `src/msl.rs`, compiled at runtime (`newLibraryWithSource`) | **Yes, on the Apple M4 GPU.** Every op of the portable set (fill, copy, add, mul, scale, saxpy, relu, matmul, reduce_sum, softmax_rows) matches `core::reference` within `reference::tolerance` (`tests/metal_ops.rs`); async submit/wait/deadline contract (`tests/metal_contract.rs`); heterogeneous runs, fault recovery and memory reuse through the runtime (`crates/constellation-integration`); CLI demo; C ABI; Python | A real Metal GPU fault (command buffer ending in `MTLCommandBufferStatusError`) has never occurred; the fault path is exercised only through `FaultyDevice` wrapping the real Metal device. The off-macOS `Unavailable` test was compiled (clippy) for Linux/Windows but not executed there |
| CPU (host) + throttled virtual CPUs | `constellation-cpu` | Rust loops, `std::thread::scope` | **Yes, on the M4 CPU.** Every op vs reference; virtual slowdown/latency devices; cross-device chain | Windows/Linux host-info paths only cross-checked. `peak_gflops_hint` / bandwidth hints are seed guesses until calibration replaces them |
| Portable WGSL kernel source (used by Vulkan only) | `constellation-core/shaders/ops.wgsl` | WGSL | **Kernel semantics only:** all 10 WGSL kernels translated by naga to MSL and executed on the M4 GPU match the reference, plus the all `-FLT_MAX` softmax row edge case (`cargo test -p constellation-vulkan --features metal-check --test wgsl_on_metal`) | This does NOT validate the Vulkan API path, and says nothing about the Level Zero kernels, which are separate hand-emitted OpenCL SPIR-V (`rspirv`) and have NO execution-based validation at all, only structural checks |
| Vulkan | `constellation-vulkan` | WGSL -> SPIR-V 1.0 via naga (`core::shaders::wgsl_to_spirv`; 1.0 so Vulkan 1.0 instances/devices can consume it) | Probe reports `Unavailable` (no loader); every op compiles to SPIR-V 1.0 and passes naga validation | Never run on a GPU driver. On the software driver lavapipe, CI ran every op against the reference and the demo graph (CI run 51381658618, `b6a04a3`, 2026-12-23): that exercises the API path, not a real GPU or its driver. Hardware test: `cargo test -p constellation-vulkan -- --ignored` on a machine with a Vulkan driver |
| Level Zero (Intel) | `constellation-level-zero` | OpenCL-kernel SPIR-V generated with `rspirv` (`kernels/ops.cl` is the reference source) | Probe reports `Unavailable` (no `ze_loader`); SPIR-V checked structurally (magic, Kernel capability, no Shader capability, entry points) | No Level Zero driver has consumed the SPIR-V. Hardware test: `cargo test -p constellation-level-zero -- --ignored` on an Intel GPU |
| CUDA (NVIDIA) | `constellation-cuda` | `kernels/ops.cu`, NVRTC -> PTX -> `cuModuleLoadData` | Probe reports `Unavailable` (`libcuda: no loadable library`); `ops.cu` passes clang's CUDA front end (`-fsyntax-only -Werror`, test-only prelude); launch geometry / ticket-table unit tests | NVRTC never compiled the source, no PTX generated, nothing ran on an NVIDIA GPU. Hardware test: `cargo test -p constellation-cuda --test hardware -- --ignored --nocapture` |
| HIP (AMD) | `constellation-hip` | `kernels/ops.hip`, hiprtc -> code object -> `hipModuleLoadData` | Probe reports `Unavailable`; `ops.hip` passes clang's HIP/AMDGPU front end (`-cc1 -triple amdgcn-amd-amdhsa -fsyntax-only`) | hiprtc never compiled it, nothing ran on an AMD GPU. `compute_capability` is reported as HIP major.minor, not a gfx name. Hardware test: `cargo test -p constellation-hip --test hardware -- --ignored --nocapture` |
| D3D12 (Windows) | `constellation-d3d12` | HLSL in `src/hlsl.rs`, compiled at runtime | Probe reports `Unavailable` off Windows; 11 portable tests (entry points, registers, grid-stride coverage, launch-bounds validation, software-adapter and PCI-address checks) | Never run on a GPU. On the software renderer (WARP), CI compiled the HLSL with `D3DCompile`, ran every op against the reference, the submission test and the demo graph (CI run 51381658618, `b6a04a3`, 2026-12-23). Barrier-containing loops take trip counts from cbuffer values only (masked with `live`), to avoid FXC X3663. Hardware test: `cargo test -p constellation-d3d12 -- --ignored` on Windows (`CST_D3D12_WARP=1` for WARP; fails, never skips, without an adapter) |

## 2. Acceptance criteria and evidence

| Id | Status | Evidence (command) |
|---|---|---|
| A1 | Pass | `cargo build --workspace`, `cargo test --workspace` (2026-12-14, five consecutive full runs with `--no-fail-fast`, three on Rust 1.90 and two on 1.100.1: each 200 passed, 0 failed, 8 ignored at the time; round 4 (one run, after adding 3 tests): 203 passed, 0 failed, 8 ignored = the hardware tests for CUDA x3, HIP x3, Level Zero x1, Vulkan x1), `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check`: all exit 0. The round-1 flake (result.json f64 round trip) is fixed: `serde_json` uses `float_roundtrip`; `cargo test -p constellation-computemesh --test task` passed 30 of 30 runs |
| A2 | Pass (M4 GPU) | `cargo test -p constellation-metal` (metal_ops 6, metal_contract 6, unit 4; every metal_ops launch also asserts a non-zero GPU time from GPUStartTime/GPUEndTime, so a completion without a committed command buffer fails). Tolerance: per-op `core::reference::tolerance` (compensated class: rtol/atol derived from f32 epsilon, reduction length and input magnitude; softmax relative with atol 1e-30) |
| A3 | Pass (M4 GPU + M4 CPU + one 3x-throttled virtual CPU) | `cargo test -p constellation-integration --test a3_heterogeneous`: after quick calibration, `ForceHeterogeneous` HEFT plan over Metal + CPU + one 3x-throttled virtual CPU uses >= 2 dissimilar devices (asserted: the Metal GPU and at least one CPU, host or virtual, both receive work), executes priced cross-device transfers, equals the reference and the single-device Metal run; a pinned variant runs work on all three devices. Core-level equivalents on reference devices: `constellation-core --test executor_hetero` |
| A4 | Pass | `cargo test -p constellation-integration --test a4_admission`: tiny transfer-dominated graph DECLINED (`BelowDelta`, `net_lcb <= delta`, single device) on Metal+CPU+virtual and on CPU+virtual; heavy two-branch matmul ADMITTED (`net_lcb > threshold`, heterogeneous plan) on two identical 2-thread CPU peers, result equals reference. The admitted case calibrates matmul at 128/192/256 with 6 repeats and only asserts on a calibration whose matmul held-out MAPE is <= 20% (it recalibrates a fresh runtime up to 4 times, and fails loudly if it never gets one). Heavy test: 20 of 20 isolated runs and 25 of 25 runs with 4 busy-loop processes passed. With 6 busy loops on the 10 cores, 2 of 15 runs failed on the calibration-quality gate, never on the admission assertion | Deterministic-model version: `constellation-core --test scheduler_admission` |
| A5 | Pass (fault injected around real devices) | `cargo test -p constellation-integration --test a5_faults`: `FaultyDevice` around the real Metal device (FailSubmission and Hang) and around a virtual CPU; quarantine by generation bump, in-flight tickets abandoned, nodes re-executed on the remaining devices, stale late results rejected (`stale_rejected >= 1`, `check_completion` returns `StaleGeneration`), sticky quarantine, `restore`. Also `constellation-core --test executor_faults`, `examples/c/fault.c` |
| A6 | Pass | `cargo test -p constellation-integration --test a6_memory`: 24-op chain on Metal peaks at 512 KiB vs 6.25 MiB naive; heterogeneous plan checked for no live aliasing and peak < naive; results equal reference. Property test over 200 random DAGs: `constellation-core --test memory_planner`; fence mutation check: `executor_hetero::a6_slowed_reader_slot_reuse_is_fenced` |
| A7 | Pass | `cargo test -p constellation-ffi --test c_abi` or `sh scripts/run_c_examples.sh`: `devices.c`, `smoke.c` (every op, forced-hetero / auto / single-device / allow-list / after calibrate, checked against a C reference), `fault.c` (inject hang and fail, recovery, stale rejection, restore) compiled with `clang -Wall -Wextra -Werror` against `include/constellation.h`, all exit 0 |
| A8 | Pass | `cd python && VIRTUAL_ENV=$PWD/../.venv ../.venv/bin/maturin develop --release`, then `.venv/bin/python -m pytest python/tests -q -rs` (31 passed, 1 skipped on 2026-12-14: the NeuralSurgeon offload test skips cleanly because `neuralsurgeon` is not installed in `.venv`). With `PYTHONPATH=$HOME/ns-bench/src` the real NeuralSurgeon path runs (2 passed, 1 skipped: the "unavailable" check). Experiment: `.venv/bin/python python/experiments/admission_sweep.py` |
| A9 | Pass (compile only) | `cargo check --workspace --all-targets --target x86_64-pc-windows-msvc` and `--target x86_64-unknown-linux-gnu`: exit 0 for every crate, including the PyO3 crate (`generate-import-lib`); `cargo clippy ... -D warnings` also clean for both targets. Runtime `Unavailable` reporting is tested on this Mac for CUDA, HIP, Level Zero, Vulkan and D3D12 |
| A10 | Pass (sources + front-end checks) | `crates/constellation-cuda/kernels/ops.cu` (NVRTC), `crates/constellation-hip/kernels/ops.hip` (hiprtc), `crates/constellation-core/shaders/ops.wgsl` -> SPIR-V via naga (Vulkan) and rspirv OpenCL SPIR-V (Level Zero), HLSL in `crates/constellation-d3d12/src/hlsl.rs` (runtime compile). See section 1 for what was and was not compiled by the real toolchains |
| A11 | Pass (no live cluster) | `cargo test -p constellation-computemesh -p constellation-cli` (advertise 9, task 5, cli 10). `constellation mesh-tags` maps topology to ComputeMesh worker tags per its `docs/integration-spec.md`; `constellation mesh-run GRAPH --inputs I --out out` (alias `cmesh-task`) is the task entry point and reads `CMESH_JOB`, `CMESH_TASK_INDEX`, `CMESH_ATTEMPT`, `CMESH_GPUS`; `constellation mesh-submit` prints the `cmesh submit` line. Never run under a real `cmesh worker` |
| A12 | Pass (M4) | `target/debug/constellation devices`, `constellation run --demo` (exit 3 on a reference mismatch), `constellation bench`. The demo's reference comparison is a smoke check against a heuristic propagated error bound (`demo::verify`, safety factor 4; on the M4 the softmax output bound is ~7.6e-2 against an observed error of ~1.3e-6), so it would not catch a small (e.g. 1e-3 relative) numerical defect; per-op accuracy is established by `metal_ops` and the other backend op suites, not by the demo |
| A13 | Pass | `shasum -a 256 -c scripts/phase0_digests.sha256` covers every frozen Phase 0 file (39: 20 under `docs/phase0`, `tools/observed_manifest.py`, 4 under `tools/probe`, 6 `src/*.py`, 4 `results/*.json`, 4 Phase 0 tests), all OK. `scripts/check_all.sh` also checks the 8 digests named in A13 inline, so they cannot drift with the digest file. `git diff --exit-code e17169a -- docs/phase0 tools src results tests` (against the Phase 0 commit, not `HEAD`) is empty |
| A14 | This file, `ARCHITECTURE.md`, `GRAPH_FORMAT.md`, root `README.md` | |

## 3. How to run every check

One script runs everything that can run on the Mac, stopping at the first
failure:

    sh scripts/check_all.sh

Individually:

    shasum -a 256 -c scripts/phase0_digests.sha256           # A13 (39 frozen files)
    git diff --exit-code e17169a -- docs/phase0 tools src results tests   # A13 (Phase 0 commit)
    cargo build --workspace                                   # A1
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets -- -D warnings
    cargo test --workspace                                    # A1-A7, A9 runtime, A11
    cargo test -p constellation-integration -- --nocapture    # A3-A6 on Metal+CPU, prints placements
    cargo test -p constellation-vulkan --features metal-check --test wgsl_on_metal
    cargo check --workspace --all-targets --target x86_64-pc-windows-msvc
    cargo check --workspace --all-targets --target x86_64-unknown-linux-gnu
    sh scripts/run_c_examples.sh                              # A7
    (cd python && VIRTUAL_ENV=$PWD/../.venv ../.venv/bin/maturin develop --release)
    .venv/bin/python -m pytest python/tests -q -rs            # A8
    .venv/bin/python python/experiments/admission_sweep.py
    target/debug/constellation devices                        # A12
    target/debug/constellation run --demo
    target/debug/constellation bench
    target/debug/constellation mesh-tags                      # A11
    target/debug/constellation export-demo --size 64
    CMESH_JOB=j1 CMESH_TASK_INDEX=0 CMESH_ATTEMPT=1 CMESH_GPUS=0 \
        target/debug/constellation mesh-run graph.json --inputs inputs.json --out out

On hardware this Mac lacks:

    cargo test -p constellation-cuda --test hardware -- --ignored --nocapture   # NVIDIA
    cargo test -p constellation-hip --test hardware -- --ignored --nocapture    # AMD ROCm
    cargo test -p constellation-level-zero -- --ignored                         # Intel L0
    cargo test -p constellation-vulkan -- --ignored                             # any Vulkan driver
    cargo test -p constellation-d3d12 -- --ignored                              # Windows (CST_D3D12_WARP=1 for WARP)

## 4. Known limitations and findings

* **Cost model accuracy is the weak point, and it is reported, not hidden.**
  Per-op MAPE on Metal is high for small elementwise ops (hundreds of
  percent in one `bench` run) because launch overhead dominates. In the
  admission sweep (`python/experiments/admission_sweep.py`), decisions
  disagreed with the measured margin in 2 of 5 sizes in one run (n=160
  admitted with predicted +0.66 ms, measured -0.79 ms; n=256 declined with
  measured +0.33 ms) and agreed 5 of 5 in another. On 2026-12-14 it agreed
  4 of 5: n=160 was again admitted (predicted +0.52 ms, measured -0.42 ms).
  n=160 is a recurring misprediction of the quick-calibrated model; it is
  reported by the experiment, not fixed. Quick calibration
  (matmul fitted at 16 and 64, extrapolated) is noisy under machine load: an
  admission test on the real CPU vs a 2-thread virtual CPU flipped between
  admitted and declined across runs, so the A4 "admitted" test uses two
  identical CPU peers and calibrates matmul up to the size it runs.
* Uncalibrated (seeded) costs carry std = mean, so the lower bound is
  negative and Auto mode declines every offload until `calibrate` runs.
  This is conservative by design.
* Scheduler simplifications: non-insertion HEFT; moves do not contend for
  links; uploads of one input to several devices are priced as
  `t_redundant` (no node duplication).
* Virtual CPU throttling sleeps after each launch; the real slowdown
  overshoots (a 4x device measured ~7x on tiny matmuls). Only relative
  ordering is guaranteed. Virtual devices share the host's cores with the
  real CPU device.
* Device timestamps: Metal reports command-buffer GPUStartTime/GPUEndTime; the CPU backend reports
  host-measured wall time as `device_time`.
* Deferred buffers of a quarantined device are freed only after all its
  abandoned tickets drain. Tickets still outstanding when a run returns are
  kept by the executor and retried at the next run and on `restore`; a
  truly hung GPU keeps its buffers (never freed under in-flight work).
  Tested with scripted devices in `constellation-core --test executor_safety`
  (OOM-failed completion not salvaged, fatal stop drains before freeing,
  outstanding work reclaimed on restore, calibration survives a hung
  device). Calibration records per-device failures in
  `CalibrationReport.failures` and quarantines devices that time out.
* Vulkan memory placement (review finding, NOT fixed in v0.1): buffers
  prefer `DEVICE_LOCAL | HOST_VISIBLE` (the BAR heap on discrete GPUs) and
  `read`/`write` are host memcpys of mapped memory. On a discrete GPU
  without Resizable BAR, readback is uncached and later buffers can fall
  back to system memory, so learned transfer/compute costs depend on
  allocation order. The fix (DEVICE_LOCAL buffers + staged
  `vkCmdCopyBuffer`, zero-copy only on UMA) needs a Vulkan driver to
  validate and was not attempted blind. Storage descriptors bind the whole
  buffer; `alloc` caps sizes at `maxStorageBufferRange` rounded down to 16
  bytes so the bound range never exceeds the limit.
* Raw Python `Device` API: only buffers allocated through it may be freed,
  written or read; buffers of a running launch are busy, and buffers of a
  timed-out (abandoned) launch stay locked until a later poll sees it
  complete. Runtime-owned executor buffers are unreachable from Python.
* HIP and CUDA `read`/`write` go through a device-owned pinned staging
  buffer (`hipHostMalloc` / `cuMemHostAlloc`, 8 MiB chunks); after a copy
  timeout the staging buffer is leaked, never the caller's memory touched
  (even if the caller's slice is itself page-locked). A failed launch in
  the middle of a CUDA/HIP submission synchronizes the compute stream
  before the Failed completion is posted, so the executor never frees
  buffers that earlier kernels of the same job still use. Vulkan and Level
  Zero workers poison themselves after a non-timeout fence error (every
  later job fails with that error) instead of resetting a possibly still
  pending command buffer / fence / command list. CUDA compiles PTX for
  `min(device cc, newest arch NVRTC supports)` and explains
  `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. Metal drops matmul from a device's
  caps if its pipeline cannot run a 16x16 threadgroup. D3D12 copy timeouts
  retain both the staging and the device resource until the copy fence
  passes. None of these GPU paths (except Metal, which reports 1024 threads
  on the M4) could be exercised here.
* D3D12 `physical_id` falls back to `luid:` (changes per boot) when the
  PCI query fails or returns an impossible address (remote sessions), and
  always for software adapters. That defeats alias
  de-duplication and persisted cost snapshots for that adapter.
* Python: the wheel is abi3-py310; tensors cross as little-endian f32
  bytes (one copy each way). `torch` and `pyarrow` are installed in
  `.venv` (to verify the NeuralSurgeon path); `neuralsurgeon` is not, so the
  default pytest run skips the offload test. For a pure "torch absent" run:
  `.venv/bin/pip uninstall torch pyarrow`.
* C ABI: linked dynamically in tests; static linking against
  `libconstellation_ffi.a` is not exercised. C tests run on Unix only.
* Optional API requests not implemented in v0.1: a latency field in the
  `CONSTELLATION_VIRTUAL_CPUS` spec syntax (latency is available through
  `CpuDeviceOptions::with_latency` / `VirtualFleet::latency` only); a
  lock-free quarantine snapshot (`cst_device_info_get` waits for a run in
  progress on another thread); an explicit JSON sentinel for infinite
  bandwidth (serde writes `null`, Python maps it to `None`).
* Executor recovery hardening (round 2): salvage never reads again from a
  device that has faulted in the current attempt (sticky or not), and a
  device that has faulted sticky is never drained again, so the salvage
  loop is bounded (a device whose `read` keeps returning `OutOfMemory`
  used to spin forever holding the runtime lock). Until the repair T2 below
  any second fault made a device sticky. Device faults met while
  draining queues in `release` (success and fatal paths) now quarantine the
  device and bump its generation instead of being dropped (fatal drain
  errors: see the round-4 note below). Regression
  tests: `constellation-core --test executor_salvage`. The CPU backend's
  `wait` on an already-collected ticket now returns `InvalidArgument`
  immediately, like the GPU backends (it used to time out, which the
  executor treats as a device fault).
* Tolerances are per accumulation class (round 4): reduce_sum uses
  `2*sqrt(n) * eps * sum|x|` for Metal, CPU, CUDA, HIP and D3D12 tests and
  the looser `max(2*sqrt(n), ceil(n/256) + 8) * eps * sum|x|` only for the
  plain-f32 strided kernels (`wgsl_on_metal`, Vulkan, Level Zero tests).
  softmax_rows is now held to a relative bound
  (`rtol = max(1e-4, (strided terms + 8) * eps)`, `atol = 1e-30`; the
  oracle and CPU backend sum the row in f64), replacing the old fixed
  `atol = 1e-6` that was about the size of the outputs for wide rows. The
  CLI demo/bench and the integration graph checks use their own documented
  graph-level bounds (see `constellation-integration::assert_matches_reference`).
* Launch validation (round 4): CUDA, HIP, Vulkan, Level Zero and D3D12
  size checks use `reference::launch_bytes` (checked `u64` arithmetic; the
  u32-indexed WGSL/HLSL/OpenCL kernels additionally reject more than
  `u32::MAX` elements), so raw-API dims such as softmax at m = n = 2^31 are
  rejected with `InvalidArgument` instead of wrapping to a 0-byte
  requirement. Unit-tested on this Mac; the GPU paths are not executed.
* Bounded teardown and copy safety (round 4, implemented, NOT
  hardware-validated): CUDA/HIP device drop polls both streams for at most
  5 s each and leaks every allocation, stream and the module if either
  never drains; after a timed-out host copy, `free` parks device
  allocations until the copy stream reports idle (never passing memory a
  pending copy may touch to `cuMemFree`/`hipFree`). Vulkan teardown waits
  on the last fence for at most 5 s and otherwise leaks the recorder and the
  `VkDevice`. The CPU backend's `synchronize` is bounded at 120 s
  (`Error::Timeout`), and its in-place launch checks the output size before
  allocating scratch (fallible `try_reserve_exact`, `OutOfMemory` on
  failure), so a raw-API launch can no longer abort the process.
* `release` (executor) now also returns `Stop::Fatal` errors met while
  draining; the success path surfaces the first one as the run error and
  salvage reports it, instead of discarding it.
* Repairs of faults found by external testing with a scripted device on
  Linux (regression tests: `reported_faults` in `constellation-core` and
  `constellation-computemesh`, `later_faults` in `constellation-core`, plus the `mesh-run` test of the CLI). All of
  it is shown with scripted devices only; no real GPU has produced these
  errors here.
  * T1, documents only: ARCHITECTURE sections 3 and 10 and the `Device`
    contract said that a quarantined device's memory is never freed in that
    run. It is freed once none of the device's work is outstanding.
  * T2: a device whose launches run out of memory more than once in a run is
    no longer quarantined. `OutOfMemory` from `wait` itself is a device
    fault, and the memory of such a launch is no longer freed while its
    state is unknown.
  * T3: a device fault from `free` was ignored. It now quarantines the
    device, and the buffer is kept and tried again; calibration reports the
    device as failed. Limit: CUDA, HIP and Level Zero forget a buffer before
    they call the driver, so there the later try finds nothing to free and
    that memory stays allocated until the device is dropped or longer.
  * T4: a task whose output holds an infinity or NaN wrote `ok: true` and a
    `result.json` that could not be read back. It now fails and names the
    output.
  * T5: a failed attempt could leave the `result.json` of an older success
    in a reused `--out` folder. It is now removed first, a failed write
    leaves no `.tmp` file, and `result.json` is written last.
  * T6: a device that failed while old work or memory was cleared up (at the
    end of a run, at the start of the next one, on restore) was reported
    nowhere and stayed in use. It is now quarantined and reported. `restore`
    can therefore return a device error, and a run whose only device has
    just failed ends with `NoDevices`.
