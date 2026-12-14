# Constellation

Constellation is a heterogeneous multi-GPU compute runtime written in Rust.
It takes a DAG of tensor ops, prices every placement and every cross-device
data move with a calibrated cost model, and runs a multi-device plan only
when a lower bound on its net gain clears a margin. Plans run across
dissimilar devices. Generation-tagged fences, quarantine and replanning
recover from a device that fails or hangs partway through a run.

- Design: `docs/runtime/ARCHITECTURE.md`
- What is hardware-validated vs implemented only, and how to run every
  check: `docs/runtime/STATUS.md`
- Graph/inputs JSON format: `docs/runtime/GRAPH_FORMAT.md`

## Layout

| Path | What |
|---|---|
| `crates/constellation-core` | Op set + reference oracle, graph IR, device contract, topology, cost model + calibration, net-margin admission, HEFT scheduler, liveness memory planner, fault-tolerant executor |
| `crates/constellation-metal` | Apple Metal backend (objc2-metal, MSL compiled at runtime) |
| `crates/constellation-cpu` | CPU backend and throttled virtual CPU devices |
| `crates/constellation-cuda`, `constellation-hip` | NVIDIA (driver API + NVRTC, `kernels/ops.cu`) and AMD (HIP + hiprtc, `kernels/ops.hip`) |
| `crates/constellation-vulkan`, `constellation-level-zero` | Vulkan (WGSL -> SPIR-V via naga) and Intel Level Zero (OpenCL SPIR-V) |
| `crates/constellation-d3d12` | Windows Direct3D 12 compute (HLSL compiled at runtime) |
| `crates/constellation-ffi`, `include/constellation.h`, `examples/c/` | Stable C ABI and C examples |
| `crates/constellation-py`, `python/` | PyO3 module `constellation._native`, Python package, NeuralSurgeon integration, experiments, pytest suite |
| `crates/constellation-computemesh` | Topology -> ComputeMesh worker tags, ComputeMesh task adapter |
| `crates/constellation-cli` | `constellation` binary: `devices`, `run --demo`, `bench`, `mesh-tags`, `mesh-run`, `mesh-submit` |
| `crates/constellation-integration` | Workspace-level tests on real Metal + CPU + virtual CPU devices (A3-A6) |
| `scripts/` | `check_all.sh` (every check), `run_c_examples.sh`, Phase 0 digests |

## Status in one paragraph

On the development Mac (Apple M4) the Metal and CPU backends are
hardware-validated: every op matches the reference on the GPU, and
heterogeneous Metal + CPU runs, admission, fault recovery and memory reuse
are tested end to end, including through the C ABI and Python. The CUDA,
HIP, Level Zero, Vulkan and D3D12 backends are **implemented, not
hardware-validated**: they compile for Windows and Linux and report
`Unavailable` here. See `docs/runtime/STATUS.md` for details and known
limitations, especially cost-model accuracy.

## Quick start

    cargo build --workspace
    cargo test --workspace
    target/debug/constellation devices
    target/debug/constellation run --demo
    sh scripts/check_all.sh          # everything, including Python and C

Python (local venv only):

    python3 -m venv .venv && .venv/bin/pip install maturin pytest numpy
    (cd python && VIRTUAL_ENV=$PWD/../.venv ../.venv/bin/maturin develop --release)
    .venv/bin/python -m pytest python/tests -q -rs

## Phase 0 (frozen record)

The runtime grew out of Project Constellation Phase 0, a statistically gated
feasibility program for splitting work across two dissimilar GPUs. Its
rulings (net-margin admission, critical-path scheduling, generation-safe
fallback, explicitly priced transfers, judging the cost model on prediction
error) are inputs to the runtime design.

- `docs/phase0/` holds the program record, source-freeze records and
  reviews. `src/`, `results/` and `tests/test_*_sim.py` are its zero-hardware
  simulators; `tools/probe/` is the Windows topology probe;
  `tools/observed_manifest.py` validates probe captures.
- These files are frozen and must stay byte-identical. The digest file
  pins all 39 of them, and the diff is taken against the Phase 0 commit
  `e17169a` (not `HEAD`), so a later commit that touches them is caught:

      shasum -a 256 -c scripts/phase0_digests.sha256
      git diff --exit-code e17169a -- docs/phase0 tools src results tests
      python3 tests/test_observed_manifest.py
      python3 tests/raw_json_sweep.py
      python3 tests/test_decline_sim.py   # needs numpy + scipy
      python3 tests/test_sfr_sim.py       # needs numpy + scipy

Files are committed byte-exact (`.gitattributes: * -text`). Do not let an
editor or git setting convert line endings, or the pinned digests will not
match.
