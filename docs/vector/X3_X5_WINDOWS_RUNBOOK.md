# X3–X5 runbook: Windows PC with GTX 1080 (compute track)

Status: **prepared, not executed.** Nothing in this file has run on the PC. The development Mac
cannot reach it. Every step is read-only with respect to the machine's configuration: **do not
install, update or roll back drivers, firmware or BIOS, and do not change overclock, XMP,
power-plan or fan settings.** If a step needs something that is missing (for example the CUDA
toolkit's NVRTC), stop and record it as a finding, so the owner can decide whether to install it.

Owner's last-known configuration (2026-12-20, **unverified until step 0 confirms it**):

| Part | Expected |
|---|---|
| CPU | Intel Core i5-9600K (6 cores / 6 threads) |
| GPU | Gigabyte AORUS GTX 1080 (Pascal, sm_61, 8 GB) |
| Board | MSI MPG Z390 Gaming Plus |
| RAM | 32 GB Kingston HyperX DDR4-3200, 16-18-18-36 |
| GPU link | PCIe 3.0 x16 expected; to be verified **under load** |
| Driver / CUDA | unknown |

## 0. Fingerprint (before anything else)

```powershell
git fetch origin runtime-rust; git checkout <pushed commit hash>
powershell -ExecutionPolicy Bypass -File scripts\vector\windows_fingerprint.ps1 -Out results_runtime\pc1080\fingerprint_idle.json
```

Record:
- the driver version and CUDA driver API version;
- the `nvcc` version, or that nvcc is absent;
- RAM `ConfiguredClockSpeed` against `Speed`: this shows whether XMP is applied. Report it; don't
  change it;
- the power scheme;
- GPU clocks, power limit and temperature at idle.

The under-load fingerprint is taken during step 1 (below).

## 1. X3: CUDA backend first light

NVRTC must be available (it ships with the CUDA toolkit, or with the driver's runtime
components on some installs). If it isn't, the probe reports `Unavailable`; record that.

```powershell
cargo test -p constellation-cuda --test hardware -- --ignored --nocapture *> results_runtime\pc1080\x3_cuda_hardware.txt
# in a second window, while the test runs:
powershell -ExecutionPolicy Bypass -File scripts\vector\windows_fingerprint.ps1 -Out results_runtime\pc1080\fingerprint_load.json -SampleSeconds 20
cargo run --release -p constellation-cli -- devices --json > results_runtime\pc1080\devices.json
cargo run --release -p constellation-cli -- demo *> results_runtime\pc1080\demo.txt
```

**Pass:** every op of the portable set matches `core::reference` within tolerance on the
GTX 1080, and the demo verifies.

**What this establishes:** the CUDA backend becomes "hardware-validated" on one Pascal GPU.
Nothing else.

## 2. X4: host↔device transfer curve

```powershell
$env:BACKENDS="cuda"; $env:REPS="9"; $env:MAX_MB="1024"
cargo run --release -p constellation-cli --example transfer_probe > results_runtime\pc1080\x4_transfer.jsonl 2> results_runtime\pc1080\x4_transfer.txt
```

- Take a fingerprint during the large sizes, so the negotiated link generation and width are
  recorded under load.
- The probe measures the **runtime path**: pageable host buffer → pinned staging → device. That
  is not the raw pinned `cudaMemcpy` peak. Report it as such.
- For reference only: the theoretical payload ceiling of PCIe 3.0 x16 is about 15.75 GB/s per
  direction before protocol overhead; measured runtime-path numbers will be lower.

**What this establishes:** one measured host↔device route on one machine. It says nothing
about device↔device or peer transfers; those need two GPUs.

## 3. X5: CPU vs CUDA placement (pass-6 probe on a second machine)

This needs the probe to accept CUDA. The current `admission_probe` looks for Metal. Before X5
can run, a small, reviewed change has to parameterise the GPU backend. **That change has not
been made.**

Once it has:
- run 2 × `ROUNDS=7 COLD_REPEATS=9`;
- record the fingerprint before each run;
- record the load (Task Manager / `typeperf`) during each run.

**What this establishes:** whether "the gain comes from choosing the right single device, not
from splitting work" (M4, pass 6) also holds with discrete memory and real PCIe transfers.

## 4. Capability export (after X3 passes)

```powershell
cargo run --release -p constellation-cli -- mesh-capabilities --out results_runtime\pc1080\export_pc1080.json --source-commit <commit>
```
This produces the first CUDA export. See `docs/vector/COMPUTEMESH_EXPORT.md`. Record a fingerprint
just before it, so the export can be read against the clocks and the link it was measured under.

## Reporting

Commit raw files under `results_runtime/pc1080/` with:
- the fingerprint JSON;
- the exact source commit;
- the Windows build;
- every negative result: failed tests, an `Unavailable` backend, a link below Gen3 x16 under
  load.

None of this counts toward G1/G2. The PC has one GPU, so it cannot exercise any graphics gate.
