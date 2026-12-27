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

Checked against the code on 2026-12-25 (`0a79ab6`), without access to the PC. Corrections made then
are listed at the end.

**Use one PowerShell window for everything**, in the repository root. The commands go through
`cmd /c` because Windows PowerShell's own `>` writes UTF-16, which the evaluation scripts cannot read.

## 0. Before anything else

**Tools that must already be there:** Git, Rust 1.88 or newer (the project uses 1.100.1) and the
Microsoft C++ build tools. If one is missing, stop and report it.

```powershell
git --version; rustc --version; cargo --version
git fetch origin; git checkout <commit>   # the full commit you were given
New-Item -ItemType Directory -Force results_runtime\pc1080
cmd /c "git rev-parse HEAD > results_runtime\pc1080\commit.txt"
```

**Confirm the card:**
```powershell
nvidia-smi --query-gpu=name,driver_version,memory.total,pci.device_id --format=csv
```
A GTX 1080 reports `NVIDIA GeForce GTX 1080`, about 8192 MiB and device id `0x1B8010DE`. The X3 test
output must then show compute capability 6.1. Any other card: carry on, but record it, because the
toolkit advice below is for Pascal.

**Fingerprint:**
```powershell
powershell -ExecutionPolicy Bypass -File scripts\vector\windows_fingerprint.ps1 -Out results_runtime\pc1080\fingerprint_idle.json
```
It records:
- the driver version and CUDA driver API version (the "CUDA Version" of `nvidia-smi` is what the
  driver supports, **not** an installed toolkit);
- the `nvcc` version, or that nvcc is absent;
- RAM `ConfiguredClockSpeed` against `Speed`: this shows whether XMP is applied. Report it; don't
  change it;
- the power scheme;
- GPU clocks, power limit and temperature at idle.

**Find the CUDA compiler library (NVRTC):**
```powershell
where.exe nvrtc64_130_0.dll nvrtc64_120_0.dll nvrtc64_112_0.dll
Get-ChildItem Env:CUDA_PATH*
```

| Result | Meaning for a GTX 1080 |
|---|---|
| `nvrtc64_120_0.dll` or `nvrtc64_112_0.dll` only | Good |
| `nvrtc64_130_0.dll` only | CUDA 13 cannot compile for this card. Stop and report |
| `nvrtc64_130_0.dll` and an older one | The backend picks 13 first and fails. Point it at the older one, below |
| None | X3 cannot run. Report it; installing a toolkit is the owner's decision |

To select CUDA 12 in this window only (nothing is installed or changed; adjust the folder):
```powershell
$cuda12 = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin"
$env:PATH = "$cuda12;$env:PATH"; $env:CONSTELLATION_NVRTC_LIB = "$cuda12\nvrtc64_120_0.dll"
```

**Which toolkit supports the card.** NVIDIA's release notes say that
[CUDA 13.0 removed](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html)
compilation for Maxwell, Pascal and Volta, and that the
[12.x series still supports it](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html).
12.9 is the newest 12.x release found on 2026-12-25. This backend loads NVRTC from 11.1 up. The driver
must be at least as new as the toolkit: on Windows, 576.02 for CUDA 12.9 and 527.41 for 12.0.

## 1. X3: CUDA backend first light

Build first, so that compiling is not mixed with the test:
```powershell
cargo test -p constellation-cuda --test hardware --no-run
cargo build --release -p constellation-cli --bins --examples
cargo build --release -p constellation-cuda --example pinned_probe
```
```powershell
cmd /c "cargo test -p constellation-cuda --test hardware -- --ignored --nocapture > results_runtime\pc1080\x3_cuda_hardware.txt 2>&1"
cmd /c "target\release\constellation.exe devices --json > results_runtime\pc1080\devices.json 2> results_runtime\pc1080\devices_err.txt"
cmd /c "target\release\constellation.exe --backends cuda,cpu demo > results_runtime\pc1080\demo.txt 2>&1"
cmd /c "cargo build --workspace > results_runtime\pc1080\workspace_build.txt 2>&1"
cmd /c "cargo test --workspace --no-fail-fast > results_runtime\pc1080\workspace_tests.txt 2>&1"
```
The last two test the CPU backend on this PC. If they fail, keep the output and carry on: X4 does not
depend on them.

`--backends cuda,cpu` keeps D3D12 and Vulkan out of the demo. They drive the same card, have never
run on a GPU, and are not part of X3.

**Pass:** every op of the portable set matches `core::reference` within tolerance on the
GTX 1080, the submit/wait tests pass, and the demo verifies.

**What this establishes:** the CUDA backend becomes "hardware-validated" on one Pascal GPU, which is
the evidence L2 asks for. The level is assigned in review. L3 also needs heterogeneous, memory and
fault tests on this device, and those tests do not exist for CUDA yet.

## 2. X4: host↔device transfer curve

```powershell
$env:BACKENDS="cuda"; $env:REPS="9"; $env:MAX_MB="1024"
$fp = Start-Process powershell -PassThru -WindowStyle Hidden -ArgumentList "-ExecutionPolicy Bypass -File scripts\vector\windows_fingerprint.ps1 -Out results_runtime\pc1080\fingerprint_load.json -SampleSeconds 60"
cmd /c "target\release\examples\transfer_probe.exe > results_runtime\pc1080\x4_transfer.jsonl 2> results_runtime\pc1080\x4_transfer.txt"
$fp.WaitForExit()
$fp = Start-Process powershell -PassThru -WindowStyle Hidden -ArgumentList "-ExecutionPolicy Bypass -File scripts\vector\windows_fingerprint.ps1 -Out results_runtime\pc1080\fingerprint_load_pinned.json -SampleSeconds 60"
cmd /c "target\release\examples\pinned_probe.exe > results_runtime\pc1080\x4_pinned.jsonl 2> results_runtime\pc1080\x4_pinned.txt"
$fp.WaitForExit()
```

- The second fingerprint samples the link while the transfers run, because PCIe drops to a lower
  generation at idle. If the probe ends well before 60 s, use the samples taken during it.
- X4 is defined as pinned and pageable, so there are two probes. Never mix their numbers:
  - `transfer_probe` measures the **runtime path**: pageable host buffer → pinned staging → device;
  - `pinned_probe` calls the **driver** directly, from pinned and from pageable memory. It has been
    tested only against a stand-in driver, never on an NVIDIA GPU.
- A pinned buffer that cannot be allocated is written as an `error` row. That is a result: keep it.
- For reference only: the theoretical payload ceiling of PCIe 3.0 x16 is about 15.75 GB/s per
  direction before protocol overhead; measured runtime-path numbers will be lower.

**What this establishes:** one measured host↔device route on one machine. It says nothing
about device↔device or peer transfers; those need two GPUs.

## 3. X5: CPU vs CUDA placement (pass-6 probe on a second machine)

The probe now takes the GPU backend from `GPU_BACKEND` (2026-12-27). **That change still needs its
review before X5 counts.** Run this only after X3 passes, twice, with the PC otherwise idle:

```powershell
$env:GPU_BACKEND="cuda"; $env:ROUNDS="7"; $env:COLD_REPEATS="9"
foreach ($i in 1,2) {
  powershell -ExecutionPolicy Bypass -File scripts\vector\windows_fingerprint.ps1 -Out "results_runtime\pc1080\fingerprint_x5_$i.json"
  $counter = '"\Processor(_Total)\% Processor Time"'
  $load = Start-Process typeperf -PassThru -WindowStyle Hidden -ArgumentList "$counter -si 1 -y -o results_runtime\pc1080\x5_load_$i.csv"
  cmd /c "target\release\examples\admission_probe.exe > results_runtime\pc1080\x5_run$i.jsonl 2> results_runtime\pc1080\x5_run$i.txt"
  Stop-Process -Id $load.Id
}
```
- `typeperf` counter names are translated on a non-English Windows. If the `.csv` files are missing or
  empty, say so and note the load from Task Manager.
- The load includes the probe's own CPU work, and its last seconds may be missing from the file.
- `unmeasured_blind_splits` counts rounds in which both models split the work differently. Only the
  aware split is timed then, so the blind model's regret is not reliable for that case. It never happened in the 280 M4 rounds.

**What this establishes:** whether "the gain comes from choosing the right single device, not
from splitting work" (M4, pass 6) also holds with discrete memory and real PCIe transfers.

## 4. Capability export (after X3 passes)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\vector\windows_fingerprint.ps1 -Out results_runtime\pc1080\fingerprint_export.json
target\release\constellation.exe --backends cuda,cpu mesh-capabilities --source-commit (git rev-parse HEAD) --out results_runtime\pc1080\export_pc1080.json --raw-out results_runtime\pc1080\export_pc1080_raw.jsonl
```
This produces the first CUDA export. See `docs/vector/COMPUTEMESH_EXPORT.md`. The fingerprint just
before it lets the export be read against the clocks and the link it was measured under.

## Reporting

**Send back the whole `results_runtime\pc1080` folder, including failed runs. Do not commit it from
the PC:** the repository is public, and the files contain the card's unique id and may contain local
paths. They are cleaned first, then committed with:
- the exact source commit and the Windows build;
- every negative result: failed tests, an `Unavailable` backend, a link below Gen3 x16 under load.

None of this counts toward G1/G2. The PC has one GPU, so it cannot exercise any graphics gate.

## Corrections of 2026-12-25
Found by comparing this file with the code; none has been tried on the PC.
- The output folder did not exist, so the first command would have failed.
- PowerShell's `>` would have written the JSON files as UTF-16.
- The under-load fingerprint was to be taken during X3, whose test may last only seconds. It is now
  taken during X4.
- With CUDA 13 and 12 both installed, the backend loads 13 and fails on Pascal. The workaround is in
  step 0. The code is unchanged.
- The demo and the export would also have used D3D12 and Vulkan on the same card.
- The workspace tests, which the hardware matrix expects from X3, were missing.

Added on 2026-12-27, also not tried on the PC: the pinned half of X4, and the X5 commands.
