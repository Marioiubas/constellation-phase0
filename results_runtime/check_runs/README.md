# Check runs

Every check that runs on the development Mac, at an exact commit. These are correctness checks, not
timing evidence: the machine was busy with another project's long test. All runs are the author's.
Local paths and device ids are replaced in the logs.

Machine: Apple M4 (4P + 6E), 16 GB, macOS 26.5.2 (25F84), AC power, low-power mode off, Rust 1.100.1,
Apple clang 21.0.0, Python 3.14.7. Start and end load are in each `env.txt`.

## `0a79ab6` (2026-12-25, fresh clone, no uncommitted files)
Full commit: `0a79ab6d9687f99741bb6ffa5a01f73dfde3a4a3`

**`sh scripts/check_all.sh` exited 1.** It stopped in A8, because a fresh `.venv` lacks `torch` and
`pyarrow`, which the NeuralSurgeon step needs. The steps after that point were then run by hand, with
both packages installed in the clone's `.venv`.

| Check | Result | Log |
|---|---|---|
| A13 frozen files | OK, 39 files; no difference from `e17169a` | `check_all.txt` |
| A1 build, fmt, clippy, tests | OK; 253 passed, 0 failed, 8 ignored | `check_all.txt` |
| A2/A10 WGSL kernels on the M4 GPU | OK; 2 passed | `check_all.txt` |
| A9 Windows and Linux cross-check | OK | `check_all.txt` |
| A7 C examples | OK | `check_all.txt` |
| A8 Python tests | OK; 61 passed, 1 skipped | `check_all.txt` |
| A8 NeuralSurgeon path | **Failed: no `torch`**; then **failed: no `pyarrow`**; with both, 2 passed, 1 skipped | `check_all.txt`, `a8_neuralsurgeon_no_pyarrow.txt`, `a8_neuralsurgeon.txt` |
| A8 admission sweep | Ran; decisions matched the measured margin in 4 of 5 sizes (n = 256 was admitted for a predicted gain of 1.0 ms; measured 0.01 ms) | `a8_admission_sweep.txt` |
| A12 `devices`, `run --demo`, `bench` | OK | `a12_*.txt` |
| A11 `mesh-tags`, `export-demo`, `mesh-run` | OK | `a11_*.txt` |
| Phase 0 simulator and manifest tests | OK; 22, 155 and 12 tests, and 576 sweep cases | `phase0_tests.txt` |

**Stored results recomputed from the committed raw data:** the reports of `estimators_m4` (both),
`gap_probe_m4`, `label_load_m4` and `tracker_variants_m4` came out identical, and four of the
CodeProof reports differed only in their creation time.

**CI on the same commit** (run 51837302235): all 12 jobs passed, on Linux, Windows and macOS. Vulkan
ran on lavapipe and D3D12 on WARP. Both are software renderers, so this is software evidence.

**Not run, because the hardware does not exist here:** the 8 ignored tests (CUDA 3, HIP 3, Level
Zero 1, Vulkan 1) and the D3D12 tests on a GPU.

## `57825a7` (2026-12-25, fresh `.venv`, no uncommitted files)
Full commit: `57825a741ecb829e922dd858457735cff3aecffc`. It adds the script fix, the idle-pair tooling
and `--raw-out`. Later commits of the same pull request change documents and records only.

**`sh scripts/check_all.sh` exited 0, "all checks passed".** Workspace tests: 254 passed, 0 failed,
8 ignored. WGSL on the GPU: 2 passed. Python: 72 passed, 1 skipped. NeuralSurgeon path: 2 passed, 1 skipped. Admission sweep: 4 of
5 sizes consistent. Logs: `57825a7/`. The build directory was reused from the first run.
