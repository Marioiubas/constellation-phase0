# ComputeMesh capability export: Apple M4 (2026-12-20)

## Files
| File | Contents |
|---|---|
| `export_m4.json` | The export, schema `constellation.capability_export/v1`. Produced by `constellation mesh-capabilities` at source commit `54047c3` with the defaults (cold 9 × 300 ms gap, warm 5 × 500 ms heat). |
| `binary.sha256` | Hash of the binary that produced it |
| `export_m4_session3.json`, `run_session3.log` | Export from a later session (18:02, about 4 h after the low-load pair), same binary and source |
| `run.log` | Start and end time and load (09:21:35, load 8.08 → 09:26:00, load 3.62) |

**Result:** 160 compute groups (Metal and CPU, cold and warm, 40 each), 4 measured links, no
failures, 264 s.

## Run-to-run variability (a negative result)
An earlier export ran 09:12:40–09:17:02 at load 3.10 → 3.75. It used the same code, but before
that code was committed. I deleted its file so that only an export with exact provenance is kept.
The figures below were transcribed from that session's console output; they are not raw data.

| Quantity | 09:12 export (transcribed) | 09:21 export (this file) |
|---|---|---|
| CPU 512³ matmul, cold median | 8.13 ms (p10 7.21, p90 9.64) | 2.01 ms |
| CPU 512³ matmul, warm median | 1.82 ms | 1.86 ms |
| Metal 512³ matmul, cold median | 3.59 ms | 3.59 ms |
| Metal 512³ matmul, warm median | 1.15 ms | 0.83 ms |
| Metal h2d / d2h bandwidth | 14.6 / 15.4 GB/s | 51.5 / 57.8 GB/s |
| CPU h2d / d2h bandwidth | 50.3 / 48.2 GB/s | 56.7 / 54.1 GB/s |

**Reading:**
- Warm CPU and cold Metal matmul are stable between the two exports.
- Cold CPU matmul flipped between its two modes (about 2 ms and about 8 ms, as seen in every
  earlier probe).
- Metal staging bandwidth changed about 3.5×. The cause was not investigated; the load at the
  start differed (3.1 vs 8.1).
- A single export is one draw. `docs/vector/COMPUTEMESH_EXPORT.md` rule 6 tells consumers to take
  at least two exports and compare them.

## Second export (`export_m4_r2.json`, a negative result)
- **Run:** 13:01:52–13:06:15. Same binary (sha256 `f59141fb…`, identical to `binary.sha256`) and
  the same source commit `54047c3`, with the defaults.
- **Load:** 1.93 at the start and **12.93 at the end**. The extra load came from desktop
  activity outside this session (WindowServer, a browser, audio); nothing else was started
  from here. Log: `run_r2.log`.
- **Result:** no failures. 157 compute groups instead of 160.

**Labels differ between the two exports.**
- In the warm pass of the second export, the runtime's clock-state tracker labelled some Metal
  samples `cooling` or `cold` instead of `warm`.
- 12 Metal warm groups are therefore missing, 9 Metal `cooling` groups appear, and some groups
  have more or fewer samples than the defaults (1–14).
- A consumer must expect the set of groups to differ between exports.

**Spread on the 148 groups present in both exports** (ratio of the two medians):

| Device, state | Groups | Median spread | Max | Above 1.25 |
|---|---|---|---|---|
| CPU cold | 40 | 1.56 | 13.33 | 26 |
| CPU warm | 40 | 1.61 | 5.98 | 29 |
| Metal cold | 40 | 1.09 | 2.94 | 12 |
| Metal warm | 28 | 1.30 | 4.31 | 17 |

**Selected values** (first export / second export):
- 512³ matmul median:
  - CPU cold 2.01 / 2.21 ms;
  - CPU warm 1.86 / 3.01 ms;
  - Metal cold 3.59 / 3.59 ms;
  - **Metal warm 0.83 / 3.58 ms.**
- Staging bandwidth fell 8–21% in every direction:
  - CPU 54.1 / 45.7 and 56.7 / 47.5 GB/s;
  - Metal 57.8 / 45.6 and 51.5 / 44.6 GB/s.

**Reading:**
- In the second export, the warm Metal 512³ matmul ran at the cold time while labelled warm.
  Either the device was not warm when the tracker said it was, or outside GPU work interfered.
  This run can't tell which.
- The estimator study found the tracker matched its protocol in 1615 of 1616 runs. That was a
  different protocol on a quieter machine, so it does not establish label accuracy for exports
  taken under desktop load.
- The load difference means this comparison mixes run-to-run variation with outside load.
- **Practical conclusion:** exports should be taken on an otherwise idle machine. That is the
  purpose of reserving the whole worker through ComputeMesh, though ComputeMesh can't stop
  non-mesh desktop processes. Until label accuracy is tested under load, treat `state` labels
  from a loaded machine as unreliable.

## Low-load pair (`export_m4_idle_a.json`, `export_m4_idle_b.json`)
- **Run:** back to back, 13:52:57–14:01:43. Same binary (sha256 `f59141fb…`) and source
  `54047c3`; no Rust changes since. Logs: `run_idle_a.log`, `run_idle_b.log`.
- **Conditions:** load 2.16 → 3.52 → 4.68 (start of a, end of a, end of b).
  - The machine was not certified idle under the protocol's proposed rule (§3.3).
  - At the start, XprotectService (34.6%) and the Claude app renderer (24.9%) were above 20%
    CPU.
  - At the end of b, ANECompilerService and suggestd were at about 18%.
  - These are `ps` decayed averages, recorded as-is.

**Labels:**
- Both exports have all 160 groups: every device and state has 40, and there is no `cooling`
  group.
- Every group has the default sample count: 9 per cold group (cold pass) and 5 per warm group
  (warm pass). So, net of any swaps that would cancel out, every sample landed in the state its
  pass intended. *(Corrected: the first version of this note said "9 warm, 5 cold".)*
- The group sets are identical.

**Spread between the two (ratio of medians, 160 groups):**

| Device, state | Median spread | Max | Above 1.25 |
|---|---|---|---|
| CPU cold | 1.03 | 1.13 | 0 |
| CPU warm | 1.04 | 1.23 | 0 |
| Metal cold | 1.02 | 1.09 | 0 |
| Metal warm | 1.01 | 1.21 | 0 |

- **512³ matmul:**
  - CPU cold 8.14 / 7.91 ms;
  - CPU warm 1.83 / 1.88 ms;
  - Metal cold 3.59 / 3.59 ms;
  - Metal warm 0.83 / 0.83 ms.
- **Bandwidth:**
  - CPU 53.1 / 49.9 and 56.3 / 52.3 GB/s;
  - Metal 59.4 / 56.4 and 54.2 / 52.6 GB/s.
- **CodeProof gate v0.36.0** on this pair: **accept**. `repeated-exports` is satisfied on 160
  checks and `warm-matmul-run-to-run` on 8 (`results_runtime/codeproof_gate_v0.36.0/`, case
  `idle`).

**Against the first export (09:21, load 8.1 → 3.6), the spread is larger across sessions than
within this pair:**
- **CPU cold:** median 1.13, max 4.61, 10 of 40 groups above 1.25. The 512³ matmul took 2.01 ms
  in the first export and about 8 ms in this pair. This is the same 2 ms / 8 ms cold-CPU
  bimodality seen in X2 (`CPU_WORK_SPLIT_M4.md`).
- **Metal cold:** max 3.74, 3 of 40 above 1.25.
- **Warm states:** 2 and 4 of 40 above 1.25.

**Reading:**
- At low load, the label problem of the second export did not occur, and the two exports
  agreed within 1.23× everywhere.
- That is consistent with outside load having caused the mislabelling. It is one low-load pair
  against one loaded run, so it shows that the problem need not occur. It does not prove the
  cause.
- **Pairs taken within one session agree more closely than exports taken in different
  sessions**, especially for cold states. A stability check should therefore compare exports
  from different sessions, not only back-to-back runs. Cold CPU timings carry a session-level
  bimodality that a two-export rule can miss.

## Later-session export (`export_m4_session3.json`)
- **Run:** 18:02:21–18:06:42 on 2026-12-20, started by a timer 3 h after it was scheduled.
  Same binary (sha256 `f59141fb…`) and `--source-commit 54047c3`. Log: `run_session3.log`.
- **Conditions:** load 3.55 → 6.98.
  - `suggestd` held one core (about 100%) throughout, and the Google Drive file provider used
    53–72%.
  - No build or other benchmark was running.
  - The machine does not meet the protocol's proposed idle rule (no process above 20% CPU).

**Labels:**
- The export has all 160 groups, with the same group set as the low-load pair.
- Every group has the default sample count (9 cold, 5 warm), and there is no `cooling` group.

**Against the mean of the low-load pair (ratio of medians, 40 groups each):**

| Device, state | Median ratio | Range | Outside 0.8–1.25 |
|---|---|---|---|
| CPU cold | 0.70 | 0.47–0.97 | 26 |
| CPU warm | 1.07 | 0.97–1.86 | 8 |
| Metal cold | 1.00 | 0.87–1.16 | 0 |
| Metal warm | 1.00 | 0.67–2.75 | 11 |

**Cold CPU 512³ matmul, five exports in order:** 2.01 ms (first), 2.21 ms (r2), 8.14 and
7.91 ms (low-load pair), then **6.01 ms** (session 3). This is not a clean two-mode pattern:
cold CPU timing has at least three levels between sessions.

**Cold Metal 512³ matmul:** 3.58–3.59 ms in all five exports.

**CodeProof gate v0.36.0 on (idle_a, session 3):** **block** (exit 1).
- `repeated-exports` is satisfied on 160 checks.
- `warm-matmul-run-to-run` fails on 1 of 8 checks: CPU 64³ warm, with a spread of 1.46
  (33 µs against 48 µs).
- The other seven are within 1.25 (CPU 128³/256³/512³: 1.08/1.23/1.21; every Metal size about
  1.0–1.13).
- See `results_runtime/codeproof_gate_v0.36.0/`, case `session3`.

**Reading:**
- **Labels held across sessions** at moderate background load. This adds a third clean export,
  consistent with label failure being tied to host-CPU saturation (`label_load_m4/`,
  `gap_probe_m4/`).
- **Cold Metal is the most stable quantity measured,** at 0.87–1.16× across sessions.
- **Cold CPU is not stable across sessions:** 26 of 40 groups moved by more than 25%. Cold-CPU
  figures from one session should not be used as a cost model in another.
- **Warm Metal at small and medium sizes moves by up to 2.75×,** although warm matmul stayed
  within 1.13×. Warm samples are only 5 per group.
- **The gate result depends on which pair is checked.** The back-to-back pair passed and the
  cross-session pair failed, on a 33–48 µs op. Whether a 1.25 spread is the right limit for
  sub-100 µs ops is a policy question for review; it has not been changed here.
