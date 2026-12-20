# ComputeMesh capability export: Apple M4 (2026-12-20)

## Files
| File | Contents |
|---|---|
| `export_m4.json` | The export, schema `constellation.capability_export/v1`. Produced by `constellation mesh-capabilities` at source commit `54047c3` with the defaults (cold 9 × 300 ms gap, warm 5 × 500 ms heat). |
| `binary.sha256` | Hash of the binary that produced it |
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
