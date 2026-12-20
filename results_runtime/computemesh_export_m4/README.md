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
