# CPU kernel work split on M4 (4 performance + 6 efficiency cores), 2026-12-20

Question: is the bimodal idle-CPU timing (one 512^3 matmul is either ~2 ms or ~8 ms, through
both the calibration path and the graph executor; see `examples/cold_graph_probe.rs`
`ISOLATE=1`) caused by static work chunking across P- and E-cores?

## Attempt 1 (superseded): one process per variant, sequential. NEGATIVE / CONFOUNDED
The raw output of this attempt was overwritten by attempt 2 (same file name). The table
below was transcribed from the console summary, so it is a transcription, not raw data.
Load average rose from 4.8 to 23 during the run, so variants ran under different loads.
Single-op graphs, 15 reps per cell; values are ms (p10 / p50 / p90).

| variant (env) | matmul512 cold, round 1 | matmul512 cold, round 2 |
|---|---|---|
| static | 3.44 / 8.08 / 9.17 | 7.00 / 8.18 / 9.91 |
| static + QoS | 2.04 / 3.51 / 9.68 | 5.13 / 8.05 / 10.82 |
| dynamic | 2.11 / 2.33 / 7.46 | 4.79 / 5.24 / 6.62 |
| dynamic + QoS | 1.90 / 2.15 / 2.95 | 2.04 / 2.75 / 13.82 |
| P-cores only (4 threads) | 3.68 / 6.30 / 10.26 | 7.41 / 9.75 / 21.42 |
| dynamic, P-cores only, QoS | 8.26 / 9.60 / 11.51 | 7.54 / 11.52 / 28.01 |

The apparent large win for dynamic+QoS did NOT survive attempt 2. P-cores-only was worse.

## Attempt 2: variants interleaved rep by rep in one process (raw: `cpu_split_m4.jsonl`)
`CPU_SPLIT_AB=1 REPS=21 ./target/release/examples/cold_graph_probe`, 2 rounds; load average
13 → 4 → 6. Each record holds all 21 samples per cell.

| matmul512 | cold p50, r1 / r2 | cold mean, r1 / r2 | warm p50, r1 / r2 |
|---|---|---|---|
| static | 7.61 / 8.86 | 6.52 / 8.54 | 1.98 / 2.00 |
| static + QoS | 7.58 / 8.29 | 6.88 / 8.01 | 1.95 / 1.99 |
| dynamic | 5.97 / 7.78 | 6.11 / 7.95 | 1.80 / 1.81 |
| dynamic + QoS | 7.09 / 9.32 | 6.22 / 8.40 | 1.80 / 1.80 |

The add 4M cell differed by ≤0.02 ms warm and shows no consistent difference cold.

## Conclusions
- **The idle-CPU bimodality is NOT caused by static chunking.** Every variant keeps a cold p10
  of ~2 ms and a p50 of 6–9 ms. It belongs to the idle CPU state itself (compare the GPU's
  25–200 ms "lottery" in the duty probe).
- **Dynamic chunking** (4 chunks per worker from a shared queue) is ~10% faster for warm matmul
  in both rounds (1.80 vs 1.99 ms), ~7% lower cold mean, and unchanged for add. It becomes the
  default (`constellation_cpu::set_work_split`).
- **QoS (user-interactive)**: no consistent effect. Left off by default
  (`constellation_cpu::set_high_qos`).
- One M4 under variable load (4–23); not tested on any other CPU.
