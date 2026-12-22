# X1 (compute track, PILOT): independent LLM requests on M4 Metal + CPU (2026-12-20)

Script: `python/experiments/llm_independent.py`. The protocol is in its docstring and in each
JSON's `protocol` block, fixed before the runs.

| Setting | Value |
|---|---|
| Models | Qwen2.5 0.5B and 3B Instruct, Q4_K_M (sha256 in the JSON) |
| Runtime | llama-cpp-python 0.3.38, Python 3.14.7, macOS 26.5.2 |
| Workload | 12 fixed prompts, 64 tokens, greedy, 3 repetitions with rotating config order |
| Correctness | each output compared with the same backend's single-worker output |

This is **not** gate VC2 evidence: the VC gates await independent review, n = 3, and there is
no confidence bound.

## Results (throughput, tok/s; load average at config start in brackets)

| 0.5B | rep 0 | rep 1 | rep 2 |
|---|---|---|---|
| M (Metal only) | 119.5 (3.4) | 147.6 (3.5) | 143.7 (5.1) |
| C (CPU only) | 137.3 (3.3) | 131.1 (3.6) | 135.0 (4.8) |
| MC (Metal + CPU, shared queue) | 222.9 (3.5) | 213.4 (3.8) | 199.0 (3.3) |
| MM (2 × Metal, control) | 179.2 (3.8) | 157.5 (3.8) | 181.2 (5.1) |
| MC vs best single | +62.4% | +44.6% | +38.5% |
| MC vs MM | +24.4% | +35.5% | +9.8% |
| output mismatches | 0 | 0 | 0 |

| 3B | rep 0 | rep 1 | rep 2 |
|---|---|---|---|
| M | 39.8 (4.7) | 31.3 (12.7) | 31.8 (7.4) |
| C | 8.7 (4.4) | 19.1 (25.6) | 23.1 (5.9) |
| MC | 16.6 (14.6) | 27.8 (19.4) | 28.5 (9.1) |
| MM | 23.6 (30.8) | 34.5 (16.6) | 33.9 (9.6) |
| MC vs best single | **−58.3%** | **−11.1%** | **−10.2%** |
| MC request split (Metal/CPU) | 10/2 | 9/3 | 9/3 |
| output mismatches | 0 | 0 | 0 |

## Reading
- **0.5B:** the CPU is about as fast as Metal (Phase C showed the same). A second device then
  adds throughput: +39–62% over the best single device.
  - About half of that is plain concurrency: two Metal workers also gain +7–50%.
  - Against that control, Metal + CPU is +10–35%.
- **3B: NEGATIVE.** The CPU is 1.4–4.6× slower than Metal. With a naive shared queue the slow
  worker takes the last requests and sets the makespan (MC p95 latency 11.9, 10.8 and 3.3 s, against
  ~2 s on Metal; corrected 2026-12-22, the third repetition was left out). MC loses to Metal alone in all 3 repetitions.
  - This is the case where a placement rule must decline the second device, or weight the
    queue by measured speed.
  - No such rule was in the loop: the shared queue is the naive baseline.
- **Contamination:** the host load average rose to 15–31 during the 3B run (outside this
  experiment). CPU-only 3B reached 8.7–23 tok/s, against 35–36 tok/s in Phase C. The 3B numbers
  are load-confounded; the sign of the MC result is consistent across all three repetitions,
  but its magnitude is not reliable.
- **Thermal state:** unmeasured. Energy: unmeasured.

## Not established
- Any confidence bound.
- Any result for a placement rule, as opposed to the naive queue.
- Anything off the M4.
- Discrete-GPU or PCIe behaviour.
