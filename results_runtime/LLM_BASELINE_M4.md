# Phase C single-device LLM baseline — Apple M4 (16 GB)

Status: **measured, single machine, two models. Not a placement claim.**
Constellation's runtime is NOT in the loop here; this is the stock llama.cpp
baseline any Constellation placement must beat.

## Setup
- Script: `python/experiments/llm_baseline.py` (schema `constellation.llm_baseline/v1`)
- Models: Qwen2.5-0.5B-Instruct Q4_K_M GGUF (491 MB) and Qwen2.5-3B-Instruct Q4_K_M GGUF
  (2.1 GB, from `Qwen/Qwen2.5-3B-Instruct-GGUF`, sha256 `626b4a66…5c62d` verified on download);
  llama-cpp-python 0.3.38
- Greedy decoding (temp 0, top_k 1, seed 0), n_ctx 1024, max_tokens 128
- 1 warm-up + 20 measured runs per backend; KV cache reset (`llm.reset()`) before every run
- Host load average 1.8–5.3 during the runs (an earlier 0.5B run at load ~17 was discarded)
- Energy: **unmeasured** (no unprivileged power counter on macOS)

## Results — 0.5B model (two runs, backend order reversed in run 2; load average 3.6–5.3)

| Backend | TTFT p50 | TTFT p95 | Decode tok/s (median) | E2E p99 | Load |
|---|---|---|---|---|---|
| Metal (run1 / run2) | 20.9 / 20.8 ms | 30.6 / 22.9 ms | 123.0 / 127.9 | 835 / 719 ms | 569 / 105 ms |
| CPU (run1 / run2)   | 57.5 / 71.5 ms | 87.9 / 146.0 ms | 142.2 / 139.1 | 567 / 572 ms | 163 / 193 ms |

Raw: `llm_baseline_m4_run1.json`, `llm_baseline_m4_run2.json`. Peak RSS 854–896 MB.

## Results — 3B model (load average 1.8–3.3)

| Backend | TTFT p50 | TTFT p95 | Decode tok/s (median) | E2E p99 | Load |
|---|---|---|---|---|---|
| Metal (run1 / run2) | 89.9 / 98.4 ms | 94.0 / 107.9 ms | 44.5 / 41.5 | 1891 / 2031 ms | 467 / 341 ms |
| CPU (run1 / run2)   | 172.9 / 194.6 ms | 242.5 / 275.9 ms | 36.1 / 35.1 | 2496 / 2671 ms | 924 / 1047 ms |

Raw: `llm_baseline_m4_3b_run1.json`, `llm_baseline_m4_3b_run2.json`. Peak RSS 3.7–3.8 GB.

## Cross-backend logit check (teacher-forced, `python/experiments/llm_logit_check.py`)

Same token sequence (prompt + Metal greedy continuation) evaluated in one batch on each
backend; next-token logits compared at every generated position.

| Model | Positions | max abs logit diff | mean abs | KL mean / max | top-1 agree | disagreements |
|---|---|---|---|---|---|---|
| 0.5B | 65 | 0.69 | 0.066 | 1.5e-3 / 5.5e-3 | 96.9% | 2 |
| 3B   | 76 | 1.92 | 0.164 | 8.6e-3 / 4.5e-2 | 97.4% | 2 |

- Every disagreement had a top-1/top-2 margin of 0.008–0.20 logits on both backends. These are
  raw values: no threshold here separates a near-tie from a kernel defect.
- Within each backend, two evals of the same sequence are bit-identical.
- No tolerance threshold has been set; the 3B difference is ~3x the 0.5B one, so any
  future gate must be per-model/quantisation, not a single global number.

Raw: `llm_logit_check_0.5b.json`, `llm_logit_check_3b.json`.

## Findings
1. **Prefill/TTFT: Metal ~3x faster** (21 ms vs 58–72 ms p50). Reproduced in both orders.
2. **Decode: CPU ~10% faster** (139–142 vs 123–128 tok/s) for this 0.5B model.
   Plausible cause: at 0.5B the per-token work is too small to amortise GPU
   dispatch/sync overhead. **On 3B this reverses**: Metal decodes 18–27% faster
   (41.5–44.5 vs 35.1–36.1 tok/s) and wins TTFT ~2x, so Metal dominates on both
   phases there. The crossover size lies between 0.5B and 3B (not located).
3. **Determinism**: each backend is bit-identical across its 20 runs.
4. **Cross-backend output differs** (0.5B: same first 172 chars; 3B: same first 267
   chars), then greedy argmax flips ("highly optimized" vs "highly efficient"). The
   teacher-forced logit check found small margins at both flips per model (≤ 0.20 logits).
   That is compatible with float/quantised-kernel differences, but the check cannot rule
   out a bug. Exact-text equality is therefore not a valid cross-backend gate.
5. Run 1 Metal load (569 ms) vs run 2 (105 ms) reflects first-load vs warm
   pipeline/file cache; cold-load is not separately controlled.

## Hypothesis raised (not a claim)
A prefill-on-GPU / decode-on-CPU split could beat either single device for small
models (≤0.5B class only; on 3B Metal wins both phases, so the split has no upside there) — **only if** KV-cache handoff cost < the decode gain. At ~10% decode gain
on a ~0.5 s request, the budget is roughly 50 ms per request for transfer + sync.
This must be measured before any implementation (net-margin rule:
LCB(T_saved − T_transfer − T_sync − ...) > δ).

## Not established
- Models above 3B, the exact CPU/GPU decode crossover, longer prompts, batching, concurrency.
- Energy/thermal behaviour; sustained-load throttling.
- Any Constellation acceleration — the runtime has not been used in this path.

## Correction (2026-12-22)
- **TTFT p95:** the percentile function returned the maximum for p95 of 20 runs. The table now has
  the nearest-rank value (the 19th of 20), recomputed from the raw samples. Before: Metal 36.0 / 29.7
  and CPU 142.2 / 149.0 ms (0.5B); Metal 94.0 / 112.2 and CPU 271.2 / 287.8 ms (3B). p50 and p99 were
  right. The JSON files are unchanged, so their `p95` summary fields (TTFT and E2E) still hold the
  maximum; use `samples`.
- **"Near-tie":** the flag compared a margin with 2× the largest logit difference at the same
  position. Whenever the top token differs that always holds, so the flag was no evidence. It was
  removed from the script and from this page; the JSON files still contain it.
