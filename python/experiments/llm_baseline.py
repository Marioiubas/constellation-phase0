"""Phase C step 1: single-device LLM inference baseline (no Constellation in the loop).

Measures a stock llama.cpp model (via llama-cpp-python) on ONE device at a
time, so later placement work has a measured number to beat instead of a
claim.

For each backend ("metal": all layers on the GPU, "cpu": n_gpu_layers=0) it
records:
  * TTFT: time from request to the first streamed token
  * decode tok/s: (tokens - 1) / (t_last - t_first)
  * end-to-end latency p50/p95/p99 over N runs
  * peak RSS of this process
  * the greedy token sequence, compared across backends (correctness proxy)

Output: one JSON evidence file (schema "constellation.llm_baseline/v1") with
the model sha256, environment and raw per-run samples, so it can be
re-derived. No energy figure: macOS exposes none without sudo powermetrics,
so it is recorded as unmeasured rather than guessed.

Usage (any Python with llama-cpp-python installed):
  python python/experiments/llm_baseline.py --model PATH.gguf --runs 10 \
      --out results_runtime/llm_baseline.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
import time

try:
    import resource
except ImportError:  # Windows
    resource = None

PROMPT = (
    "<|im_start|>user\nExplain in three sentences why GPU memory is not "
    "pooled across devices.<|im_end|>\n<|im_start|>assistant\n"
)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pct(xs: list[float], q: float) -> float:
    """Nearest-rank percentile (no interpolation; honest for small N)."""
    s = sorted(xs)
    k = max(0, math.ceil(q * len(s) / 100) - 1)
    return s[k]


def one_run(llm, max_tokens: int) -> dict:
    # Drop the KV cache: llama-cpp-python otherwise reuses the identical
    # prompt prefix and TTFT measures a cache hit, not prompt processing.
    llm.reset()
    t0 = time.perf_counter()
    t_first = None
    t_last = None
    text = []
    n = 0
    for chunk in llm.create_completion(
        PROMPT, max_tokens=max_tokens, temperature=0.0, top_k=1, seed=0, stream=True
    ):
        now = time.perf_counter()
        if t_first is None:
            t_first = now
        t_last = now
        text.append(chunk["choices"][0]["text"])
        n += 1
    out = "".join(text)
    decode_s = (t_last - t_first) if (t_first and t_last and n > 1) else None
    return {
        "ttft_ms": (t_first - t0) * 1e3 if t_first else None,
        "e2e_ms": (t_last - t0) * 1e3 if t_last else None,
        "stream_chunks": n,
        "decode_tok_s": (n - 1) / decode_s if decode_s else None,
        "text_sha256": hashlib.sha256(out.encode()).hexdigest(),
        "text": out,
    }


def bench(model: str, n_gpu_layers: int, runs: int, max_tokens: int) -> dict:
    from llama_cpp import Llama

    t_load = time.perf_counter()
    llm = Llama(
        model_path=model,
        n_gpu_layers=n_gpu_layers,
        n_ctx=1024,
        seed=0,
        verbose=False,
    )
    load_ms = (time.perf_counter() - t_load) * 1e3
    one_run(llm, max_tokens)  # warm-up, discarded
    samples = [one_run(llm, max_tokens) for _ in range(runs)]
    del llm

    def col(k):
        return [s[k] for s in samples if s[k] is not None]

    ttft, e2e, tps = col("ttft_ms"), col("e2e_ms"), col("decode_tok_s")
    return {
        "n_gpu_layers": n_gpu_layers,
        "load_ms": load_ms,
        "runs": runs,
        "ttft_ms": {"p50": pct(ttft, 50), "p95": pct(ttft, 95), "p99": pct(ttft, 99)},
        "e2e_ms": {"p50": pct(e2e, 50), "p95": pct(e2e, 95), "p99": pct(e2e, 99)},
        "decode_tok_s": {
            "median": statistics.median(tps),
            "min": min(tps),
            "max": max(tps),
        },
        "deterministic_across_runs": len({s["text_sha256"] for s in samples}) == 1,
        "samples": samples,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--backends", default="metal,cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import llama_cpp

    layers = {"metal": -1, "cpu": 0}
    results = {}
    for b in a.backends.split(","):
        print(f"[{b}] running {a.runs} runs ...", file=sys.stderr)
        results[b] = bench(a.model, layers[b], a.runs, a.max_tokens)
        r = results[b]
        print(
            f"[{b}] TTFT p50 {r['ttft_ms']['p50']:.1f} ms p95 {r['ttft_ms']['p95']:.1f} "
            f"| decode {r['decode_tok_s']['median']:.1f} tok/s "
            f"| e2e p99 {r['e2e_ms']['p99']:.1f} ms",
            file=sys.stderr,
        )

    texts = {b: r["samples"][0]["text_sha256"] for b, r in results.items()}
    try:
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        chip = None
    rss_bytes = None  # unmeasured on Windows
    if resource is not None:
        # ru_maxrss is bytes on macOS, KiB on Linux.
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes = rss if sys.platform == "darwin" else rss * 1024
    doc = {
        "schema": "constellation.llm_baseline/v1",
        "model": {"path": a.model, "sha256": sha256(a.model)},
        "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "max_tokens": a.max_tokens,
        "decoding": "greedy (temperature 0, top_k 1, seed 0)",
        "env": {
            "chip": chip,
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "llama_cpp_python": llama_cpp.__version__,
        },
        "peak_rss_bytes_process": rss_bytes,
        "energy": "unmeasured (no unprivileged energy counter on macOS)",
        "cross_backend_identical_output": len(set(texts.values())) == 1,
        "backends": results,
    }
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=2)
    print(f"wrote {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
