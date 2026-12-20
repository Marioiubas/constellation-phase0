"""X1 (compute track): independent LLM requests across the M4's Metal GPU and CPU.

Question: does serving a queue of INDEPENDENT requests with one worker on Metal and one on the
CPU, at the same time, beat the best single device? On Apple Silicon both share one memory
system and one power budget, so the answer is not obvious.

Protocol (fixed before any run; recorded in the output):
  configs  M   one Metal worker (n_gpu_layers=-1) serves the whole queue
           C   one CPU worker (n_gpu_layers=0) serves the whole queue
           MC  one Metal + one CPU worker, pulling from one shared queue
           MM  two Metal workers (control: same-device concurrency)
  queue    REQUESTS distinct fixed prompts, greedy (temperature 0, top_k 1, seed 0),
           max_tokens MAX_TOKENS, KV cache reset before every request
  timing   workers load the model first (load time recorded, excluded); the clock starts
           when all workers of a config are ready and stops at the last completion
  order    REPS repetitions; the config order rotates each repetition
  correct  every output must equal the output the SAME backend produced for that prompt
           in its single-worker config (M or C) in the same repetition; mismatches are
           reported, never dropped
  report   throughput (generated tokens / wall), per-request latency p50/p95, gain of MC
           over max(M, C), host load average at each config start

This is a PILOT: one machine, few repetitions, no confidence bound. It is shaped like gate
VC2 but is not VC2 evidence (VC gates await independent review).

Usage (environment with llama-cpp-python; nothing is installed by this script):
  ~/intelligenceos/venv/bin/python python/experiments/llm_independent.py \
      --model PATH.gguf --out results_runtime/x1_independent_<name>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import statistics
import time

PROMPTS = [
    "Explain in two sentences why the sky appears blue.",
    "List three differences between a CPU and a GPU.",
    "Write a haiku about a quiet harbour at dawn.",
    "What is the capital of Australia, and why was it chosen?",
    "Summarise the rules of chess castling briefly.",
    "Give a short recipe for a simple tomato soup.",
    "Describe what a hash table is to a beginner.",
    "Why do leaves change colour in autumn?",
    "Name two uses of linear algebra in computer graphics.",
    "Explain the difference between latency and bandwidth.",
    "What does a compiler do, in one paragraph?",
    "Suggest three names for a small bakery.",
]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pct(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, round((len(s) - 1) * q)))]


def worker(name, backend, model, max_tokens, ready, start, queue, results):
    from llama_cpp import Llama

    t0 = time.perf_counter()
    llm = Llama(
        model_path=model,
        n_gpu_layers=-1 if backend == "metal" else 0,
        n_ctx=1024,
        seed=0,
        verbose=False,
    )
    load = time.perf_counter() - t0
    ready.put((name, backend, load, llm.n_threads if hasattr(llm, "n_threads") else None))
    start.wait()
    while True:
        i = queue.get()
        if i is None:
            break
        llm.reset()
        t = time.perf_counter()
        out = llm.create_completion(
            PROMPTS[i], max_tokens=max_tokens, temperature=0.0, top_k=1, seed=0
        )
        dt = time.perf_counter() - t
        results.put(
            {
                "worker": name,
                "backend": backend,
                "request": i,
                "seconds": dt,
                "end": time.perf_counter(),
                "completion_tokens": out["usage"]["completion_tokens"],
                "text": out["choices"][0]["text"],
            }
        )
    results.put({"worker": name, "done": True})


CONFIGS = {
    "M": [("m0", "metal")],
    "C": [("c0", "cpu")],
    "MC": [("m0", "metal"), ("c0", "cpu")],
    "MM": [("m0", "metal"), ("m1", "metal")],
}


def run_config(cfg, model, n_req, max_tokens):
    ctx = mp.get_context("spawn")
    ready, results, queue = ctx.Queue(), ctx.Queue(), ctx.Queue()
    start = ctx.Event()
    procs = [
        ctx.Process(target=worker, args=(n, b, model, max_tokens, ready, start, queue, results))
        for n, b in CONFIGS[cfg]
    ]
    for p in procs:
        p.start()
    loads = [ready.get(timeout=600) for _ in procs]
    for i in range(n_req):
        queue.put(i)
    for _ in procs:
        queue.put(None)
    load_avg = os.getloadavg()
    t0 = time.perf_counter()
    start.set()
    reqs, done = [], 0
    while done < len(procs):
        r = results.get(timeout=1800)
        if r.get("done"):
            done += 1
        else:
            reqs.append(r)
    wall = max(r["end"] for r in reqs) - t0
    for p in procs:
        p.join(timeout=60)
    toks = sum(r["completion_tokens"] for r in reqs)
    lat = [r["seconds"] for r in reqs]
    for r in reqs:
        r.pop("end")
    return {
        "config": cfg,
        "workers": [{"name": n, "backend": b, "load_s": l, "n_threads": t} for n, b, l, t in loads],
        "load_avg_at_start": load_avg,
        "wall_s": wall,
        "tokens": toks,
        "throughput_tok_s": toks / wall,
        "latency_p50_s": statistics.median(lat),
        "latency_p95_s": pct(lat, 0.95),
        "per_backend_requests": {
            b: sum(1 for r in reqs if r["backend"] == b) for b in ("metal", "cpu")
        },
        "requests": sorted(reqs, key=lambda r: r["request"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--requests", type=int, default=len(PROMPTS))
    ap.add_argument("--max-tokens", type=int, default=64)
    a = ap.parse_args()
    import llama_cpp

    order = ["M", "C", "MC", "MM"]
    reps = []
    for rep in range(a.reps):
        k = rep % len(order)
        seq = order[k:] + order[:k]
        runs = {}
        for cfg in seq:
            r = run_config(cfg, a.model, a.requests, a.max_tokens)
            runs[cfg] = r
            print(
                f"rep {rep} {cfg:<3} {r['throughput_tok_s']:7.1f} tok/s  wall {r['wall_s']:6.2f}s "
                f"p50 {r['latency_p50_s']:.2f}s p95 {r['latency_p95_s']:.2f}s "
                f"split {r['per_backend_requests']} load {r['load_avg_at_start'][0]:.1f}",
                flush=True,
            )
        # Correctness: same-backend reference from the single-worker configs.
        ref = {
            "metal": {q["request"]: q["text"] for q in runs["M"]["requests"]},
            "cpu": {q["request"]: q["text"] for q in runs["C"]["requests"]},
        }
        mism = [
            {"config": c, "backend": q["backend"], "request": q["request"]}
            for c in ("MC", "MM")
            for q in runs[c]["requests"]
            if q["text"] != ref[q["backend"]][q["request"]]
        ]
        best = max(runs["M"]["throughput_tok_s"], runs["C"]["throughput_tok_s"])
        reps.append(
            {
                "rep": rep,
                "order": seq,
                "runs": runs,
                "mismatches_vs_same_backend_reference": mism,
                "gain_MC_over_best_single": runs["MC"]["throughput_tok_s"] / best - 1.0,
                "gain_MM_over_M": runs["MM"]["throughput_tok_s"] / runs["M"]["throughput_tok_s"] - 1.0,
            }
        )
        print(
            f"rep {rep}: MC vs best single {reps[-1]['gain_MC_over_best_single']*100:+.1f}%  "
            f"MM vs M {reps[-1]['gain_MM_over_M']*100:+.1f}%  mismatches {len(mism)}",
            flush=True,
        )
    out = {
        "schema": "constellation.vector.x1_independent/v1",
        "pilot": True,
        "model": {"path_basename": os.path.basename(a.model), "sha256": sha256(a.model)},
        "llama_cpp_python": llama_cpp.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "macos": platform.mac_ver()[0],
        "protocol": {
            "requests": a.requests,
            "max_tokens": a.max_tokens,
            "reps": a.reps,
            "configs": {k: [b for _, b in v] for k, v in CONFIGS.items()},
            "decoding": "greedy temperature 0 top_k 1 seed 0, n_ctx 1024, reset per request",
        },
        "prompt_sha256": hashlib.sha256("\n".join(PROMPTS).encode()).hexdigest(),
        "reps": reps,
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
