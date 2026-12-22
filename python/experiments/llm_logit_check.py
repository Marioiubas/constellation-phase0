"""Phase A numerical check: cross-backend logit agreement (teacher-forced).

Exact text equality across backends is the wrong correctness gate: greedy
decoding amplifies tiny float differences at near-tie tokens into a different
continuation. This script instead feeds the SAME token sequence to every
backend in one batched eval and compares the next-token logits at every
generated position:

  * max / mean |logit_a - logit_b|
  * KL(p_ref || p_other) of the softmax distributions
  * top-1 agreement, and for each disagreement the top-1/top-2 margin on both
    sides (reported raw; no threshold separates a near-tie from a kernel bug)
  * within-backend repeatability (same backend, two evals, exact compare)

Reference sequence: the prompt plus a greedy continuation produced by the
first backend listed.

Output schema: "constellation.llm_logit_check/v1".
"""

from __future__ import annotations

import argparse
import gc
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from llm_baseline import PROMPT, sha256  # noqa: E402

N_GPU = {"metal": -1, "cpu": 0}


def load(model: str, backend: str):
    from llama_cpp import Llama

    return Llama(
        model_path=model,
        n_gpu_layers=N_GPU[backend],
        n_ctx=1024,
        n_batch=512,
        logits_all=True,
        seed=0,
        verbose=False,
    )


def greedy_sequence(llm, prompt_tokens: list[int], max_tokens: int) -> list[int]:
    llm.reset()
    llm.eval(prompt_tokens)
    seq = list(prompt_tokens)
    eos = llm.token_eos()
    for _ in range(max_tokens):
        nxt = int(np.argmax(llm.scores[llm.n_tokens - 1]))
        if nxt == eos:
            break
        seq.append(nxt)
        llm.eval([nxt])
    return seq


def batched_logits(llm, seq: list[int]) -> np.ndarray:
    llm.reset()
    llm.eval(seq)
    return np.array(llm.scores[: len(seq)], dtype=np.float64)


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def compare(ref: np.ndarray, oth: np.ndarray) -> dict:
    d = np.abs(ref - oth)
    p, q = softmax(ref), softmax(oth)
    kl = np.sum(p * (np.log(p + 1e-30) - np.log(q + 1e-30)), axis=-1)
    a_ref, a_oth = ref.argmax(-1), oth.argmax(-1)
    srt_ref = np.sort(ref, axis=-1)
    srt_oth = np.sort(oth, axis=-1)
    margin_ref = srt_ref[:, -1] - srt_ref[:, -2]
    margin_oth = srt_oth[:, -1] - srt_oth[:, -2]
    disagree = []
    for i in np.nonzero(a_ref != a_oth)[0]:
        disagree.append(
            {
                "position": int(i),
                "ref_top1": int(a_ref[i]),
                "other_top1": int(a_oth[i]),
                "ref_margin": float(margin_ref[i]),
                "other_margin": float(margin_oth[i]),
                # No "near-tie" flag against this: a flip implies
                # ref_margin + other_margin <= 2 * max_abs_diff_at_pos.
                "max_abs_diff_at_pos": float(d[i].max()),
            }
        )
    return {
        "positions": int(ref.shape[0]),
        "max_abs_logit_diff": float(d.max()),
        "mean_abs_logit_diff": float(d.mean()),
        "p99_per_position_max_abs_diff": float(np.percentile(d.max(-1), 99)),
        "kl_mean": float(kl.mean()),
        "kl_max": float(kl.max()),
        "top1_agreement": float((a_ref == a_oth).mean()),
        "min_ref_margin": float(margin_ref.min()),
        "disagreements": disagree,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--backends", default="metal,cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    backends = a.backends.split(",")

    llm = load(a.model, backends[0])
    prompt_tokens = llm.tokenize(PROMPT.encode(), add_bos=True, special=True)
    seq = greedy_sequence(llm, prompt_tokens, a.max_tokens)
    del llm
    gc.collect()
    start = len(prompt_tokens) - 1  # logits at start predict the first generated token
    end = len(seq) - 1

    logits, repeat = {}, {}
    for b in backends:
        llm = load(a.model, b)
        l1 = batched_logits(llm, seq)[start:end]
        l2 = batched_logits(llm, seq)[start:end]
        logits[b] = l1
        repeat[b] = {
            "bit_identical": bool(np.array_equal(l1, l2)),
            "max_abs_diff": float(np.abs(l1 - l2).max()),
        }
        del llm
        gc.collect()
        print(f"[{b}] evaluated {end - start} positions; repeat identical={repeat[b]['bit_identical']}")

    ref = backends[0]
    comparisons = {f"{ref}_vs_{b}": compare(logits[ref], logits[b]) for b in backends[1:]}
    for k, v in comparisons.items():
        print(
            f"[{k}] max|dlogit| {v['max_abs_logit_diff']:.4f} mean {v['mean_abs_logit_diff']:.5f} "
            f"KL mean {v['kl_mean']:.2e} max {v['kl_max']:.2e} top1 agree {v['top1_agreement']:.4f} "
            f"disagreements {len(v['disagreements'])}"
            + "".join(f" [pos {d['position']}: margins {d['ref_margin']:.3f}/{d['other_margin']:.3f}]"
                      for d in v["disagreements"])
        )

    out = {
        "schema": "constellation.llm_logit_check/v1",
        "model": {"path": a.model, "sha256": sha256(a.model)},
        "reference_backend": ref,
        "prompt_tokens": len(prompt_tokens),
        "generated_tokens": len(seq) - len(prompt_tokens),
        "repeatability": repeat,
        "comparisons": comparisons,
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
