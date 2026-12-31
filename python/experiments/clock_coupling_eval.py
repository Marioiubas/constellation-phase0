#!/usr/bin/env python3
"""Evaluator for results_runtime/clock_coupling_m4/PROTOCOL.md.

Reads raw_1.jsonl and raw_2.jsonl (examples/clock_coupling.rs) and dirty.txt
(one Unix time per line at which the runner saw outside work). Blocks that
overlap outside work are dropped; too few left is an error, never a result.

  ratio = median time after one preparation / median time after another
  share = ln(X / reference) / ln(effect / reference)

Intervals: 99% percentile bootstrap. Whole blocks are resampled within each
process, one draw for every cell, so pairing is kept. Standard library only.
Usage: python3 python/experiments/clock_coupling_eval.py --data DIR [--json out.json]
"""

import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

LO, HI = 0.80, 1.25   # a ratio inside is "no change"
SHARE = 0.5           # a preparation at or above it is "sufficient"
LABELS_OK = 0.95
BLOCKS, MAX_LOST = 30, 3
DIRTY_LAG = 10.0      # ps %CPU lags, so a block also owns the 10 s after it
B, SEED = 10_000, 20261229
OPS = ("add_1M", "matmul_256")
PREPS = {
    "cpu": ("idle", "idle2", "own", "other", "both", "gpu_few", "host_wake", "one_core"),
    "gpu": ("idle", "idle2", "own", "other", "both", "both_full"),
}
COMPARE = {"cold": ("other", "idle"), "warm": ("both", "own")}
LABEL = {"idle": "cold", "other": "cold", "own": "warm", "both": "warm"}

med = statistics.median


class Bad(Exception):
    """The data cannot give a result."""


def load_process(rows, seed, dirty, blocks=BLOCKS):
    """The clean blocks of one process: a list of {(target, op, prep): row}."""
    if not rows or rows[-1]["kind"] != "done":
        raise Bad(f"process {seed} did not finish")
    meta = next(x for x in rows if x["kind"] == "meta")
    if (meta["trial"], meta["seed"], meta["blocks"]) != (False, seed, blocks):
        raise Bad(f"process {seed} did not run with the registered settings")
    span, cells = defaultdict(dict), defaultdict(dict)
    for x in rows:
        if x["kind"] == "mark":
            span[x["phase"], x["block"]][x["edge"]] = x["unix_s"]
        elif x["kind"] == "run":
            if not x["ok"]:
                raise Bad("an output was wrong")
            k = (x["target"], x["op"], x["prep"])
            if k in cells[x["block"]]:
                raise Bad(f"block {x['block']}: {k} appears twice")
            cells[x["block"]][k] = x
    want = {(d, o, p) for d in PREPS for o in OPS for p in PREPS[d]}
    if sorted(cells) != list(range(blocks)) or any(set(c) != want for c in cells.values()):
        raise Bad(f"process {seed}: trials are missing")
    s = span["setup", 0]
    if any(s["begin"] <= t <= s["end"] for t in dirty):
        raise Bad("outside work during the setup")
    hit = lambda s: any(s["begin"] <= t <= s["end"] + DIRTY_LAG for t in dirty)
    clean = [cells[b] for b in range(blocks) if not hit(span["block", b])]
    if len(clean) < blocks - MAX_LOST:
        raise Bad(f"process {seed}: only {len(clean)} clean blocks")
    return clean


def interval(v):
    v = sorted(v)
    return [v[int(0.005 * len(v))], v[min(int(0.995 * len(v)), len(v) - 1)]]


def outside(ci):
    return ci[1] < LO or ci[0] > HI


def inside(ci):
    return LO <= ci[0] and ci[1] <= HI


class Data:
    """Medians per cell, for all blocks and for every bootstrap draw."""

    def __init__(self, processes, b=B, seed=SEED):
        self.rows = [c for p in processes for c in p]
        rng, sizes = random.Random(seed), [len(p) for p in processes]
        t = {k: [math.log(c[k]["device_ms"]) for c in self.rows] for k in self.rows[0]}
        self.point = {k: med(v) for k, v in t.items()}
        self.draws = {k: [] for k in t}
        for _ in range(b):
            idx, start = [], 0
            for n in sizes:
                idx += [start + rng.randrange(n) for _ in range(n)]
                start += n
            for k, v in t.items():
                self.draws[k].append(med([v[i] for i in idx]))

    def ratio(self, dev, op, a, ref):
        x, y = (dev, op, a), (dev, op, ref)
        return {"ratio": math.exp(self.point[x] - self.point[y]), "ci99": interval(
            [math.exp(p - q) for p, q in zip(self.draws[x], self.draws[y])])}

    def share(self, dev, op, prep, effect, ref):
        x, e, r = (dev, op, prep), (dev, op, effect), (dev, op, ref)
        f = lambda x, e, r: (x - r) / (e - r) if e != r else math.nan
        v = [f(*z) for z in zip(self.draws[x], self.draws[e], self.draws[r])]
        if any(math.isnan(z) for z in v):
            raise Bad("a share is undefined")
        ci = interval(v)
        word = "sufficient" if ci[0] >= SHARE else "not sufficient" if ci[1] < SHARE else "unclear"
        return {"share": f(self.point[x], self.point[e], self.point[r]), "ci99": ci, "reading": word}

    def middle(self, dev, prep, f):
        return med([f(c[dev, o, prep]) for c in self.rows for o in OPS])


def device(data, dev):
    """Q1 (CPU) or Q2 (GPU)."""
    failed = []
    ref = {o: {"own/idle": data.ratio(dev, o, "own", "idle"),
               "idle2/idle": data.ratio(dev, o, "idle2", "idle")} for o in OPS}
    if not all(r["own/idle"]["ci99"][1] < LO for r in ref.values()):
        failed.append("own/idle does not show the known warm-up")
    if not all(r["idle2/idle"]["ci99"][0] <= 1 <= r["idle2/idle"]["ci99"][1] for r in ref.values()):
        failed.append("same against same differs")
    rate = {p: statistics.fmean(c[dev, o, p]["label"] == LABEL[p] for c in data.rows for o in OPS)
            for p in LABEL}
    if min(rate.values()) < LABELS_OK:
        failed.append("labels are not as intended")
    comp = {f"{lab} {o}": data.ratio(dev, o, *COMPARE[lab]) for lab in COMPARE for o in OPS}
    cis = [c["ci99"] for c in comp.values()]
    verdict = ("not measured" if failed else "not enough" if any(map(outside, cis))
               else "enough" if all(map(inside, cis)) else "inconclusive")
    return {"verdict": verdict, "failed_checks": failed, "comparisons": comp,
            "controls": ref, "label_rate": rate}


def cause(data, dev, q, lab, preps, failed, read):
    """Q3 or Q4: which preparations reproduce the change under label `lab`."""
    ops = [o for o in OPS if outside(q["comparisons"][f"{lab} {o}"]["ci99"])]
    if q["failed_checks"] or failed:
        return {"reading": "not measured", "failed_checks": q["failed_checks"] + failed}
    if not ops:
        return {"reading": "not asked", "failed_checks": []}
    shares = {o: {p: data.share(dev, o, p, *COMPARE[lab]) for p in preps} for o in ops}
    per_op = {o: read(*(s[p]["reading"] for p in preps)) for o, s in shares.items()}
    one = set(per_op.values())
    return {"reading": one.pop() if len(one) == 1 else "differs by op", "per_op": per_op,
            "shares": shares, "failed_checks": []}


def read_q3(host, gpu):
    return {("sufficient", "not sufficient"): "host activity",
            ("not sufficient", "sufficient"): "GPU activity",
            ("sufficient", "sufficient"): "either is enough"}.get((host, gpu), "not resolved")


def read_q4(full):
    return {"sufficient": "the devices affect each other",
            "not sufficient": "the GPU was underfed"}.get(full, "not resolved")


def evaluate(processes, dirty=(), b=B, blocks=BLOCKS):
    clean = [load_process(rows, i + 1, dirty, blocks) for i, rows in enumerate(processes)]
    d = Data(clean, b)
    q1, q2 = device(d, "cpu"), device(d, "gpu")
    cpu_ms = lambda p: d.middle("cpu", p, lambda r: r["process_cpu_ms"])
    busy = lambda p: d.middle("cpu", p, lambda r: r["gpu_load"]["busy_ms"])
    made = {
        "gpu_few GPU busy / other": busy("gpu_few") / busy("other"),
        "gpu_few process CPU / other": cpu_ms("gpu_few") / cpu_ms("other"),
        "host_wake process CPU / other": cpu_ms("host_wake") / cpu_ms("other"),
        "host_wake wake-ups / other": d.middle("cpu", "host_wake", lambda r: r["host_wakes"])
        / d.middle("cpu", "other", lambda r: r["gpu_load"]["submissions"]),
        "both_full GPU busy share": d.middle(
            "gpu", "both_full", lambda r: r["gpu_load"]["busy_ms"] / r["gpu_load"]["span_ms"]),
    }
    f3 = []
    if made["gpu_few GPU busy / other"] < 0.90 or made["gpu_few process CPU / other"] > 0.50:
        f3.append("gpu_few is not as intended")
    if any(abs(made[f"host_wake {k} / other"] - 1) > 0.25 for k in ("process CPU", "wake-ups")):
        f3.append("host_wake is not as intended")
    f4 = [] if made["both_full GPU busy share"] >= 0.95 else ["both_full is not as intended"]
    per_product = lambda p: d.middle(
        "gpu", p, lambda r: r["gpu_load"]["busy_ms"] / r["gpu_load"]["products"])
    return {
        "clean_blocks": [len(c) for c in clean],
        "q1_cpu": q1, "q2_gpu": q2,
        "q3_cpu_cause": cause(d, "cpu", q1, "cold", ("host_wake", "gpu_few"), f3, read_q3),
        "q4_gpu_cause": cause(d, "gpu", q2, "warm", ("both_full",), f4, read_q4),
        "preparations": made,
        "reported_only": {
            "one_core/idle": {o: d.ratio("cpu", o, "one_core", "idle") for o in OPS},
            "gpu_ms_per_load_product": {p: per_product(p) for p in ("own", "both", "both_full")},
            "median_device_ms": {" ".join(k): math.exp(v) for k, v in sorted(d.point.items())},
            "median_host_ms": {" ".join(k): med([c[k]["host_ms"] for c in d.rows])
                               for k in sorted(d.point)},
        },
    }


def main(argv):
    if "--data" not in argv:
        print(__doc__, file=sys.stderr)
        return 2
    data = Path(argv[argv.index("--data") + 1])
    status = data / "status.txt"
    if not status.exists() or status.read_text().split() != ["COMPLETE"]:
        print(f"error: {data} is not a complete attempt", file=sys.stderr)
        return 2
    rows = [[json.loads(x) for x in (data / f"raw_{p}.jsonl").read_text().splitlines()]
            for p in (1, 2)]
    d = data / "dirty.txt"
    dirty = [float(x.split()[0]) for x in d.read_text().splitlines()] if d.exists() else []
    try:
        out = evaluate(rows, dirty)
    except Bad as e:
        print(f"not measured: {e}", file=sys.stderr)
        return 1
    if "--json" in argv:
        Path(argv[argv.index("--json") + 1]).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "reported_only"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
