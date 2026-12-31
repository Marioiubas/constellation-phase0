#!/usr/bin/env python3
"""Evaluator for results_runtime/speed_label_m4/PROTOCOL.md.

Reads raw_1.jsonl and raw_2.jsonl (examples/speed_label.rs) and dirty.txt (one
Unix time per line at which the runner saw outside work). Blocks that overlap
outside work are dropped; too few left is an error, never a result.

Each rule says fast or slow before a timed launch. Error rate = share of loaded
trials where the launch was the other one. Gain = error rate of the current
label minus that of the rule, on the same trials.

Intervals: 99% percentile bootstrap over whole blocks within each process.
Standard library only.
Usage: python3 python/experiments/speed_label_eval.py --data DIR [--json out.json]
"""

import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

GAIN, ERROR = 0.05, 0.10  # Q1 and Q2 limits
EXPIRY = 0.150            # s without a launch after which `speed` says slow
LAST = 3                  # submissions `speed` looks at
WORK = 0.150              # s of warm-speed work after which `work` says fast
MIN_CONTRAST = 2.0        # cold / warm reference
MIN_SHARE = 0.15          # of fast, and of slow, launches: above ERROR
MIN_BUSY = 0.95           # GPU busy share in the `full` loads
BLOCKS, MAX_LOST = 30, 3
DIRTY_LAG = 10.0          # ps %CPU lags, so a block also owns the 10 s after it
B, SEED = 10_000, 20261229
OPS = ("add_1M", "matmul_256")
LOAD_OPS = ("matmul_512", "add_4M")
IDLE = ("idle", "idle2")
LOADED = ("own", "short", "both", "full", "full_20", "full_100", "full_300", "own_add", "both_add")
NOW = ("now", "now_each")
NEW = ("speed", "work")


class Bad(Exception):
    """The data cannot give a result."""


class Heat:
    """constellation-core's `Heat`; `credit` is what a busy interval adds."""

    def __init__(self, params, threshold=None):
        self.p, self.threshold = params, threshold or params["threshold"]
        self.h, self.at, self.last = 0.0, -math.inf, -math.inf

    def idle_until(self, t):
        if t > self.at:
            if self.h > 0:
                self.h = max(self.h - self.p["leak"] * (t - self.at), 0.0)
            self.at = t

    def busy(self, busy, end, credit=None):
        start = end - busy
        self.idle_until(start)
        fresh = min(max(end - max(self.at, start), 0.0), busy)
        if credit is not None:
            fresh *= credit / busy
        self.h = min(self.h + fresh, self.p["cap"])
        self.at, self.last = max(end, self.at), max(end, self.last)

    def label(self, t):
        self.idle_until(t)
        if self.h < self.threshold:
            return "cold"
        return "cooling" if self.at - self.last >= self.p["settle"] else "warm"


def replay(rows):
    """Adds each rule's answer and the truth to every timed row, in order."""
    params = next(x for x in rows if x["kind"] == "meta")["heat"]
    ref = {x["op"]: x for x in rows if x["kind"] == "ref"}
    if set(ref) != set(OPS + LOAD_OPS):
        raise Bad("reference times are missing")
    middle = {o: math.sqrt(r["cold_ms"] * r["warm_ms"]) for o, r in ref.items()}
    now, work = Heat(params), Heat(params, WORK)
    for x in rows:
        if x["kind"] != "run":
            continue
        load, fast = x.get("load"), False
        if load:
            now.busy(load["busy_s"], load["end_s"])
            done = load["submissions"] * load["per"] * ref[load["op"]]["warm_ms"] / 1e3
            work.busy(load["busy_s"], load["end_s"], done)
            fast = (statistics.median(load["tail_ms"][-LAST:]) < middle[load["op"]]
                    and x["at_s"] - load["end_s"] < EXPIRY)
        if now.label(x["at_s"]) != x["label"]:
            raise Bad("the recomputed label differs from the runtime's")
        x["says"] = {"now": x["label"] != "cold", "now_each": x["label_each"] != "cold",
                     "speed": fast, "work": work.label(x["at_s"]) != "cold"}
        x["fast"] = x["device_s"] * 1e3 < middle[x["op"]]
        now.busy(x["device_s"], x["end_s"])
        work.busy(x["device_s"], x["end_s"], ref[x["op"]]["warm_ms"] / 1e3)
    return {o: r["cold_ms"] / r["warm_ms"] for o, r in ref.items()}


def load_process(rows, seed, dirty, blocks=BLOCKS):
    """The clean blocks of one process, {(op, prep): row}, and its references."""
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
            k = (x["op"], x["prep"])
            if k in cells[x["block"]]:
                raise Bad(f"block {x['block']}: {k} appears twice")
            cells[x["block"]][k] = x
    want = {(o, p) for o in OPS for p in IDLE + LOADED}
    if sorted(cells) != list(range(blocks)) or any(set(c) != want for c in cells.values()):
        raise Bad(f"process {seed}: trials are missing")
    s = span["setup", 0]
    if any(s["begin"] <= t <= s["end"] for t in dirty):
        raise Bad("outside work during the setup")
    contrast = replay(rows)
    hit = lambda s: any(s["begin"] <= t <= s["end"] + DIRTY_LAG for t in dirty)
    clean = [cells[b] for b in range(blocks) if not hit(span["block", b])]
    if len(clean) < blocks - MAX_LOST:
        raise Bad(f"process {seed}: only {len(clean)} clean blocks")
    return clean, contrast


class Data:
    """Means over blocks, for all of them and for every bootstrap draw."""

    def __init__(self, processes, b=B, seed=SEED):
        self.rows = [c for p in processes for c in p]
        rng, sizes = random.Random(seed), [len(p) for p in processes]
        self.idx = []
        for _ in range(b):
            i, start = [], 0
            for n in sizes:
                i += [start + rng.randrange(n) for _ in range(n)]
                start += n
            self.idx.append(i)

    def mean(self, f):
        """Mean of `f(block)` and its 99% interval."""
        v = [f(c) for c in self.rows]
        d = sorted(sum(v[i] for i in idx) / len(idx) for idx in self.idx)
        ci = [d[int(0.005 * len(d))], d[min(int(0.995 * len(d)), len(d) - 1)]]
        return {"mean": sum(v) / len(v), "ci99": ci}

    def error(self, ops, rule, minus=None):
        """Error rate of `rule`, or the rate of `minus` less that of `rule`."""
        wrong = lambda x, r: x["says"][r] != x["fast"]
        n = len(ops) * len(LOADED)
        return self.mean(lambda c: sum(
            (wrong(c[o, p], minus) if minus else 0) - wrong(c[o, p], rule) for o in ops
            for p in LOADED) / n * (1 if minus else -1))


def above(ci, limit):
    return "yes" if ci[0] > limit else "no" if ci[1] < limit else "inconclusive"


def judge(data, op, rule):
    gains = {n: data.error((op,), rule, minus=n) for n in NOW}
    each = [above(g["ci99"], GAIN) for g in gains.values()]
    err = data.error((op,), rule)
    return {"q1_better": "yes" if set(each) == {"yes"} else "no" if "no" in each else "inconclusive",
            "q2_good_enough": "yes" if err["ci99"][1] <= ERROR else
            "no" if err["ci99"][0] > ERROR else "inconclusive",
            "error_rate": err, "gain_over": gains}


def read_q3(q2):
    return {("yes", "yes"): "one label serves both", ("yes", "no"): "one label is not enough",
            ("no", "yes"): "one label is not enough"}.get(q2, "not resolved")


def evaluate(processes, dirty=(), b=B, blocks=BLOCKS):
    loaded = [load_process(rows, i + 1, dirty, blocks) for i, rows in enumerate(processes)]
    clean, contrast = [x[0] for x in loaded], [x[1] for x in loaded]
    d = Data(clean, b)
    busy = statistics.median(c[o, p]["load"]["busy_s"] / c[o, p]["load"]["span_s"]
                             for c in d.rows for o in OPS for p in LOADED if p.startswith("full"))
    void = [] if busy >= MIN_BUSY else ["the GPU was not kept busy in `full`"]
    void += [f"{o}: cold and warm are too close" for o in LOAD_OPS
             if min(c[o] for c in contrast) < MIN_CONTRAST]
    ops = {}
    for o in OPS:
        share = statistics.fmean(c[o, p]["fast"] for c in d.rows for p in LOADED)
        same = d.mean(lambda c: c[o, "idle2"]["fast"] - c[o, "idle"]["fast"])
        failed = void + [w for bad, w in (
            (min(c[o] for c in contrast) < MIN_CONTRAST, "cold and warm are too close"),
            (not MIN_SHARE <= share <= 1 - MIN_SHARE, "almost all launches had the same speed"),
            (not same["ci99"][0] <= 0 <= same["ci99"][1], "same against same differs")) if bad]
        rules = {r: judge(d, o, r) for r in NEW}
        if failed:
            for r in rules.values():
                r["q1_better"] = r["q2_good_enough"] = "not measured"
        ops[o] = {"failed_checks": failed, "fast_share": share, "idle2 - idle": same, "rules": rules,
                  "current_error_rate": {n: d.error((o,), n) for n in NOW}}
    verdicts = {r: {o: ops[o]["rules"][r] for o in OPS} for r in NEW}
    passed = [r for r in NEW if all(v["q1_better"] == v["q2_good_enough"] == "yes"
                                    for v in verdicts[r].values())]
    diff = d.error(OPS, "speed", minus="work")
    named = passed[0] if len(passed) == 1 else None
    if len(passed) == 2:
        named = "work" if diff["ci99"][1] < 0 else "speed"
    count = lambda o, p, f: sum(map(f, (c[o, p] for c in d.rows)))
    return {
        "clean_blocks": [len(c) for c in clean], "ops": ops,
        "q3_one_label": {r: read_q3(tuple(verdicts[r][o]["q2_good_enough"] for o in OPS)) for r in NEW},
        "candidate": named,
        "reported_only": {
            "work_minus_speed_error": diff, "full_busy_share": busy, "cold_over_warm": contrast,
            "per_preparation": {f"{o} {p}": {
                "n": len(d.rows), "fast": count(o, p, lambda x: x["fast"]),
                "median_ms": statistics.median(c[o, p]["device_s"] * 1e3 for c in d.rows),
                **{r: {"said_fast_was_slow": count(o, p, lambda x: x["says"][r] and not x["fast"]),
                       "said_slow_was_fast": count(o, p, lambda x: x["fast"] and not x["says"][r])}
                   for r in NOW + NEW}} for o in OPS for p in IDLE + LOADED},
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
