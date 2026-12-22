#!/usr/bin/env python3
"""Offload-admission sweep: does the net-margin rule decide correctly?

For each problem size n, a two-branch graph

    y = relu(A @ B) + softmax_rows(C @ D)          (all n x n)

is planned three ways on the same runtime:

* ``auto``:   the production rule. The scheduler compares the best
  single-device baseline against a HEFT heterogeneous plan and admits the
  offload only if LCB(T_saved - T_secondary - T_transfer - T_sync -
  T_redundant) > delta (the Phase 0 net-margin rule).
* ``single``: everything on the baseline device chosen by ``auto``.
* ``hetero``: forced heterogeneous placement (at least two devices).

Both ``single`` and ``hetero`` are then executed ``--repeats`` times and the
median wall time is measured. The *measured* net margin is
``median(single) - median(hetero)``. A decision is scored "consistent" when
admit == (measured margin > delta). Predicted vs measured margins and the
per-node cost-model prediction error (MAPE) are written to JSON.

Every execution is checked against the CPU reference oracle.

    .venv/bin/python python/experiments/admission_sweep.py \
        --sizes 8,32,96,192,320 --virtual-cpus slow:3 --out admission_sweep.json

This is a measurement script: it reports what happened on this machine; it
does not assert that the rule is right.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # python/ (package source) when run from a checkout

import constellation as cst  # noqa: E402


def two_branch(n: int) -> cst.Graph:
    g = cst.Graph()
    a, b = g.input("a", (n, n)), g.input("b", (n, n))
    c, d = g.input("c", (n, n)), g.input("d", (n, n))
    g.output((a @ b).relu() + (c @ d).softmax_rows(), "y")
    return g


def _median_run(rt: cst.Runtime, g: cst.Graph, inputs: dict, ref: Any, mode: str, repeats: int) -> dict[str, Any]:
    walls: list[float] = []
    mapes: list[float] = []
    devices: set[int] = set()
    worst = 0.0
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = rt.run(g, inputs, mode=mode, as_numpy=False)
        walls.append(time.perf_counter() - t0)
        worst = max(worst, cst.max_abs_diff(res.outputs["y"], ref))
        devices.update(res.devices_used)
        m = res.node_prediction_mape()
        if m is not None:
            mapes.append(m)
    return {
        "median_wall_s": statistics.median(walls),
        "walls_s": walls,
        "devices": sorted(devices),
        "node_mape": statistics.median(mapes) if mapes else None,
        "max_abs_err": worst,
    }


#: Largest accepted |output - reference|; the pytest run uses the same bound.
MAX_ABS_ERR = 1e-3


def sweep_size(rt: cst.Runtime, n: int, repeats: int, seed: int = 7) -> dict[str, Any]:
    g = two_branch(n)
    inputs = {k: cst.test_data((n, n), seed + i, as_numpy=False) for i, k in enumerate("abcd")}
    ref = cst.reference_run(g, inputs, as_numpy=False)["y"]
    auto = rt.plan(g, mode="auto")
    dec = auto["decision"]
    base_dev = auto["baseline"]["device"]
    hetero_plan = rt.plan(g, mode="hetero")
    single = _median_run(rt, g, inputs, ref, f"single:{base_dev}", repeats)
    hetero = _median_run(rt, g, inputs, ref, "hetero", repeats)
    measured_margin = single["median_wall_s"] - hetero["median_wall_s"]
    threshold = float(dec["threshold"])
    return {
        "n": n,
        "flops": g.flops(),
        "decision": {
            "admitted": bool(dec["admitted"]),
            "reason": dec["reason"],
            "net_mean_s": dec["net_mean"],
            "net_lcb_s": dec["net_lcb"],
            "threshold_s": threshold,
        },
        "baseline_device": base_dev,
        "predicted": {
            "baseline_makespan_s": auto["baseline"]["makespan"]["mean"],
            "hetero_makespan_s": hetero_plan["makespan"]["mean"],
            "hetero_devices": sorted({p["device"] for p in hetero_plan["placements"]}),
        },
        "measured": {"single": single, "hetero": hetero, "net_margin_s": measured_margin},
        "consistent": bool(dec["admitted"]) == (measured_margin > threshold),
    }


def run_sweep(rt: cst.Runtime, sizes: list[int], repeats: int = 3, calibrate: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    calib = rt.calibrate(quick=True) if calibrate else None
    rows = [sweep_size(rt, n, repeats) for n in sizes]
    consistent = sum(1 for r in rows if r["consistent"])
    return {
        "experiment": "admission_sweep",
        "version": cst.__version__,
        "machine": {"platform": platform.platform(), "python": platform.python_version()},
        "devices": [
            {k: d[k] for k in ("id", "name", "backend", "kind", "unified_memory")} for d in rt.devices()
        ],
        "calibrated": calib is not None,
        "repeats": repeats,
        "rows": rows,
        "summary": {
            "sizes": len(rows),
            "admitted": sum(1 for r in rows if r["decision"]["admitted"]),
            "consistent": consistent,
            "consistency_rate": consistent / len(rows) if rows else None,
            "max_abs_err": max((max(r["measured"]["single"]["max_abs_err"], r["measured"]["hetero"]["max_abs_err"])
                                for r in rows), default=0.0),
        },
        "cost_report": rt.cost_report(),
        "wall_time_s": time.perf_counter() - t0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sizes", default="8,32,96,192", help="comma list of matrix edge sizes")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--virtual-cpus", default="slow:3", help="CpuConfig spec for throttled devices ('' for none)")
    ap.add_argument("--only-backends", default="", help="comma list, e.g. metal,cpu")
    ap.add_argument("--no-calibrate", action="store_true")
    ap.add_argument("--out", default="admission_sweep.json")
    args = ap.parse_args(argv)
    opts: dict[str, Any] = {"virtual_cpus": args.virtual_cpus}
    if args.only_backends:
        opts["only_backends"] = [s.strip() for s in args.only_backends.split(",") if s.strip()]
    rt = cst.Runtime(**opts)
    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    result = run_sweep(rt, sizes, args.repeats, calibrate=not args.no_calibrate)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"devices: {[(d['id'], d['name'], d['backend']) for d in result['devices']]}")
    print(f"{'n':>6} {'admit':>6} {'reason':>12} {'pred_net_ms':>12} {'meas_net_ms':>12} {'consistent':>10}")
    for r in result["rows"]:
        print(f"{r['n']:>6} {str(r['decision']['admitted']):>6} {r['decision']['reason']:>12} "
              f"{r['decision']['net_mean_s'] * 1e3:>12.3f} {r['measured']['net_margin_s'] * 1e3:>12.3f} "
              f"{str(r['consistent']):>10}")
    s = result["summary"]
    print(f"consistent {s['consistent']}/{s['sizes']}; max abs err {s['max_abs_err']:.3g}; wrote {args.out}")
    if not s["max_abs_err"] < MAX_ABS_ERR:  # NaN fails too
        print(f"WRONG RESULT: max abs err {s['max_abs_err']:.3g} >= {MAX_ABS_ERR}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
