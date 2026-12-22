"""Offline converters from Constellation evidence to formats other engines read.

Standard library only. Each converter reads files and writes one file; none
imports the runtime, calls a device or touches another repository. They are
the Constellation side of three integration interfaces
(docs/vector/interfaces/):

* ``codeproof``: capability exports -> CodeProof acceptance report (schema
  1.x). Every check is ``kind: observed``, ``verdict: info``: Constellation
  reports measurements and never judges its own evidence; a CodeProof policy
  decides.
* ``sim-table``: one capability export -> a flat CSV of integer nanoseconds that
  a deterministic simulation engine can read without a JSON parser.
* ``coverage``: a NeuralSurgeon workload profile + a capability export -> how
  much of the workload the measured capability speaks to at all.

Usage:
  python cst_interfaces.py codeproof EXPORT.json [EXPORT.json ...] -o report.json
  python cst_interfaces.py sim-table EXPORT.json -o table.csv
  python cst_interfaces.py coverage PROFILE.json EXPORT.json -o coverage.json
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import io
import json
import math
import os
import sys
from typing import Any

CAPABILITY_SCHEMA = "constellation.capability_export/v1"
PROFILE_SCHEMA = "constellation.workload_profile/v1"
COVERAGE_SCHEMA = "constellation.workload_coverage/v1"
SIM_TABLE_SCHEMA = "constellation.sim_calibration_table/v1"
ACCEPTANCE_SCHEMA_VERSION = "1.0.0"

#: Ops the runtime implements (crates/constellation-core/src/op.rs).
OPS = (
    "matmul", "add", "mul", "scale", "saxpy", "relu", "softmax_rows",
    "reduce_sum", "copy", "fill",
)
#: Element types the runtime implements (types.rs: DType::F32 only).
DTYPES = ("f32",)
#: Fitted link latencies below this are reported as unresolved (export rule 4).
#: A convention of this converter, not a measured resolution limit.
LATENCY_RESOLUTION_S = 1e-6


class InterfaceError(ValueError):
    """Input that does not match the interface it claims."""


# -- shared -------------------------------------------------------------------

def load_export(path: str) -> tuple[dict[str, Any], str]:
    """Read a capability export; return it with the sha256 of its bytes."""
    raw = open(path, "rb").read()
    doc = _parse(path, raw)
    if doc.get("schema") != CAPABILITY_SCHEMA:
        raise InterfaceError(
            f"{path}: schema {doc.get('schema')!r}, expected {CAPABILITY_SCHEMA!r}")
    return doc, "sha256:" + hashlib.sha256(raw).hexdigest()


def _parse(path: str, raw: bytes) -> dict[str, Any]:
    """Strict JSON object: finite numbers only (``1e999`` parses to inf)."""
    try:
        doc = json.loads(raw, parse_constant=_reject_constant, parse_float=_finite)
    except InterfaceError as err:
        raise InterfaceError(f"{path}: {err}") from None
    except ValueError as err:
        raise InterfaceError(f"{path}: not valid JSON: {err}") from None
    if not isinstance(doc, dict):
        raise InterfaceError(f"{path}: expected a JSON object")
    return doc


def _finite(text: str) -> float:
    v = float(text)
    return v if math.isfinite(v) else _reject_constant(text)


def calibration_failures(export: dict[str, Any]) -> list[str]:
    """Devices the export could not calibrate; their data is absent."""
    return [str(f) for f in export["calibration"].get("failures") or []]


def _reject_constant(name: str) -> Any:
    raise InterfaceError(f"non-finite number {name} is not allowed")


def device_labels(export: dict[str, Any]) -> dict[str, str]:
    """Short, stable labels for device keys: ``metal0``, ``cuda1``, ``cpu``.

    GPUs use their ComputeMesh index (the join key); devices without one use
    the backend name, with ``-2``, ``-3`` … appended on collision in export
    order."""
    out: dict[str, str] = {}
    used: set[str] = set()
    for d in export["devices"]:
        idx = d.get("computemesh_gpu_index")
        base = f"{d['backend']}{idx}" if idx is not None else d["backend"]
        label, n = base, 1
        while label in used:
            n += 1
            label = f"{base}-{n}"
        used.add(label)
        out[d["key"]] = label
    return out


def _group_key(c: dict[str, Any], labels: dict[str, str]) -> tuple:
    return (labels[c["device"]], c["op"], c["m"], c["n"], c["k"], c["state"])


# -- CodeProof ---------------------------------------------------------------

def to_codeproof(exports: list[tuple[str, dict[str, Any], str]],
                 generated_at: str) -> dict[str, Any]:
    """Build a CodeProof acceptance report (schema 1.x) from one or more
    capability exports of the same node.

    One ``observed`` check per (device, op, size, clock state) and per link
    direction. With several exports each check carries the low and high value
    across them and their ratio (``median_spread``, ``bandwidth_spread``), so
    a policy can require run-to-run stability (export rule 6). Verdicts are
    all ``info``."""
    if not exports:
        raise InterfaceError("need at least one export")
    first = exports[0][1]
    for path, e, _ in exports[1:]:
        if (e["node"], [d["key"] for d in e["devices"]]) != (
                first["node"], [d["key"] for d in first["devices"]]):
            raise InterfaceError(f"{path}: different node or devices than the first export")
    labels = device_labels(first)

    compute: dict[tuple, list[dict[str, Any]]] = {}
    links: dict[tuple, list[dict[str, Any]]] = {}
    for _, e, _ in exports:
        for c in e["calibration"]["compute"]:
            compute.setdefault(_group_key(c, labels), []).append(c)
        for ln in e["calibration"]["links"]:
            if ln["measured"]:
                links.setdefault((labels[ln["device"]], ln["direction"]), []).append(ln)

    n_exp = len(exports)
    checks: list[dict[str, Any]] = []
    for key in sorted(compute):
        label, op, m, n, k, state = key
        cs = compute[key]
        meds = [c["median_s"] for c in cs]
        checks.append({
            "id": f"constellation.compute.{label}.{op}.{m}x{n}x{k}.{state}",
            "title": f"{op} {m}x{n}x{k} on {label}, {state}",
            "kind": "observed",
            "verdict": "info",
            "measurements": {
                "exports": float(len(cs)),
                "exports_expected": float(n_exp),
                "samples_total": float(sum(c["samples"] for c in cs)),
                "median_s_lo": min(meds),
                "median_s_hi": max(meds),
                "median_spread": max(meds) / min(meds),
                "p90_over_p10_max": max(c["p90_s"] / c["p10_s"] for c in cs),
            },
            "attributes": {"device": label, "op": op, "state": state},
        })
    for key in sorted(links):
        label, direction = key
        bw = [ln["bandwidth_bytes_per_s"] for ln in links[key]]
        checks.append({
            "id": f"constellation.link.{label}.{direction}",
            "title": f"{direction} staging bandwidth on {label}",
            "kind": "observed",
            "verdict": "info",
            "measurements": {
                "exports": float(len(bw)),
                "exports_expected": float(n_exp),
                "bandwidth_lo": min(bw),
                "bandwidth_hi": max(bw),
                "bandwidth_spread": max(bw) / min(bw),
            },
            "attributes": {"device": label, "direction": direction},
        })

    commits = sorted({e["producer"].get("source_commit") or "unknown" for _, e, _ in exports})
    gpus = ",".join(d["name"] for d in first["devices"] if d.get("computemesh_gpu_index") is not None)
    node = first["node"]
    limitations = list(first.get("validity", []))
    limitations += [
        "Every check is observed with verdict info: Constellation reports measurements and does "
        "not judge them; acceptance belongs to the policy that reads this report.",
        f"Built from {n_exp} export(s). One export is one draw; spreads need at least two.",
        "Unsealed: integrity grade is unverified until the report is sealed.",
    ]
    limitations += [
        f"Calibration failed in {os.path.basename(p)}, so its checks are missing: {f}"
        for p, e, _ in exports for f in calibration_failures(e)
    ]
    return {
        "schema_version": ACCEPTANCE_SCHEMA_VERSION,
        "tool_version": f"constellation-interfaces {first['producer'].get('version', '?')}",
        "generated_at": generated_at,
        "subject": {
            "kind": "infrastructure",
            "name": f"constellation-node/{node['os']}-{node['arch']}" + (f"/{gpus}" if gpus else ""),
            "version": "+".join(commits),
        },
        "verdict": "info",
        "checks": checks,
        "sources": [
            {"kind": CAPABILITY_SCHEMA, "path": os.path.basename(p), "digest": d}
            for p, _, d in exports
        ],
        "limitations": limitations,
    }


# -- simulation calibration table --------------------------------------------

SIM_TABLE_COLUMNS = (
    "row", "device", "op", "m", "n", "k", "state", "samples",
    "min_ns", "p10_ns", "median_ns", "p90_ns", "max_ns",
    "bandwidth_bps", "latency_ns",
)


def _ns(seconds: float) -> int:
    return int(round(seconds * 1e9))


def to_sim_table(export: dict[str, Any], digest: str) -> str:
    """Flatten one export into CSV text: integer nanoseconds and integer bytes
    per second, sorted rows, ``#`` header lines. Deterministic for a given
    export. Empty cells mean "not applicable" or, for ``latency_ns``,
    "below resolution"."""
    labels = device_labels(export)
    cal = export["calibration"]
    rows: list[list[Any]] = []
    for c in cal["compute"]:
        rows.append(["compute", labels[c["device"]], c["op"], c["m"], c["n"], c["k"],
                     c["state"], c["samples"], _ns(c["min_s"]), _ns(c["p10_s"]),
                     _ns(c["median_s"]), _ns(c["p90_s"]), _ns(c["max_s"]), "", ""])
    for ln in cal["links"]:
        if not ln["measured"]:
            continue
        lat = ln["latency_s"]
        rows.append(["link", labels[ln["device"]], ln["direction"], "", "", "", "", "",
                     "", "", "", "", "", int(round(ln["bandwidth_bytes_per_s"])),
                     _ns(lat) if lat >= LATENCY_RESOLUTION_S else ""])
    for s in cal["sync"]:
        rows.append(["sync", labels[s["device"]], "", "", "", "", "", s["samples"],
                     "", "", _ns(s["median_s"]), "", "", "", ""])
    rows.sort(key=lambda r: tuple(str(x).zfill(12) if isinstance(x, int) else str(x) for x in r))

    buf = io.StringIO()
    buf.write(f"# schema: {SIM_TABLE_SCHEMA}\n")
    buf.write(f"# source: {CAPABILITY_SCHEMA} {digest}\n")
    buf.write(f"# source_commit: {export['producer'].get('source_commit') or 'unknown'}\n")
    for key, label in labels.items():
        buf.write(f"# device {label} = {key}\n")
    for f in calibration_failures(export):
        buf.write(f"# calibration failed, rows missing: {' '.join(f.split())}\n")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(SIM_TABLE_COLUMNS)
    w.writerows(rows)
    return buf.getvalue()


# -- NeuralSurgeon workload coverage -------------------------------------------

def check_profile(p: dict[str, Any]) -> None:
    if p.get("schema") != PROFILE_SCHEMA:
        raise InterfaceError(f"schema {p.get('schema')!r}, expected {PROFILE_SCHEMA!r}")
    if not isinstance(p.get("ops"), list):
        raise InterfaceError("ops must be a list")
    for i, o in enumerate(p["ops"]):
        for f in ("op", "m", "n", "k", "dtype", "count"):
            if f not in o:
                raise InterfaceError(f"ops[{i}] lacks {f}")
        for f in ("m", "n", "k", "count"):
            if not isinstance(o[f], int) or isinstance(o[f], bool) or o[f] < 1:
                raise InterfaceError(f"ops[{i}].{f} must be a positive integer")
        t = o.get("self_time_s")
        if t is not None and (not isinstance(t, (int, float)) or t < 0):
            raise InterfaceError(f"ops[{i}].self_time_s must be a non-negative number")
    other = p.get("other_time_s")
    if other is not None and (not isinstance(other, (int, float)) or other < 0):
        raise InterfaceError("other_time_s must be a non-negative number")


def coverage(profile: dict[str, Any], export: dict[str, Any], digest: str) -> dict[str, Any]:
    """Classify each profiled op against what the export measured.

    * ``measured``: this exact (op, m, n, k) was measured on the device.
    * ``within_range``: same op, element volume m*n*k inside the measured
      range; the runtime would interpolate, which is a prediction, not a
      measurement.
    * ``outside_range``: same op, volume outside the measured range.
    * ``unmeasured``: implemented, but the export has no measurement of the op
      on this device (for example, its calibration failed).
    * ``unsupported``: an op or dtype the runtime does not implement.

    Shares are by self time when every entry has ``self_time_s`` (with
    ``other_time_s`` counted as unmapped), else by call count."""
    check_profile(profile)
    labels = device_labels(export)
    measured: dict[tuple[str, str], set[tuple[int, int, int]]] = {}
    for c in export["calibration"]["compute"]:
        measured.setdefault((labels[c["device"]], c["op"]), set()).add((c["m"], c["n"], c["k"]))

    by_time = all(o.get("self_time_s") is not None for o in profile["ops"])
    weight_of = (lambda o: float(o["self_time_s"])) if by_time else (lambda o: float(o["count"]))
    unmapped = float(profile.get("other_time_s") or 0.0) if by_time else 0.0
    total = sum(weight_of(o) for o in profile["ops"]) + unmapped

    devices = []
    for label in sorted(set(labels.values())):
        shares = {"measured": 0.0, "within_range": 0.0, "outside_range": 0.0,
                  "unmeasured": 0.0, "unsupported": 0.0, "unmapped": unmapped}
        entries = []
        for o in profile["ops"]:
            dims = (o["m"], o["n"], o["k"])
            have = measured.get((label, o["op"]), set())
            if o["op"] not in OPS or o["dtype"] not in DTYPES:
                cls = "unsupported"
            elif not have:
                cls = "unmeasured"
            elif dims in have:
                cls = "measured"
            else:
                vols = [a * b * c for a, b, c in have]
                vol = dims[0] * dims[1] * dims[2]
                cls = "within_range" if min(vols) <= vol <= max(vols) else "outside_range"
            shares[cls] += weight_of(o)
            entries.append({"op": o["op"], "m": o["m"], "n": o["n"], "k": o["k"],
                            "dtype": o["dtype"], "class": cls})
        devices.append({
            "device": label,
            "share": {k: (v / total if total > 0 else 0.0) for k, v in shares.items()},
            "entries": entries,
        })
    return {
        "schema": COVERAGE_SCHEMA,
        "weighted_by": "self_time" if by_time else "count",
        "profile": {k: profile.get(k) for k in ("producer", "workload")},
        "export": {"digest": digest, "source_commit": export["producer"].get("source_commit")},
        "devices": devices,
        "notes": [
            "Coverage says which parts of the workload the capability evidence measured; "
            "it predicts no speed-up and authorizes no offload.",
            "within_range is the runtime's interpolation, not a measurement.",
        ],
    }


# -- CLI ---------------------------------------------------------------------

def _write(path: str, text: str) -> None:
    if path == "-":
        sys.stdout.write(text)
    else:
        with open(path, "w", newline="") as f:
            f.write(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("codeproof")
    a.add_argument("exports", nargs="+")
    a.add_argument("-o", "--out", default="-")
    b = sub.add_parser("sim-table")
    b.add_argument("export")
    b.add_argument("-o", "--out", default="-")
    c = sub.add_parser("coverage")
    c.add_argument("profile")
    c.add_argument("export")
    c.add_argument("-o", "--out", default="-")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "codeproof":
            exps = [(p, *load_export(p)) for p in args.exports]
            now = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            _write(args.out, json.dumps(to_codeproof(exps, now), indent=2, allow_nan=False) + "\n")
        elif args.cmd == "sim-table":
            e, d = load_export(args.export)
            _write(args.out, to_sim_table(e, d))
        else:
            prof = _parse(args.profile, open(args.profile, "rb").read())
            e, d = load_export(args.export)
            _write(args.out, json.dumps(coverage(prof, e, d), indent=2, allow_nan=False) + "\n")
    except InterfaceError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    except KeyError as err:
        print(f"error: missing field {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
