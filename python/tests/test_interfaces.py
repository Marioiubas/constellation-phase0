"""Offline interface converters (python/experiments/cst_interfaces.py).
Standard library only; no runtime, no device."""

from __future__ import annotations

import copy
import csv
import importlib.util
import io
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPORT = ROOT / "results_runtime" / "computemesh_export_m4" / "export_m4.json"
PROFILE = ROOT / "docs" / "vector" / "interfaces" / "examples" / "workload_profile.example.json"

spec = importlib.util.spec_from_file_location(
    "cst_interfaces", ROOT / "python" / "experiments" / "cst_interfaces.py")
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)

# From CodeProof's published schemas/acceptance-report.schema.json (1.x, CodeProof
# 0.35.0): required fields and enums this converter relies on.
REPORT_REQUIRED = {"schema_version", "tool_version", "generated_at", "subject", "verdict", "checks"}
CHECK_REQUIRED = {"id", "title", "kind", "verdict"}
SUBJECT_REQUIRED = {"kind", "name"}
SOURCE_REQUIRED = {"kind", "path", "digest"}
VERDICTS = {"pass", "fail", "inconclusive", "info"}
KINDS = {"static", "observed", "statistical", "judgment", "formal"}
SUBJECT_KINDS = {"software", "model", "agent", "dataset", "infrastructure"}


def _export():
    return ci.load_export(str(EXPORT))


def test_codeproof_report_matches_published_schema_shape():
    e, d = _export()
    r = ci.to_codeproof([("export_m4.json", e, d)], "2026-12-20T00:00:00Z")
    assert REPORT_REQUIRED <= r.keys()
    assert r["schema_version"].startswith("1.")
    assert r["verdict"] in VERDICTS and r["subject"]["kind"] in SUBJECT_KINDS
    assert SUBJECT_REQUIRED <= r["subject"].keys()
    assert all(SOURCE_REQUIRED <= s.keys() and s["digest"].startswith("sha256:") for s in r["sources"])
    ids = [c["id"] for c in r["checks"]]
    assert len(ids) == len(set(ids)), "check ids must be unique"
    for c in r["checks"]:
        assert CHECK_REQUIRED <= c.keys()
        assert c["kind"] == "observed" and c["verdict"] == "info"
        assert c["kind"] in KINDS
        assert all(isinstance(v, float) for v in c["measurements"].values())
        assert all(isinstance(v, str) for v in c.get("attributes", {}).values())
    # 160 compute groups + 4 measured links in the committed export.
    assert len(r["checks"]) == 164
    json.dumps(r, allow_nan=False)


def test_codeproof_spread_across_exports():
    e, d = _export()
    e2 = copy.deepcopy(e)
    for c in e2["calibration"]["compute"]:
        c["median_s"] *= 2.0
    r = ci.to_codeproof([("a.json", e, d), ("b.json", e2, "sha256:" + "0" * 64)],
                        "2026-12-20T00:00:00Z")
    comp = [c for c in r["checks"] if c["id"].startswith("constellation.compute.")]
    assert all(c["measurements"]["exports"] == 2.0 for c in comp)
    assert all(abs(c["measurements"]["median_spread"] - 2.0) < 1e-9 for c in comp)
    links = [c for c in r["checks"] if c["id"].startswith("constellation.link.")]
    assert all(c["measurements"]["bandwidth_spread"] == 1.0 for c in links)
    assert len(r["sources"]) == 2


def test_codeproof_refuses_exports_of_different_nodes():
    e, d = _export()
    other = copy.deepcopy(e)
    other["node"]["logical_cpus"] += 1
    with pytest.raises(ci.InterfaceError):
        ci.to_codeproof([("a", e, d), ("b", other, d)], "2026-12-20T00:00:00Z")


def test_sim_table_is_integer_and_deterministic():
    e, d = _export()
    text = ci.to_sim_table(e, d)
    assert text == ci.to_sim_table(copy.deepcopy(e), d)
    lines = text.splitlines()
    assert lines[0] == f"# schema: {ci.SIM_TABLE_SCHEMA}"
    body = [ln for ln in lines if not ln.startswith("#")]
    rows = list(csv.DictReader(io.StringIO("\n".join(body))))
    assert tuple(rows[0].keys()) == ci.SIM_TABLE_COLUMNS
    kinds = {r["row"] for r in rows}
    assert kinds == {"compute", "link", "sync"}
    assert sum(r["row"] == "compute" for r in rows) == 160
    for r in rows:
        for col in ("min_ns", "p10_ns", "median_ns", "p90_ns", "max_ns",
                    "bandwidth_bps", "latency_ns", "samples"):
            assert r[col] == "" or r[col].isdigit(), (col, r[col])
        if r["row"] == "compute":
            v = [int(r[c]) for c in ("min_ns", "p10_ns", "median_ns", "p90_ns", "max_ns")]
            assert v == sorted(v)
    # M4 link latencies (<0.1 us) are below the converter's 1 us resolution.
    assert all(r["latency_ns"] == "" for r in rows if r["row"] == "link")
    assert str(Path.home()) not in text and "# device metal0 = metal|" in text


def test_coverage_classifies_against_measured_sizes():
    e, d = _export()
    prof = json.loads(PROFILE.read_text())
    cov = ci.coverage(prof, e, d)
    assert cov["weighted_by"] == "self_time"
    metal = next(x for x in cov["devices"] if x["device"] == "metal0")
    cls = {(x["op"], x["m"], x["n"], x["k"], x["dtype"]): x["class"] for x in metal["entries"]}
    assert cls[("matmul", 512, 512, 512, "f32")] == "measured"
    assert cls[("matmul", 384, 384, 384, "f32")] == "within_range"
    assert cls[("matmul", 4096, 4096, 1024, "f32")] == "outside_range"
    assert cls[("matmul", 512, 512, 512, "bf16")] == "unsupported"
    assert cls[("layer_norm", 64, 768, 1, "f32")] == "unsupported"
    assert abs(sum(metal["share"].values()) - 1.0) < 1e-9


def test_coverage_rejects_malformed_profiles():
    e, d = _export()
    good = json.loads(PROFILE.read_text())
    for mutate in (
        lambda p: p.update(schema="other/v1"),
        lambda p: p["ops"][0].pop("dtype"),
        lambda p: p["ops"][0].update(m=0),
        lambda p: p["ops"][0].update(count=True),
        lambda p: p["ops"][0].update(self_time_s=-1.0),
    ):
        p = copy.deepcopy(good)
        mutate(p)
        with pytest.raises(ci.InterfaceError):
            ci.coverage(p, e, d)


def test_cli_rejects_wrong_schema(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "something/v9"}))
    assert ci.main(["sim-table", str(bad), "-o", str(tmp_path / "t.csv")]) == 2


def _without_metal():
    e, d = _export()
    e = copy.deepcopy(e)
    metal = next(x["key"] for x in e["devices"] if x["backend"] == "metal")
    cal = e["calibration"]
    for part in ("compute", "links", "sync"):
        cal[part] = [x for x in cal[part] if x["device"] != metal]
    cal["failures"] = ["dev0: device lost"]
    return e, d


def test_calibration_failures_are_not_dropped():
    e, d = _without_metal()
    r = ci.to_codeproof([("dir/a.json", e, d)], "2026-12-20T00:00:00Z")
    assert any("a.json" in x and "device lost" in x for x in r["limitations"])
    assert "# calibration failed, rows missing: dev0: device lost" in ci.to_sim_table(e, d)


def test_coverage_separates_unmeasured_from_unsupported():
    e, d = _without_metal()
    cov = ci.coverage(json.loads(PROFILE.read_text()), e, d)
    metal = next(x for x in cov["devices"] if x["device"] == "metal0")
    cls = {(x["op"], x["dtype"]): x["class"] for x in metal["entries"]}
    assert cls[("matmul", "f32")] == "unmeasured"
    assert cls[("matmul", "bf16")] == cls[("layer_norm", "f32")] == "unsupported"
    assert abs(sum(metal["share"].values()) - 1.0) < 1e-9


@pytest.mark.parametrize("text", [
    '{"schema": ', "[1]", "\xff",
    '{"schema": "constellation.capability_export/v1", "x": 1e999}',
    '{"schema": "constellation.capability_export/v1"}',
])
def test_cli_rejects_malformed_json(tmp_path, text):
    bad = tmp_path / "bad.json"
    bad.write_bytes(text.encode("latin-1"))
    assert ci.main(["sim-table", str(bad), "-o", str(tmp_path / "t.csv")]) == 2
