"""The admission-sweep research experiment runs end to end on tiny sizes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import constellation as cst

EXP = Path(__file__).resolve().parents[1] / "experiments" / "admission_sweep.py"


def _load():
    spec = importlib.util.spec_from_file_location("admission_sweep", EXP)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_admission_sweep_cli(tmp_path):
    mod = _load()
    out = tmp_path / "sweep.json"
    rc = mod.main(["--sizes", "4,48", "--repeats", "1", "--virtual-cpus", "slow:3",
                   "--no-calibrate", "--out", str(out)])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["experiment"] == "admission_sweep"
    assert [r["n"] for r in data["rows"]] == [4, 48]
    tiny = data["rows"][0]
    assert tiny["decision"]["admitted"] is False  # transfer/sync dominate at n=4
    for r in data["rows"]:
        assert len(r["predicted"]["hetero_devices"]) >= 2
        assert r["measured"]["single"]["max_abs_err"] < 1e-3
        assert r["measured"]["hetero"]["max_abs_err"] < 1e-3
    assert 0.0 <= data["summary"]["consistency_rate"] <= 1.0


def test_sweep_function_with_calibration():
    mod = _load()
    rt = cst.Runtime(virtual_cpus="slow:3")
    res = mod.run_sweep(rt, [16], repeats=1, calibrate=True)
    assert res["calibrated"] and res["rows"][0]["n"] == 16
    assert res["cost_report"]["compute"]
