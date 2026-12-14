"""NeuralSurgeon integration. The torch-facing paths skip cleanly when
torch or neuralsurgeon is not installed; the topology snapshot needs
neither and always runs."""

from __future__ import annotations

import importlib
import os

import pytest

import constellation as cst
from constellation import neuralsurgeon as cns


def test_topology_snapshot_without_torch(rt):
    snap = cns.topology_snapshot(rt)
    assert len(snap["devices"]) == len(rt.devices())
    assert {b["kind"] for b in snap["backends"]} >= {"Cpu"}
    assert all("ops" in d and d["ops"] for d in snap["devices"])
    assert len(snap["links"]) == len(snap["devices"])


def test_unavailable_raises_import_error_cleanly(rt):
    if cns.available():
        pytest.skip("torch and neuralsurgeon are installed")
    with pytest.raises(ImportError, match="needs"):
        cns.TorchOffload(rt)
    with pytest.raises(ImportError):
        cns.attach_topology(rt)


def _need(name: str):
    # CST_REQUIRE_NS=1 (set by scripts/check_all.sh when NeuralSurgeon is
    # present) turns a missing import into a failure instead of a skip.
    if os.environ.get("CST_REQUIRE_NS") == "1":
        return importlib.import_module(name)
    return pytest.importorskip(name)


def test_torch_offload_logs_into_session(rt, tmp_path):
    torch = _need("torch")
    ns = _need("neuralsurgeon")
    model = torch.nn.Linear(8, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    off = cns.TorchOffload(rt, mode="auto")
    a, b = torch.randn(16, 8), torch.randn(8, 4)
    with ns.inspect(model, optimizer=opt, runs_dir=str(tmp_path)) as session:
        payload = cns.attach_topology(rt)
        y = off.matmul(a, b)
        z = off.softmax_rows(off.relu(y))
        s = off.sum(z)
        loss = model(a).pow(2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert payload["devices"]
    assert torch.allclose(y, a @ b, rtol=1e-4, atol=1e-5)
    assert torch.allclose(z, torch.softmax(torch.relu(a @ b), dim=1), rtol=1e-4, atol=1e-5)
    assert abs(float(s) - 16.0) < 1e-3  # 16 rows of softmax sum to 1
    summ = off.summary()
    assert summ["calls"] == 4
    # The run record holds the topology event and the offload telemetry.
    run = ns.open(str(session.path))
    topo = [e for e in run.events if e.get("type") == "constellation_topology"]
    assert topo and topo[0]["devices"], run.events
    steps, vals = run.scalar("constellation/matmul_wall_ms")
    assert len(vals) >= 1 and float(vals[0]) > 0
