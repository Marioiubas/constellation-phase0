"""NeuralSurgeon integration (import-guarded).

NeuralSurgeon (a PyTorch training flight recorder) and torch are optional.
Nothing here imports them at module import time; ``available()`` reports
whether both can be imported, and the torch-facing entry points raise
``ImportError`` with a clear message when they cannot.

Two integration paths:

* **Topology into the run record.** ``attach_topology(rt)`` writes the
  runtime's device list, backend status and link estimates into the active
  NeuralSurgeon session's timeline as a ``constellation_topology`` event
  (``Session.emit_event``), so a recorded training run says which
  accelerators were present and how they were connected.
* **Op offload with cost-model telemetry.** ``TorchOffload(rt)`` executes
  supported tensor ops (matmul, add, mul, scale, relu, softmax over rows,
  sum) through the Constellation runtime and logs per-call scalars into the
  active session via ``neuralsurgeon.log``: wall time, the scheduler's
  predicted makespan, the per-node prediction error (the cost model is
  judged on prediction error, never on utilization) and whether the plan
  was heterogeneous. Results come back as torch tensors on the caller's
  original device and dtype. Gradients do not flow through offloaded ops
  (they run under ``torch.no_grad`` semantics); use it for inference-side
  or diagnostic computations.
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

from .graph import Graph
from .runtime import Runtime

#: Ops ``TorchOffload`` can execute.
OFFLOADABLE = ("matmul", "add", "mul", "scale", "relu", "softmax_rows", "reduce_sum")


def _importable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def available() -> bool:
    """True when both ``torch`` and ``neuralsurgeon`` can be imported."""
    return _importable("torch") and _importable("neuralsurgeon")


def _require() -> tuple[Any, Any]:
    missing = [m for m in ("torch", "neuralsurgeon") if not _importable(m)]
    if missing:
        raise ImportError(
            "constellation.neuralsurgeon needs " + " and ".join(missing)
            + " (pip install torch and the neuralsurgeon package into this environment)"
        )
    return importlib.import_module("torch"), importlib.import_module("neuralsurgeon")


def _scaled(v: Any, k: float) -> float | None:
    """Scale a JSON number; non-finite values serialize as null -> None."""
    return None if v is None else float(v) * k


def topology_snapshot(rt: Runtime) -> dict[str, Any]:
    """Plain-dict summary of the runtime's devices and links (no torch)."""
    topo = rt.topology()
    devices = [
        {
            "id": d["id"],
            "name": d["name"],
            "backend": d["backend"],
            "kind": d["kind"],
            "vendor": d["vendor"],
            "memory_bytes": d["memory_bytes"],
            "unified_memory": d["unified_memory"],
            "ops": d.get("op_names", []),
        }
        for d in rt.devices()
    ]
    links = [
        {
            "device": td["id"],
            "h2d_gbs": _scaled(td["h2d"].get("bandwidth"), 1e-9),
            "h2d_latency_us": _scaled(td["h2d"].get("latency"), 1e6),
            "d2h_gbs": _scaled(td["d2h"].get("bandwidth"), 1e-9),
            "measured": bool(td["h2d"].get("measured", False)),
        }
        for td in topo.get("devices", [])
    ]
    return {
        "host": topo.get("host"),
        "devices": devices,
        "links": links,
        "backends": [
            {"kind": s["kind"], "available": s["available"], "devices": s["devices"]}
            for s in rt.backend_status()
        ],
    }


def attach_topology(rt: Runtime, session: Any = None) -> dict[str, Any]:
    """Emit a ``constellation_topology`` event into a NeuralSurgeon session
    (the active one when ``session`` is None). Returns the payload."""
    _, ns = _require()
    s = session if session is not None else ns.current()
    payload = topology_snapshot(rt)
    if s is not None:
        s.emit_event(None, "constellation_topology", **payload)
    return payload


class TorchOffload:
    """Execute torch tensor ops on a Constellation runtime, logging cost-model
    telemetry into the active NeuralSurgeon session.

        off = TorchOffload(Runtime(), mode="auto")
        with neuralsurgeon.inspect(model, optimizer=opt):
            y = off.matmul(a, b)          # torch tensor in, torch tensor out
    """

    def __init__(self, rt: Runtime, mode: str | None = None, log: bool = True, prefix: str = "constellation"):
        self.torch, self.ns = _require()
        self.rt = rt
        self.mode = mode
        self.log_enabled = log
        self.prefix = prefix
        self.calls: list[dict[str, Any]] = []
        self._graphs: dict[tuple[Any, ...], Any] = {}

    # -- graph cache ------------------------------------------------------
    def _graph(self, op: str, shapes: tuple[tuple[int, ...], ...], alpha: float) -> Any:
        key = (op, shapes, alpha)
        g = self._graphs.get(key)
        if g is None:
            b = Graph()
            ins = [b.input(f"in{i}", s) for i, s in enumerate(shapes)]
            if op == "scale":
                out = b.scale(ins[0], alpha)
            else:
                out = b.op(op, ins)
            b.output(out, "out")
            g = b.native
            self._graphs[key] = g
        return g

    def _run(self, op: str, *tensors: Any, alpha: float = 1.0) -> Any:
        torch = self.torch
        if op not in OFFLOADABLE:
            raise ValueError(f"op {op!r} is not offloadable; one of {OFFLOADABLE}")
        ref = tensors[0]
        host = [t.detach().to("cpu", torch.float32).contiguous() for t in tensors]
        shapes = tuple(tuple(int(d) for d in h.shape) for h in host)
        g = self._graph(op, shapes, float(alpha))
        res = self.rt.run(g, {f"in{i}": h.numpy() for i, h in enumerate(host)}, mode=self.mode, as_numpy=True)
        out = torch.from_numpy(res.outputs["out"]).to(device=ref.device, dtype=ref.dtype)
        self._record(op, res)
        return out

    def _record(self, op: str, res: Any) -> None:
        rec = {
            "op": op,
            "wall_time": res.wall_time,
            "predicted_makespan": float(res.plan["makespan"]["mean"]),
            "node_mape": res.node_prediction_mape(),
            "heterogeneous": res.heterogeneous,
            "devices": res.devices_used,
            "admitted": bool(res.decision["admitted"]),
        }
        self.calls.append(rec)
        if self.log_enabled:
            p = self.prefix
            vals = {
                f"{p}/{op}_wall_ms": rec["wall_time"] * 1e3,
                f"{p}/{op}_pred_ms": rec["predicted_makespan"] * 1e3,
                f"{p}/heterogeneous": float(rec["heterogeneous"]),
            }
            if rec["node_mape"] is not None:
                vals[f"{p}/pred_mape"] = float(rec["node_mape"])
            self.ns.log(**vals)

    # -- ops --------------------------------------------------------------
    def matmul(self, a: Any, b: Any) -> Any:
        return self._run("matmul", a, b)

    def add(self, a: Any, b: Any) -> Any:
        return self._run("add", a, b)

    def mul(self, a: Any, b: Any) -> Any:
        return self._run("mul", a, b)

    def scale(self, a: Any, alpha: float) -> Any:
        return self._run("scale", a, alpha=alpha)

    def relu(self, a: Any) -> Any:
        return self._run("relu", a)

    def softmax_rows(self, a: Any) -> Any:
        if a.dim() != 2:
            raise ValueError("softmax_rows needs a 2-D tensor")
        return self._run("softmax_rows", a)

    def sum(self, a: Any) -> Any:
        return self._run("reduce_sum", a).reshape(())

    def summary(self) -> dict[str, Any]:
        """Aggregate telemetry over all offloaded calls."""
        mapes = [c["node_mape"] for c in self.calls if c["node_mape"] is not None]
        return {
            "calls": len(self.calls),
            "heterogeneous_calls": sum(1 for c in self.calls if c["heterogeneous"]),
            "wall_time": sum(c["wall_time"] for c in self.calls),
            "mean_node_mape": (sum(mapes) / len(mapes)) if mapes else None,
        }
