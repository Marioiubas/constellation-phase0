"""The ``Runtime`` wrapper: devices, planning, execution, cost reports."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence

from . import _native
from ._data import from_f32_bytes, numel, to_f32_bytes
from .graph import Graph, as_native

ConstellationError = _native.ConstellationError


def error_code(e: BaseException) -> int | None:
    """``Error::code()`` of a ``ConstellationError`` (None otherwise)."""
    return e.args[1] if isinstance(e, ConstellationError) and len(e.args) > 1 else None


def error_kind(e: BaseException) -> str | None:
    """Variant name of a ``ConstellationError``, e.g. ``"unavailable"``."""
    return e.args[2] if isinstance(e, ConstellationError) and len(e.args) > 2 else None


def _mape(pairs: Sequence[tuple[float, float]]) -> float | None:
    vals = [abs(p - a) / a for p, a in pairs if a > 0]
    return sum(vals) / len(vals) if vals else None


@dataclass
class RunResult:
    """Outputs by name plus the execution report (a dict mirroring the Rust
    ``ExecutionReport``). Unpacks as ``outputs, report``."""

    outputs: dict[str, Any]
    report: dict[str, Any]
    output_ids: dict[str, int] = field(default_factory=dict)

    def __iter__(self) -> Iterator[Any]:
        return iter((self.outputs, self.report))

    @property
    def plan(self) -> dict[str, Any]:
        return self.report["plan"]

    @property
    def devices_used(self) -> list[int]:
        """Devices that executed a node (after a fault: not the plan's)."""
        return sorted({n["device"] for n in self.report["nodes"]})

    @property
    def heterogeneous(self) -> bool:
        return len(self.devices_used) > 1

    @property
    def decision(self) -> dict[str, Any]:
        return self.plan["decision"]

    @property
    def wall_time(self) -> float:
        return float(self.report["wall_time"])

    @property
    def cross_device_transfers(self) -> list[dict[str, Any]]:
        def dev(loc: Any) -> Any:
            return loc.get("device") if isinstance(loc, dict) else None

        return [t for t in self.report["transfers"]
                if dev(t["from"]) is not None and dev(t["to"]) is not None and dev(t["from"]) != dev(t["to"])]

    def node_prediction_mape(self) -> float | None:
        """Mean |predicted - actual| / actual over executed nodes."""
        return _mape([(n["predicted"]["mean"], n["actual"]) for n in self.report["nodes"]])

    def transfer_prediction_mape(self) -> float | None:
        return _mape([(t["predicted"], t["actual"]) for t in self.report["transfers"]])

    def device_table(self) -> list[dict[str, Any]]:
        """Per-device rows: nodes, busy vs predicted busy, bytes in/out."""
        return [dict(d) for d in self.report["devices"]]


class DeviceHandle:
    """Raw access to one device: buffers and single-op launches (bypasses
    the scheduler; for experiments and backend checks)."""

    def __init__(self, native: Any) -> None:
        self._d = native
        self.id: int = native.id
        self.info: dict[str, Any] = json.loads(native.info_json())

    def __repr__(self) -> str:
        return repr(self._d)

    def supports(self, op: str) -> bool:
        return self._d.supports(op)

    def alloc(self, nbytes: int) -> int:
        return self._d.alloc(int(nbytes))

    def free(self, handle: int) -> None:
        self._d.free(handle)

    def write(self, handle: int, data: Any, offset: int = 0) -> None:
        self._d.write(handle, to_f32_bytes(data), offset)

    def read(self, handle: int, count: int, offset: int = 0, shape: Sequence[int] | None = None,
             as_numpy: bool | None = None) -> Any:
        buf = self._d.read(handle, 4 * int(count), offset)
        return from_f32_bytes(buf, shape or (count,), as_numpy)

    def launch(self, op: str, dims: Sequence[int], inputs: Sequence[int], output: int,
               alpha: float = 1.0, value: float = 0.0, timeout_s: float = 10.0) -> dict[str, Any]:
        m, n, k = (list(dims) + [1, 1, 1])[:3]
        ok, err, dev_t, host_t = self._d.launch(op, m, n, k, list(inputs), output, alpha, value, timeout_s)
        return {"ok": ok, "error": err, "device_time": dev_t, "host_time": host_t}

    def run_op(self, op: str, dims: Sequence[int], inputs: Sequence[Any], out_len: int,
               alpha: float = 1.0, value: float = 0.0, timeout_s: float = 10.0,
               as_numpy: bool | None = None) -> tuple[Any, dict[str, Any]]:
        """Upload inputs, launch one op, download the result, free buffers.
        Returns ``(output, completion)``."""
        handles: list[int] = []
        try:
            ins = []
            for data in inputs:
                b = to_f32_bytes(data)
                h = self.alloc(max(len(b), 4))
                handles.append(h)
                self._d.write(h, b, 0)
                ins.append(h)
            out = self.alloc(max(4 * out_len, 4))
            handles.append(out)
            c = self.launch(op, dims, ins, out, alpha, value, timeout_s)
            if not c["ok"]:
                raise ConstellationError(f"launch failed: {c['error']}", 6, "device")
            return self.read(out, out_len, as_numpy=as_numpy), c
        finally:
            for h in handles:
                try:
                    self.free(h)
                except ConstellationError:
                    pass

    def synchronize(self) -> None:
        self._d.synchronize()


class Runtime:
    """Probe every compiled backend and run graphs across the usable devices.

    Keyword options: ``virtual_cpus`` ("slow:4,slower:8"), ``only_backends``
    (["metal", "cpu"]), ``cpu`` (expose the real CPU device), ``cpu_threads``,
    ``timeout_s``, ``calibrate`` (quick calibration at start), ``inject_fault``
    ("<dev>:<after>:<fail|hang>"), ``host_name``, ``backend_preference``,
    ``mode`` ("auto" | "hetero" | "single:<id>"), ``max_recoveries``.
    """

    def __init__(self, **options: Any) -> None:
        self._rt = _native.Runtime(**options)

    def __repr__(self) -> str:
        return repr(self._rt)

    # -- inspection -------------------------------------------------------
    def devices(self) -> list[dict[str, Any]]:
        """Device descriptions (``DeviceInfo`` fields + ``id``, ``op_names``,
        ``quarantined``, ``stable_key``)."""
        return json.loads(self._rt.devices_json())

    def device(self, device_id: int) -> DeviceHandle:
        return DeviceHandle(self._rt.device(int(device_id)))

    def backend_status(self) -> list[dict[str, Any]]:
        return json.loads(self._rt.backend_status_json())

    def topology(self) -> dict[str, Any]:
        return json.loads(self._rt.topology_json())

    def cost_report(self) -> dict[str, Any]:
        """Prediction-error report of the cost model (MAPE / bias per device
        and op, per link)."""
        return json.loads(self._rt.cost_report_json())

    def quarantined(self) -> list[int]:
        return list(self._rt.quarantined())

    def restore(self, device_id: int) -> None:
        """Lift a device's quarantine. Raises if the device fails again while
        its old memory is freed; it is then back in quarantine, and calling
        again is safe."""
        self._rt.restore(int(device_id))

    def find_devices(self, backend: str | None = None, kind: str | None = None) -> list[int]:
        """Device ids filtered by backend name and/or kind name."""
        out = []
        for d in self.devices():
            if backend is not None and str(d["backend"]).lower() != backend.lower():
                continue
            if kind is not None and str(d["kind"]).lower() != kind.lower():
                continue
            out.append(d["id"])
        return out

    # -- execution --------------------------------------------------------
    def calibrate(self, quick: bool = True) -> dict[str, Any]:
        return json.loads(self._rt.calibrate_json(quick))

    def plan(self, graph: Graph | Any, mode: str | None = None, devices: Sequence[int] | None = None,
             pinned: Mapping[int, int] | None = None) -> dict[str, Any]:
        return json.loads(self._rt.plan_json(as_native(graph), mode,
                                             None if devices is None else list(devices),
                                             None if pinned is None else dict(pinned)))

    def run(self, graph: Graph | Any, inputs: Mapping[str | int, Any], mode: str | None = None,
            devices: Sequence[int] | None = None, pinned: Mapping[int, int] | None = None,
            timeout_s: float | None = None, as_numpy: bool | None = None) -> RunResult:
        """Plan and execute. ``inputs`` maps input name -> data (NumPy array,
        ``array('f')``, nested lists, bytes...)."""
        g = _named_outputs(graph)
        data = {k: to_f32_bytes(v) for k, v in inputs.items()}
        outs, report = self._rt.run(g, data, mode,
                                    None if devices is None else list(devices),
                                    None if pinned is None else dict(pinned), timeout_s)
        outputs = {name: from_f32_bytes(buf, shape, as_numpy) for (_, name, shape, buf) in outs}
        ids = {name: tid for (tid, name, _, _) in outs}
        return RunResult(outputs, json.loads(report), ids)


def _named_outputs(graph: Graph | Any) -> Any:
    """Native graph, refusing outputs that share a name: results are keyed
    by name, so one of them would silently be lost."""
    g = as_native(graph)
    names = [name for _, name, _ in g.outputs]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ConstellationError(f"several outputs share a name: {dup}", 3, "invalid_graph")
    return g


def reference_run(graph: Graph | Any, inputs: Mapping[str | int, Any],
                  as_numpy: bool | None = None) -> dict[str, Any]:
    """Run a graph on the CPU reference oracle (``core::reference``)."""
    g = _named_outputs(graph)
    data = {k: to_f32_bytes(v) for k, v in inputs.items()}
    return {name: from_f32_bytes(buf, shape, as_numpy) for (_, name, shape, buf) in _native.reference_run(g, data)}


def reference_op(op: str, dims: Sequence[int], inputs: Sequence[Any], alpha: float = 1.0,
                 value: float = 0.0, as_numpy: bool | None = None) -> tuple[Any, float, float]:
    """One op on the reference oracle. Returns ``(output, rtol, atol)``."""
    m, n, k = (list(dims) + [1, 1, 1])[:3]
    buf, rtol, atol = _native.reference_op(op, m, n, k, [to_f32_bytes(x) for x in inputs], alpha, value)
    return from_f32_bytes(buf, (len(buf) // 4,), as_numpy), rtol, atol


def test_data(shape: Sequence[int] | int, seed: int = 0, as_numpy: bool | None = None) -> Any:
    """Deterministic values in [-1, 1) (``reference::test_data``)."""
    sh = (shape,) if isinstance(shape, int) else tuple(shape)
    return from_f32_bytes(_native.test_data(numel(sh), seed), sh, as_numpy)


test_data.__test__ = False  # type: ignore[attr-defined]  # not a pytest test
