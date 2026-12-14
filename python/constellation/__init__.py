"""Constellation: a heterogeneous multi-GPU runtime (Python layer).

    import constellation as cst

    rt = cst.Runtime(virtual_cpus="slow:4")
    g = cst.Graph()
    a = g.input("a", (128, 128)); b = g.input("b", (128, 128))
    g.output((a @ b).relu(), "y")
    outputs, report = rt.run(g, {"a": A, "b": B})

The native extension is ``constellation._native`` (Rust, PyO3). Backends
that cannot run on this machine are reported in ``rt.backend_status()``.
"""

from __future__ import annotations

from . import _native
from ._data import HAVE_NUMPY, allclose, from_f32_bytes, max_abs_diff, to_f32_bytes
from .graph import Graph, Tensor
from .runtime import (
    ConstellationError,
    DeviceHandle,
    RunResult,
    Runtime,
    error_code,
    error_kind,
    reference_op,
    reference_run,
    test_data,
)

__version__ = _native.__version__
OPS: tuple[str, ...] = tuple(_native.op_names())
BACKENDS: tuple[str, ...] = tuple(_native.backend_names())

__all__ = [
    "BACKENDS",
    "ConstellationError",
    "DeviceHandle",
    "Graph",
    "HAVE_NUMPY",
    "OPS",
    "RunResult",
    "Runtime",
    "Tensor",
    "allclose",
    "error_code",
    "error_kind",
    "from_f32_bytes",
    "max_abs_diff",
    "reference_op",
    "reference_run",
    "test_data",
    "to_f32_bytes",
]
