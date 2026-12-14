"""Tensor data conversion between Python values and the native layer.

The native module takes little-endian float32 ``bytes`` (or a flat list of
floats) and returns ``bytes``. This module converts from NumPy arrays,
``array('f')``, ``memoryview``, objects exposing ``__array__`` (e.g. CPU
torch tensors) and nested sequences, and back to NumPy arrays when NumPy
is installed (``array('f')`` otherwise).
"""

from __future__ import annotations

import sys
from array import array
from typing import Any, Iterable, Sequence

try:  # NumPy is optional.
    import numpy as _np
except ImportError:  # pragma: no cover - exercised only without numpy
    _np = None

HAVE_NUMPY = _np is not None
_LITTLE = sys.byteorder == "little"


def _flatten(seq: Iterable[Any]) -> list[float]:
    out: list[float] = []
    stack = [iter(seq)]
    while stack:
        try:
            v = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        if isinstance(v, (list, tuple)):
            stack.append(iter(v))
        else:
            out.append(float(v))
    return out


def to_f32_bytes(data: Any) -> bytes:
    """Convert tensor data to little-endian float32 bytes."""
    if isinstance(data, (bytes, bytearray)):
        if len(data) % 4:
            raise ValueError(f"float32 byte buffer length {len(data)} is not a multiple of 4")
        return bytes(data)
    if _np is not None and (isinstance(data, _np.ndarray) or hasattr(data, "__array__")):
        if hasattr(data, "detach"):  # torch tensor
            data = data.detach().cpu()
        arr = _np.ascontiguousarray(_np.asarray(data, dtype="<f4"))
        return arr.tobytes()
    if isinstance(data, array):
        a = data if data.typecode == "f" else array("f", (float(x) for x in data))
        if not _LITTLE:  # pragma: no cover
            a = array("f", a)
            a.byteswap()
        return a.tobytes()
    if isinstance(data, memoryview):
        if data.format == "f" and data.itemsize == 4 and _LITTLE:
            return data.tobytes()
        return to_f32_bytes(data.tolist())
    if isinstance(data, (list, tuple)):
        a = array("f", _flatten(data))
        if not _LITTLE:  # pragma: no cover
            a.byteswap()
        return a.tobytes()
    raise TypeError(f"unsupported tensor data type {type(data).__name__}")


def from_f32_bytes(buf: bytes, shape: Sequence[int], as_numpy: bool | None = None) -> Any:
    """Decode float32 bytes; NumPy array of ``shape`` when available
    (``as_numpy=None``), else a flat ``array('f')``."""
    use_np = HAVE_NUMPY if as_numpy is None else as_numpy
    if use_np:
        if _np is None:
            raise ImportError("numpy is not installed")
        return _np.frombuffer(buf, dtype="<f4").reshape(tuple(shape)).copy()
    a = array("f")
    a.frombytes(buf)
    if not _LITTLE:  # pragma: no cover
        a.byteswap()
    return a


def numel(shape: Sequence[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def flat_list(data: Any) -> list[float]:
    """Any supported tensor data as a flat list of Python floats."""
    a = array("f")
    a.frombytes(to_f32_bytes(data))
    if not _LITTLE:  # pragma: no cover
        a.byteswap()
    return a.tolist()


def allclose(a: Any, b: Any, rtol: float = 1e-4, atol: float = 1e-5) -> bool:
    """``|a - b| <= atol + rtol * |b|`` elementwise (NaN never matches)."""
    x, y = flat_list(a), flat_list(b)
    if len(x) != len(y):
        return False
    return all(abs(p - q) <= atol + rtol * abs(q) for p, q in zip(x, y))


def max_abs_diff(a: Any, b: Any) -> float:
    x, y = flat_list(a), flat_list(b)
    if len(x) != len(y):
        raise ValueError(f"length mismatch {len(x)} vs {len(y)}")
    return max((abs(p - q) for p, q in zip(x, y)), default=0.0)
