"""Graph construction: a Python builder mirroring ``GraphBuilder``.

    g = Graph()
    x = g.input("x", (256, 256))
    w = g.input("w", (256, 256))
    y = g.relu(g.matmul(x, w))       # or: (x @ w).relu()
    g.output(y, "y")

Tensors are small handles (``Tensor``) carrying their id and shape; they
support ``+``, ``*`` (tensor or scalar) and ``@``. The graph is frozen on
first use by a runtime (``Graph.native``); building more nodes afterwards
raises.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from . import _native


@dataclass(frozen=True)
class Tensor:
    graph: "Graph"
    id: int
    shape: tuple[int, ...]

    def __add__(self, other: "Tensor") -> "Tensor":
        return self.graph.add(self, other)

    def __mul__(self, other: Any) -> "Tensor":
        if isinstance(other, Tensor):
            return self.graph.mul(self, other)
        return self.graph.scale(self, float(other))

    __rmul__ = __mul__

    def __matmul__(self, other: "Tensor") -> "Tensor":
        return self.graph.matmul(self, other)

    def relu(self) -> "Tensor":
        return self.graph.relu(self)

    def softmax_rows(self) -> "Tensor":
        return self.graph.softmax_rows(self)

    def sum(self) -> "Tensor":
        return self.graph.reduce_sum(self)


def _tid(t: Tensor | int) -> int:
    return t.id if isinstance(t, Tensor) else int(t)


class Graph:
    """Mutable graph builder that freezes into a native ``_native.Graph``."""

    def __init__(self) -> None:
        self._b: Any = _native.GraphBuilder()
        self._native: Any = None

    # -- construction -----------------------------------------------------
    def _wrap(self, tid: int) -> Tensor:
        if self._b is None:
            raise RuntimeError("graph is frozen")
        shape = self._b.shape(tid)
        return Tensor(self, tid, tuple(shape or ()))

    def _builder(self) -> Any:
        if self._b is None:
            raise RuntimeError("graph is frozen (already used by a runtime); build a new Graph")
        return self._b

    def input(self, name: str, shape: Sequence[int]) -> Tensor:
        return self._wrap(self._builder().input(name, [int(d) for d in shape]))

    def op(self, op: str, inputs: Sequence[Tensor | int], shape: Sequence[int] | None = None,
           alpha: float = 1.0, value: float = 0.0) -> Tensor:
        sh = None if shape is None else [int(d) for d in shape]
        return self._wrap(self._builder().op(op, [_tid(t) for t in inputs], sh, alpha, value))

    def fill(self, shape: Sequence[int], value: float) -> Tensor:
        return self._wrap(self._builder().fill([int(d) for d in shape], float(value)))

    def copy(self, a: Tensor) -> Tensor:
        return self._wrap(self._builder().copy(_tid(a)))

    def add(self, a: Tensor, b: Tensor) -> Tensor:
        return self._wrap(self._builder().add(_tid(a), _tid(b)))

    def mul(self, a: Tensor, b: Tensor) -> Tensor:
        return self._wrap(self._builder().mul(_tid(a), _tid(b)))

    def scale(self, a: Tensor, alpha: float) -> Tensor:
        return self._wrap(self._builder().scale(_tid(a), float(alpha)))

    def saxpy(self, alpha: float, x: Tensor, y: Tensor) -> Tensor:
        return self._wrap(self._builder().saxpy(float(alpha), _tid(x), _tid(y)))

    def relu(self, a: Tensor) -> Tensor:
        return self._wrap(self._builder().relu(_tid(a)))

    def matmul(self, a: Tensor, b: Tensor) -> Tensor:
        return self._wrap(self._builder().matmul(_tid(a), _tid(b)))

    def reduce_sum(self, a: Tensor) -> Tensor:
        return self._wrap(self._builder().reduce_sum(_tid(a)))

    def softmax_rows(self, a: Tensor) -> Tensor:
        return self._wrap(self._builder().softmax_rows(_tid(a)))

    def output(self, t: Tensor, name: str | None = None) -> Tensor:
        self._builder().output(_tid(t), name)
        return t

    # -- frozen form ------------------------------------------------------
    @property
    def native(self) -> Any:
        """The validated native graph (freezes the builder)."""
        if self._native is None:
            self._native = self._builder().build()
            self._b = None
        return self._native

    @classmethod
    def from_json(cls, text: str) -> "Graph":
        g = cls.__new__(cls)
        g._b = None
        g._native = _native.Graph.from_json(text)
        return g

    def to_json(self) -> str:
        return self.native.to_json()

    @property
    def inputs(self) -> list[tuple[int, str, list[int]]]:
        return self.native.inputs

    @property
    def outputs(self) -> list[tuple[int, str, list[int]]]:
        return self.native.outputs

    @property
    def nodes(self) -> list[tuple[int, str, list[int], int]]:
        return self.native.nodes

    def fingerprint(self) -> int:
        return self.native.fingerprint()

    def flops(self) -> float:
        return self.native.flops()

    @property
    def num_nodes(self) -> int:
        """Node count (freezes the builder)."""
        return len(self.native)

    def __repr__(self) -> str:
        return repr(self._native) if self._native is not None else "Graph(<building>)"


def as_native(graph: Any) -> Any:
    """Accept a ``Graph``, a native graph or JSON text."""
    if isinstance(graph, Graph):
        return graph.native
    if isinstance(graph, str):
        return _native.Graph.from_json(graph)
    if isinstance(graph, _native.Graph):
        return graph
    raise TypeError(f"expected Graph, got {type(graph).__name__}")
