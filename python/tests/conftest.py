"""Shared fixtures. The runtime fixture probes every compiled backend plus
two throttled virtual CPU devices, so heterogeneous plans always have at
least three dissimilar devices (Metal + CPU + virtual on Apple Silicon)."""

from __future__ import annotations

import platform
import sys

import pytest

import constellation as cst

ON_APPLE_SILICON = sys.platform == "darwin" and platform.machine() == "arm64"


@pytest.fixture(scope="session")
def rt() -> cst.Runtime:
    return cst.Runtime(virtual_cpus="slow:3,slower:6", timeout_s=30.0)


@pytest.fixture(scope="session")
def metal_id(rt: cst.Runtime) -> int | None:
    ids = rt.find_devices(backend="metal")
    return ids[0] if ids else None


def two_branch_graph(n: int, name: str = "y") -> cst.Graph:
    """y = relu(a@b) + softmax_rows(c@d): two independent matmul branches."""
    g = cst.Graph()
    a, b = g.input("a", (n, n)), g.input("b", (n, n))
    c, d = g.input("c", (n, n)), g.input("d", (n, n))
    left = (a @ b).relu()
    right = (c @ d).softmax_rows()
    g.output(left + right, name)
    return g


def two_branch_inputs(n: int, seed: int = 1) -> dict:
    return {k: cst.test_data((n, n), seed + i) for i, k in enumerate("abcd")}
