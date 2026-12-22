"""Module surface, data conversion, graph building and error mapping."""

from __future__ import annotations

import importlib.util
from array import array
from pathlib import Path

import pytest

import constellation as cst
from constellation import _native


def test_version_and_op_set():
    assert cst.__version__
    assert set(cst.OPS) == {
        "fill", "copy", "add", "mul", "scale", "saxpy", "relu", "matmul", "reduce_sum", "softmax_rows",
    }
    assert {"cpu", "metal", "cuda", "hip", "level-zero", "vulkan", "d3d12"} <= {b.lower() for b in cst.BACKENDS}


def test_data_round_trips():
    vals = [1.0, -2.5, 3.25, 0.0]
    b = cst.to_f32_bytes(vals)
    assert len(b) == 16
    assert cst.to_f32_bytes(array("f", vals)) == b
    assert cst.to_f32_bytes(memoryview(array("f", vals))) == b
    assert cst.to_f32_bytes([[1.0, -2.5], [3.25, 0.0]]) == b
    a = cst.from_f32_bytes(b, (4,), as_numpy=False)
    assert list(a) == vals
    with pytest.raises(ValueError):
        cst.to_f32_bytes(b"\x00\x00\x00")
    with pytest.raises(TypeError):
        cst.to_f32_bytes(object())


def test_numpy_round_trip():
    np = pytest.importorskip("numpy")
    x = np.arange(6, dtype=np.float64).reshape(2, 3)
    b = cst.to_f32_bytes(x)
    y = cst.from_f32_bytes(b, (2, 3))
    assert y.dtype == np.float32 and y.shape == (2, 3)
    assert np.array_equal(y, x.astype(np.float32))


def test_graph_build_json_round_trip():
    g = cst.Graph()
    x = g.input("x", (4, 8))
    w = g.input("w", (8, 3))
    y = (x @ w).relu()
    assert y.shape == (4, 3)
    s = (2.0 * y).sum()
    assert s.shape == (1,)
    g.output(s, "s")
    nodes = g.nodes
    assert [n[1] for n in nodes] == ["matmul", "relu", "scale", "reduce_sum"]
    assert [i[1] for i in g.inputs] == ["x", "w"]
    assert g.outputs[0][1] == "s"
    j = g.to_json()
    g2 = cst.Graph.from_json(j)
    assert g2.fingerprint() == g.fingerprint()
    assert g.flops() > 0
    with pytest.raises(RuntimeError):
        g.input("late", (1,))


def test_builder_errors_map_to_constellation_error():
    g = cst.Graph()
    a = g.input("a", (4,))
    b = g.input("b", (5,))
    with pytest.raises(cst.ConstellationError) as ei:
        g.add(a, b)
    assert cst.error_kind(ei.value) in {"invalid_graph", "invalid_argument"}
    assert isinstance(cst.error_code(ei.value), int)
    with pytest.raises(cst.ConstellationError):
        g.op("not_an_op", [a])


def test_reference_run_matches_python():
    g = cst.Graph()
    x = g.input("x", (3,))
    y = g.input("y", (3,))
    g.output(g.saxpy(2.0, x, y), "z")
    out = cst.reference_run(g, {"x": [1.0, 2.0, 3.0], "y": [0.5, 0.5, 0.5]}, as_numpy=False)
    assert list(out["z"]) == [2.5, 4.5, 6.5]


def test_reference_op_and_tolerance():
    out, rtol, atol = cst.reference_op("softmax_rows", (2, 3, 1), [[1, 2, 3, 1, 1, 1]], as_numpy=False)
    assert abs(sum(out[:3]) - 1.0) < 1e-6 and abs(out[3] - 1 / 3) < 1e-6
    assert rtol > 0 and atol > 0


def test_test_data_is_deterministic():
    a = cst.test_data(16, seed=3, as_numpy=False)
    b = cst.test_data(16, seed=3, as_numpy=False)
    assert list(a) == list(b)
    assert all(-1.0 <= v < 1.0 for v in a)


def test_bad_runtime_options():
    with pytest.raises(cst.ConstellationError):
        cst.Runtime(only_backends=["warp_drive"])
    with pytest.raises(cst.ConstellationError):
        cst.Runtime(virtual_cpus="x:notanumber")
    with pytest.raises(cst.ConstellationError):
        cst.Runtime(mode="sideways")
    assert _native.ConstellationError is cst.ConstellationError


def test_impossible_size_is_an_ordinary_error():
    with pytest.raises(cst.ConstellationError):
        cst.test_data((2**62,))
    with pytest.raises(cst.ConstellationError):
        # matmul output is m * n: 2**64 elements' worth of address space.
        cst.reference_op("matmul", (2**32 - 1, 2**32 - 1, 1), [[0.0], [0.0]])


def test_outputs_sharing_a_name_are_refused(rt):
    g = cst.Graph()
    a = g.input("a", (4,))
    g.output(g.relu(a), "y")
    g.output(g.scale(a, 2.0), "y")
    data = {"a": cst.test_data((4,))}
    with pytest.raises(cst.ConstellationError):
        cst.reference_run(g, data)
    with pytest.raises(cst.ConstellationError):
        rt.run(g, data)


def test_nearest_rank_percentile():
    path = Path(__file__).resolve().parents[1] / "experiments" / "llm_baseline.py"
    spec = importlib.util.spec_from_file_location("llm_baseline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    xs = list(range(1, 21))
    assert [mod.pct(xs, q) for q in (0, 50, 95, 99, 100)] == [1, 10, 19, 20, 20]
    assert mod.pct(range(1, 11), 50) == 5
