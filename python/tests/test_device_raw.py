"""Raw single-op launches on every device against the reference oracle.

On Apple Silicon this executes every op of the portable op set on the M4
GPU through Metal (from Python); Metal being unavailable there is a failure."""

from __future__ import annotations

import pytest

import constellation as cst
from conftest import ON_APPLE_SILICON

# (op, (m, n, k), input lengths, output length, alpha, value)
def cases(scale: int):
    n = 1000 * scale + 7
    m, k, nn = 33, 64 * scale, 17
    return [
        ("fill", (1, n, 1), [], n, 1.0, 0.75),
        ("copy", (1, n, 1), [n], n, 1.0, 0.0),
        ("add", (1, n, 1), [n, n], n, 1.0, 0.0),
        ("mul", (1, n, 1), [n, n], n, 1.0, 0.0),
        ("scale", (1, n, 1), [n], n, -1.5, 0.0),
        ("saxpy", (1, n, 1), [n, n], n, 0.5, 0.0),
        ("relu", (1, n, 1), [n], n, 1.0, 0.0),
        ("matmul", (m, nn, k), [m * k, k * nn], m * nn, 1.0, 0.0),
        ("reduce_sum", (1, n, 1), [n], 1, 1.0, 0.0),
        ("softmax_rows", (m, nn, 1), [m * nn], m * nn, 1.0, 0.0),
    ]


def _check(dev: cst.DeviceHandle, op, dims, lens, out_len, alpha, value, seed=0):
    ins = [cst.test_data(L, seed + i, as_numpy=False) for i, L in enumerate(lens)]
    ref, rtol, atol = cst.reference_op(op, dims, ins, alpha, value, as_numpy=False)
    got, comp = dev.run_op(op, dims, ins, out_len, alpha, value, timeout_s=30.0, as_numpy=False)
    assert comp["ok"], comp
    assert comp["host_time"] >= 0
    assert cst.allclose(got, ref, rtol, atol), (dev.info["name"], op, cst.max_abs_diff(got, ref))


def test_every_op_on_every_device(rt):
    assert set(op for op, *_ in cases(1)) == set(cst.OPS)
    for d in rt.devices():
        dev = rt.device(d["id"])
        for case in cases(1):
            assert dev.supports(case[0])
            _check(dev, *case)


def test_metal_every_op_large(rt, metal_id):
    if metal_id is None:
        if ON_APPLE_SILICON:
            pytest.fail("Metal must be available on Apple Silicon")
        pytest.skip("no Metal device")
    dev = rt.device(metal_id)
    big = cases(8)  # matmul k = 512
    big[8] = ("reduce_sum", (1, 1 << 20, 1), [1 << 20], 1, 1.0, 0.0)
    for case in big:
        _check(dev, *case, seed=5)


def test_raw_buffer_round_trip(rt):
    dev = rt.device(0)
    h = dev.alloc(64)
    try:
        dev.write(h, list(range(16)))
        assert list(dev.read(h, 16, as_numpy=False)) == [float(i) for i in range(16)]
        dev.write(h, [9.0, 8.0], offset=8)
        assert list(dev.read(h, 4, as_numpy=False)) == [0.0, 1.0, 9.0, 8.0]
    finally:
        dev.free(h)


def test_raw_api_only_touches_its_own_idle_buffers(rt):
    dev = rt.device(0)
    # A handle never allocated through the raw API (for example one the
    # runtime's executor owns) is refused, not freed/overwritten.
    for call in (lambda: dev.free(987654321),
                 lambda: dev.write(987654321, [1.0]),
                 lambda: dev.read(987654321, 1, as_numpy=False)):
        with pytest.raises(cst.ConstellationError):
            call()
    h = dev.alloc(16)
    with pytest.raises(cst.ConstellationError):
        dev.launch("fill", (1, 4, 1), [], 987654321, value=1.0)
    # Handles are shared by every handle object of the same device.
    other = rt.device(0)
    other.write(h, [1.0, 2.0, 3.0, 4.0])
    out = other.alloc(16)
    c = dev.launch("relu", (1, 4, 1), [h], out)
    assert c["ok"], c
    assert list(dev.read(out, 4, as_numpy=False)) == [1.0, 2.0, 3.0, 4.0]
    other.free(out)
    other.free(h)
    with pytest.raises(cst.ConstellationError):
        dev.free(h)  # double free refused


def test_huge_read_raises_instead_of_aborting(rt):
    # An absurd byte count must raise (fallible host allocation), never
    # abort the interpreter in the Rust allocator.
    dev = rt.device(0)
    h = dev.alloc(16)
    try:
        with pytest.raises(cst.ConstellationError):
            dev._d.read(h, 1 << 62, 0)
        # A size the allocator would grant lazily (64 GiB) must be refused
        # by the range check before any host memory is touched.
        with pytest.raises(cst.ConstellationError):
            dev._d.read(h, 1 << 36, 0)
        with pytest.raises(cst.ConstellationError):
            dev._d.read(h, 16, 4)  # in-range size, out-of-range offset
        assert len(dev.read(h, 4, as_numpy=False)) == 4
    finally:
        dev.free(h)
