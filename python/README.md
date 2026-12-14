# Constellation Python layer

`constellation` is the Python face of the Constellation runtime. It has two parts:

* `constellation._native`: a Rust extension built with PyO3 (abi3, CPython 3.10+) from `crates/constellation-py`.
* `constellation/*.py`: plain Python wrappers, data conversion and the NeuralSurgeon integration.

## Build and test

Run these from the repository root. Everything installs into `.venv`; nothing is installed globally.

```sh
python3 -m venv .venv
.venv/bin/pip install maturin pytest numpy
(cd python && VIRTUAL_ENV=$PWD/../.venv ../.venv/bin/maturin develop --release)
.venv/bin/python -m pytest python/tests -q
```

## API sketch

```python
import constellation as cst

rt = cst.Runtime(virtual_cpus="slow:3")          # Metal + CPU + a throttled virtual CPU
for d in rt.devices():
    print(d["id"], d["name"], d["backend"], d["kind"], d["op_names"])
print(rt.backend_status())                        # CUDA/HIP/L0/Vulkan/D3D12: available=False here

g = cst.Graph()
a, b = g.input("a", (256, 256)), g.input("b", (256, 256))
g.output((a @ b).relu(), "y")

res = rt.run(g, {"a": A, "b": B}, mode="auto")    # also "hetero" or "single:<id>"
outputs, report = res                             # outputs["y"] is a numpy array when numpy is installed
res.devices_used, res.decision, res.node_prediction_mape()
rt.cost_report()                                  # cost model judged on prediction error
```

The low-level API (one device, no scheduler) is `rt.device(i).run_op(op, (m, n, k), inputs, out_len)`, with `alloc`, `write`, `read`, `free` and `launch` underneath it.

Tensor data can be any of: a NumPy array, `array('f')`, a `memoryview`, nested lists, or little-endian float32 `bytes`. Results come back as NumPy arrays when NumPy is installed. Otherwise they are `array('f')`, or you can pass `as_numpy=False` to get that form anyway.

Errors raise `constellation.ConstellationError`. Its `args` are `(message, code, kind)`, where `code` is the Rust `Error::code()` (the same code the C ABI uses). `cst.error_kind(e)` returns the variant name, for example `"unavailable"`, `"timeout"` or `"invalid_graph"`.

Testing hooks:

* `inject_fault="<dev>:<after>:<fail|hang>"` wraps a device in `FaultyDevice`.
* `virtual_cpus` adds throttled CPU devices, so heterogeneous scheduling can be exercised on one machine.

## NeuralSurgeon

`constellation.neuralsurgeon` never imports `torch` or `neuralsurgeon` when the package is imported:

* `available()` tells you whether both packages can be imported.
* `topology_snapshot(rt)` works without either package.
* `attach_topology(rt)` records a `constellation_topology` event in the active NeuralSurgeon session.
* `TorchOffload(rt)` runs these ops through the runtime: `matmul`, `add`, `mul`, `scale`, `relu`, `softmax_rows` and `sum`. Each call logs `constellation/*` scalars (wall time, predicted makespan, per-node prediction MAPE, whether the plan was heterogeneous) through `neuralsurgeon.log`. Gradients do not flow through offloaded ops.

If torch or neuralsurgeon is missing, the torch tests skip and the import-guard tests check for a clean `ImportError`.

## Experiments

`experiments/admission_sweep.py` varies the matrix size of a two-branch graph. For each size it records:

* the decision from the net-margin admission rule: admitted or not, the reason, the predicted net margin and its LCB;
* the measured median wall time on a single device and with forced heterogeneous placement, and the measured margin between them;
* whether the decision agreed with the measured margin;
* the per-node prediction error.

The script writes all of this to JSON.

```sh
.venv/bin/python python/experiments/admission_sweep.py --sizes 8,32,96,192 --out admission_sweep.json
```
