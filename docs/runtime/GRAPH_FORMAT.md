# Graph and inputs JSON (CLI `run --graph`, `mesh-run`, ComputeMesh tasks)

A graph file is `constellation_core::Graph` serialized by `Graph::to_json`
and read by `Graph::from_json`, which validates it (ids dense and in order,
single producer per tensor (SSA), nodes in topological order, shapes
consistent with each op, at most `u32::MAX` elements per tensor).

```json
{
  "tensors": [
    {"id": 0, "name": "a", "shape": [64, 64], "dtype": "F32", "role": "input", "producer": null},
    {"id": 4, "name": "matmul_0", "shape": [64, 64], "dtype": "F32", "role": "intermediate", "producer": 0}
  ],
  "nodes": [
    {"id": 0, "op": {"op": "matmul"}, "inputs": [0, 1], "output": 4},
    {"id": 3, "op": {"op": "scale", "alpha": 0.5}, "inputs": [6], "output": 7}
  ],
  "inputs": [0, 1, 2, 3],
  "outputs": [9, 10]
}
```

* `tensors[i].id == i` and `nodes[i].id == i`. `role` is `input` (supplied
  at run time, `producer: null`) or `intermediate` (`producer` = node id).
* `dtype` is `F32` (the only dtype in v0.1).
* `op` is tagged by `"op"` (snake case) and carries its parameters:
  `{"op":"fill","value":v}`, `copy`, `add`, `mul`,
  `{"op":"scale","alpha":a}`, `{"op":"saxpy","alpha":a}` (`alpha*x + y`,
  inputs `[x, y]`), `relu`, `matmul` (`[m,k] x [k,n]`), `reduce_sum`
  (any shape -> `[1]`), `softmax_rows` (`[m, n]`, per row, max-subtracted).
* `inputs` / `outputs` list tensor ids in declaration order; outputs are
  returned by name.

## inputs.json

Name-keyed, one flat row-major f32 array per graph input, exactly `numel`
values each; missing or unknown names are errors:

```json
{"a": [0.1, -0.5, ...], "b": [...], "c": [...], "d": [...]}
```

`constellation export-demo --size N --graph graph.json --inputs inputs.json`
writes a valid pair. `constellation run --graph graph.json` without
`--inputs` uses deterministic test data (`core::reference::test_data`).

## Results

* `run --out r.json`: `{"outputs": {name: [f32]}, "report": ExecutionReport,
  "checks": [{"output","max_abs_err","bound","ok"}], "verified": bool}`.
* `mesh-run` / `cmesh-task`: `out/result.json` = `TaskSummary`
  (`env`, `ok`, `outputs` by name, `report`, `error`) and `out/report.txt`
  (per-device predicted vs actual time, MAPE, transfers, memory, faults).
  Files are written atomically (temp + rename), so a retried attempt never
  sees a torn file. Exit 0 iff the run succeeded.

## CLI exit codes

0 success; 1 error (message on stderr) or failed task run; 2 usage error
(clap); 3 result outside the verification bound against the CPU reference.
