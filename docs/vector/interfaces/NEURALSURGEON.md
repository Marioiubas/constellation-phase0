# NeuralSurgeon: workload profile and coverage (`constellation.workload_profile/v1`)

Status: draft v1. Constellation's side (the coverage converter) exists. NeuralSurgeon's side,
which would produce the profile, does not, and this doc proposes it to the NeuralSurgeon owner.

## Purpose
Before anyone asks whether Constellation could speed up a NeuralSurgeon workload, a narrower
question has to be answered: **which part of the workload did Constellation actually measure?**
The coverage report answers only that. It predicts no speed-up and authorizes no offload.

## What exists today
`python/constellation/neuralsurgeon.py`:
- `topology_snapshot` / `attach_topology` write devices and links into a NeuralSurgeon run.
- `TorchOffload` logs per-call wall time and predicted makespan.

It records no tensor shapes, so it can't produce a profile. Adding shapes would expand runtime
functionality, so that is deliberately not done here.

## Profile format (produced by NeuralSurgeon or a script beside it)
```json
{
  "schema": "constellation.workload_profile/v1",
  "producer": {"name": "neuralsurgeon", "version": "0.1.0.dev0"},
  "workload": {"name": "…", "phase": "training|inference|replay", "model_digest": "sha256:…|null", "steps_profiled": 10},
  "ops": [
    {"op": "matmul", "m": 512, "n": 512, "k": 512, "dtype": "f32", "count": 600, "self_time_s": 0.9}
  ],
  "other_time_s": 1.1
}
```
| Field | Rule |
|---|---|
| `op` | Any string. Only runtime op names (`matmul`, `add`, `mul`, `scale`, `saxpy`, `relu`, `softmax_rows`, `reduce_sum`, `copy`, `fill`) can be covered. Anything else is classed `unsupported`. Keep such ops in the profile, so that the shares stay honest |
| `m`, `n`, `k` | Positive integers. Matmul is (m×k)·(k×n). Elementwise ops are `m=1, n=elements, k=1`. `softmax_rows` is `m` rows of `n` |
| `dtype` | Framework dtype name, lower case. The runtime implements `f32` only |
| `count` | Positive integer: calls in the profiled window |
| `self_time_s` | Optional, non-negative. If every entry has it, shares are by time; otherwise by count |
| `other_time_s` | Optional. Time in the window spent on ops not listed, counted as `unmapped` |

A worked example (synthetic) is in `examples/workload_profile.example.json`.

**Proposed producer, for the NeuralSurgeon owner to decide:**
- A `torch.profiler` pass over a few steps, grouped by input shape.
- Map aten op names to the vocabulary above, and keep everything unmapped in `other_time_s`.
- Emit the file as a run artifact or a `constellation_workload_profile` event.

Nothing here assumes NeuralSurgeon's internal APIs; they were not verified for this purpose.

## Coverage (Constellation side)
```bash
python python/experiments/cst_interfaces.py coverage profile.json export.json -o coverage.json
```
For each device in the export, every profile entry gets a class:

| Class | Meaning |
|---|---|
| `measured` | This exact op and size was measured on this device |
| `within_range` | Same op, element volume m·n·k inside the measured range. The runtime would interpolate; that is a prediction, not a measurement |
| `outside_range` | Same op, outside the measured range |
| `unmeasured` | Op implemented, but the export has no measurement of it on this device (for example, its calibration failed) |
| `unsupported` | Op or dtype not implemented |
| `unmapped` | `other_time_s` |

**Example output.** The synthetic example profile against the M4 export gives 22% measured,
6% within range, 40% outside range, 10% unsupported and 22% unmapped, the same on `cpu` and
`metal0`. A large outside-range share is a reason to measure more sizes before anything else.

## Limits
- Coverage is by size only. Two workloads with the same shapes but different data layout or
  fusion behave differently, and the profile can't express that.
- The profile describes the device and framework it was recorded on, not Constellation's
  devices. A profile from CUDA PyTorch says nothing about Metal timings.
- `within_range` uses element volume. Non-square matmuls of the same volume can differ widely.
