# Simulation calibration table (`constellation.sim_calibration_table/v1`)

Status: draft v1. This is the public specification of the format. The canonical contract is
kept with the owner's other cross-engine contracts. If the two ever disagree, the canonical
contract wins, and this page is corrected.

## Purpose
Deterministic simulation engines need service and transfer times for simulated nodes. This
table gives them Constellation's measured times in a form any engine can read, whatever its
language: no JSON parser, no floating-point parsing, and no dependency on Constellation.

## Design properties
- **Plain CSV,** with `#` comment lines before the header.
- **Integer units only.** Durations are integer nanoseconds and bandwidths integer bytes per
  second. An engine with integer logical time converts with one documented tick length; no
  float parsing differences between languages.
- **Deterministic.** The same export gives byte-identical output, with rows sorted.
- **Traceable.** The header names the source export by its sha256 digest and the producer
  commit.

These are properties of the format. They don't assume anything about the language or
architecture of any consumer. An engine that can read the JSON capability export may use that
directly; the table exists for engines that prefer integer, parser-free input.

## Producing it
```bash
python python/experiments/cst_interfaces.py sim-table export.json -o table.csv
```

## Format
```
# schema: constellation.sim_calibration_table/v1
# source: constellation.capability_export/v1 sha256:<digest of the export>
# source_commit: <producer commit>
# device metal0 = metal|uuid:…|Apple M4
# device cpu = cpu|-|Apple M4
row,device,op,m,n,k,state,samples,min_ns,p10_ns,median_ns,p90_ns,max_ns,bandwidth_bps,latency_ns
compute,cpu,add,1,65536,1,cold,9,151750,152959,161458,164833,174792,,
link,metal0,h2d,,,,,,,,,,,51491060606,
sync,metal0,,,,,,14,,,288876,,,,
```
| `row` | Filled columns |
|---|---|
| `compute` | `device, op, m, n, k, state, samples`, `min_ns ≤ p10_ns ≤ median_ns ≤ p90_ns ≤ max_ns` |
| `link` | `device, op` (the direction: `h2d` or `d2h`), `bandwidth_bps`, and `latency_ns`. `latency_ns` is empty when the fitted latency is below 1 µs and so not resolved; that 1 µs cut-off is the converter's convention, not a measured limit |
| `sync` | `device, samples, median_ns`: per-submission overhead |

Empty cells mean "not applicable". Readers should reject a file whose first line names
another schema, and should ignore `#` lines they don't recognise.

## Using it in a simulation (guidance, not a requirement)
- **Compute steps:** draw the service time from the row matching op, size and the simulated
  node's clock state.
  - Only five quantiles are given. Interpolating between them is an approximation; the raw
    samples are not in the export.
  - Use a seeded draw to keep runs reproducible.
- **Transfers:** time is `latency + bytes / bandwidth`. Treat an empty `latency_ns` as an
  unknown value, chosen and recorded by the experiment, not as zero.
- **Clock state:** cold and warm times differed 1.1–6.4× on the M4. A simulated node needs its
  own state, for example cold after an idle gap and warm under sustained load. Otherwise it
  should use one state for the whole run and say which.
- **Tick length:** mapping ticks to nanoseconds is the engine's decision; the table doesn't
  impose one.

## Limits
- A table comes from one export, which is one draw (see the run-to-run comparison in
  `results_runtime/computemesh_export_m4/README.md`). Build tables from at least two exports
  and compare them before trusting simulated differences.
- Sizes are only those measured. Anything else needs an interpolation rule chosen and documented
  by the engine.
- The figures describe one machine's devices running Constellation's own kernels. They don't
  describe a network: no message latency, loss or partition behaviour.
