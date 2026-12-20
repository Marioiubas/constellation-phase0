# Integration interfaces: NeuralSurgeon, simulation engines, CodeProof

Status: **draft v1, for independent review.** These documents define file formats and offline
converters. They add no runtime functionality, change no other repository, and grant nothing
toward G1/G2 or VC0–VC3.

## What exists
| Consumer | Question it answers | Constellation produces | Doc |
|---|---|---|---|
| NeuralSurgeon | How much of this workload does Constellation's measured evidence cover at all? | A coverage report from a workload profile plus a capability export | [NEURALSURGEON.md](NEURALSURGEON.md) |
| Deterministic simulation engines | What service and transfer times should a simulated node use? | A flat CSV in integer nanoseconds | [SIMULATION_TABLE.md](SIMULATION_TABLE.md) |
| CodeProof | Does this node's measured capability meet a stated policy? | A CodeProof acceptance report (schema 1.x) whose checks are all `observed` with verdict `info` | [CODEPROOF.md](CODEPROOF.md) |

All three start from the same source: the capability export
(`constellation.capability_export/v1`, see [../COMPUTEMESH_EXPORT.md](../COMPUTEMESH_EXPORT.md)).

**Converters:** `python/experiments/cst_interfaces.py`
- Standard library only. Reads files and writes one file.
- Never imports the runtime, opens a device or touches another repository.
- Tests: `python/tests/test_interfaces.py`.

```bash
python python/experiments/cst_interfaces.py codeproof EXPORT.json [EXPORT2.json ...] -o report.json
```
```bash
python python/experiments/cst_interfaces.py sim-table EXPORT.json -o table.csv
```
```bash
python python/experiments/cst_interfaces.py coverage PROFILE.json EXPORT.json -o coverage.json
```

## Canonical contract
The canonical versions of these contracts are kept with the owner's other cross-engine
contracts. The documents here are the public specification of each format. If the two ever
disagree, the canonical contract wins, and this directory is corrected.

## Rules shared by all three
1. **Constellation reports and never judges.** No output says pass, accept, faster or
   recommended. Thresholds belong to the consumer's own policy.
2. **Clock state stays attached.** Every timing carries `cold` / `warm` (or `unlabelled`). A
   consumer that merges states repeats the 22–39% placement regret measured in
   `results_runtime/estimators_m4/`.
3. **One export is one draw.** Two M4 exports of the same code differed up to 4× on some groups
   (`results_runtime/computemesh_export_m4/README.md`). Interfaces that can take several exports
   (CodeProof) expose the spread; the others say which single export they used, by digest.
4. **Formats are strict.** Inputs carrying a wrong `schema`, NaN, Infinity or non-positive
   sizes are refused with exit code 2, not coerced.
5. **No identity leaks.** No hostname, user name or local path is written. Devices are named
   `cpu`, `metal0`, `cuda1` …, where the number is the ComputeMesh `GpuInfo.index`. Each output
   maps the labels back to the export's device keys.
6. **Versioning.** Every format has a `/vN` name. Optional additions keep the version.
   Renaming, removing or changing the meaning of a field makes a new version.

## Not done
- Nothing on the consumer side is built: no NeuralSurgeon profile producer, no simulation-engine
  reader and no CodeProof policy in use. Each doc lists what its consumer would need, as a proposal to
  that project's owner.
- The CodeProof output was checked against the published 1.x schema's required fields and
  enums only. Gate compatibility stays **unverified** until the report is tested against a
  current, pinned CodeProof binary. The locally installed CodeProof is 0.7.1, which has no `gate`.
- The estimator study (`results_runtime/estimators_m4/`) is not converted. It would need
  confidence intervals, and the pre-registered protocol didn't define any. Adding them needs a
  protocol addendum written before the computation.
