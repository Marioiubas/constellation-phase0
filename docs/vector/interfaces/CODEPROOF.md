# CodeProof: capability evidence as an acceptance report

Status: draft v1. The converter exists. It was checked against CodeProof's published
acceptance-report schema 1.x, then **tested with `codeproof gate` from CodeProof v0.36.0**
(built from tag `v0.36.0`). The gate read the reports and applied the example policy as
described below: block with one export, block on a synthetic 1.39× spread, accept two identical
exports. Evidence and limits are in `results_runtime/codeproof_gate_v0.36.0/`. Other CodeProof
versions, and sealed or signed reports, are untested.

## Why this shape
- CodeProof keeps candidate and evaluation authority separate, and never treats missing or
  inconclusive evidence as a pass.
- Constellation therefore emits evidence only:
  - every check is `kind: "observed"` with `verdict: "info"`;
  - the report's own verdict is `info`.
- Acceptance comes from a CodeProof policy whose rules compare the checks' `measurements`.
- Nothing is labelled `statistical`. The export carries sample quantiles, not confidence
  intervals, and CodeProof requires `n`, `trials`, a method and an interval for statistical
  evidence.

## Producing it
```bash
python python/experiments/cst_interfaces.py codeproof exportA.json exportB.json -o constellation-report.json
```
- All exports must come from the same node with the same devices; otherwise the converter
  refuses with exit code 2.
- `codeproof seal` can seal the report. Unsealed, a gate grades it `unverified`.

## Report contents
| Field | Value |
|---|---|
| `schema_version` | `1.0.0` |
| `subject` | `kind: infrastructure`, `name: constellation-node/<os>-<arch>/<gpu names>`, `version`: the exports' source commit(s) |
| `sources[]` | One entry per export: `kind: constellation.capability_export/v1`, file name, and `sha256:` digest of the file |
| `limitations[]` | The export's validity statements, plus "verdict info", "one export is one draw" and "unsealed" |

**Checks.** Ids are stable and can be matched with globs.
- `constellation.compute.<device>.<op>.<m>x<n>x<k>.<cold|warm|cooling|unlabelled>`. Measurements:
  - `exports`, `exports_expected`, `samples_total`;
  - `median_s_lo`, `median_s_hi`, `median_spread` (hi / lo across exports);
  - `p90_over_p10_max` (the worst within-export spread).
- `constellation.link.<device>.<h2d|d2h>`. Measurements: `exports`, `exports_expected`,
  `bandwidth_lo`, `bandwidth_hi`, `bandwidth_spread`.

With one export every spread is 1.0 by construction. The same holds for any group that appears
in only one of several exports, which happens because clock-state labels can differ between
runs. A stability rule therefore has to be paired with a rule requiring `exports ≥ 2`, as in the
example policy below. Otherwise it passes vacuously. Both cases were seen with
`codeproof gate` v0.36.0 (`results_runtime/codeproof_gate_v0.36.0/`).

## Example policy (`examples/codeproof_policy.example.toml`)
```toml
[policy]
name = "constellation-capability-example"
version = "1.0.0"
subjects = ["infrastructure"]
on_inconclusive = "escalate"

[[rules]]
id = "repeated-exports"
checks = "constellation.compute.*"
kinds = ["observed"]
metric = "exports"
min = 2
min_checks = 1

[[rules]]
id = "warm-matmul-run-to-run"
checks = "constellation.compute.*.matmul.*.warm"
kinds = ["observed"]
metric = "median_spread"
max = 1.25
min_checks = 8
```
This is an illustration of the mechanism. The thresholds are not recommendations, and the
semantics come from the schema's descriptions only. By the figures transcribed from the two M4
exports (the earlier file was not kept), warm Metal 512³ matmul medians were 1.15 and 0.83 ms.
That is a spread of 1.39, so this example policy would block.

## Not covered
- **Estimator accuracy** (`results_runtime/estimators_m4/`): it would become `statistical`
  checks once intervals exist under a protocol addendum written before computing them.
- **Graphics or model-level claims:** none exist to report.
- **Signing:** keys and seals belong to the CodeProof operator, not to this converter.
