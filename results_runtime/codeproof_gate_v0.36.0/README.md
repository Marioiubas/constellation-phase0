# CodeProof gate compatibility test (2026-12-20)

This tests whether `codeproof gate` accepts Constellation's acceptance reports
(`python/experiments/cst_interfaces.py codeproof`) and applies a policy to them as
`docs/vector/interfaces/CODEPROOF.md` describes.

## Pinned binary
- CodeProof **v0.36.0**, built with `cargo build --release --locked` from tag `v0.36.0`
  (commit `21a96a6249e8d1fc76aea20e479fb408679afca7`, via `git archive`).
- Binary sha256: `f0ea5eb6aa3d4709aecf1419a6fee4771b3220cdfb06e71389a53c30a0bb1aae`.
  The hash is specific to this build machine and toolchain, so it identifies this test run,
  not the release.

## Inputs
- Policy: `policy.toml`, identical to `docs/vector/interfaces/examples/codeproof_policy.example.toml`.
- Reports (`report_*.json`), all built from `results_runtime/computemesh_export_m4/export_m4.json`
  (sha256 `7e820d04…`):

| Case | Report built from | Expected | Gate outcome | Exit |
|---|---|---|---|---|
| `one` | The M4 export alone | Block: fewer than 2 exports | **block**. `repeated-exports` violated on all 160 checks; `warm-matmul-run-to-run` satisfied vacuously (spread 1.0) | 1 |
| `two` | The M4 export plus a **synthetic** second export, with warm matmul medians ×1.39 | Block: spread 1.39 > 1.25 | **block**. `repeated-exports` satisfied; `warm-matmul-run-to-run` violated on all 8 warm matmul checks (`median_spread=1.39 is above 1.25`) | 1 |
| `same` | The M4 export twice (an identical copy) | Accept | **accept**. All rules satisfied | 0 |
| `idle` | The low-load back-to-back pair `export_m4_idle_a/b.json` | Accept | **accept**. `repeated-exports` satisfied on 160 checks; `warm-matmul-run-to-run` on 8 | 0 |
| `real2` | The M4 export plus the **real** second export `export_m4_r2.json` (taken under load) | Block | **block**. `repeated-exports` violated on 21 groups present in only one export; `warm-matmul-run-to-run` violated on 5 of 8 checks (CPU 64³/256³/512³: 1.53/1.35/1.62; Metal 256³/512³: 4.09/4.31). CPU 128³ was within 1.25. Metal 64³ and 128³ warm exist in one export only, so their spread is 1.0 | 1 |
| `session3` | `export_m4_idle_a.json` plus `export_m4_session3.json` (a later session, about 4 h apart) | Not fixed in advance | **block**. `repeated-exports` satisfied on 160 checks; `warm-matmul-run-to-run` violated on 1 of 8 (CPU 64³ warm: 1.46). The other seven are within 1.25 (CPU 128³/256³/512³: 1.08/1.23/1.21; Metal about 1.0–1.13) | 1 |

The synthetic second export (case `two`) imitates the run-to-run spread seen on the M4. It is
not a measurement. Case `real2` uses two real exports.

## Findings
- **Schema:** CodeProof v0.36.0 reads the reports without error (acceptance schema 1.0.0).
  - It matches check ids with the globs used in the doc.
  - It compares the `measurements` named by `metric` against `min` and `max`.
  - It reports each violation per check.
- **A group present in only one export passes a spread rule vacuously** (case `real2`, Metal
  64³ and 128³ warm). Only a rule on `exports` catches it. Any stability policy needs both rules.
- **One export is not enough on its own:** with a single export, the stability rule is
  satisfied vacuously. Only the `exports ≥ 2` rule catches that case, exactly as the doc warns.
- **Integrity:** every report was graded `unverified`, because none was sealed. The gate also
  warned that the policy digest was not pinned and that no changed paths were given. A real
  pipeline would pass `--policy-digest`, seal the reports and supply `--diff`.
- **Digests:** the digests CodeProof records for each report (`decision_*.json`,
  `evidence[].digest`) are CodeProof's own, not the sha256 of the report file as stored here.

## Not tested
- Sealed or signed reports, `--evidence-key`, policy layering and multiplicity settings.
- CodeProof releases other than v0.36.0.
- Any policy except the example. Its thresholds are illustrative, not recommendations.
