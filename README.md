# Project Constellation: Phase 0

Feasibility program for a Windows 11 runtime that splits render passes across
two dissimilar GPUs (no SLI/NVLink). The decision was to run a small,
statistically gated Phase 0 before building the runtime.

- `docs/phase0/` holds the program record: overview, lab plan, experiments,
  go/no-go gates, errata, the adversarial review, outreach drafts (send-locked)
  and the source-freeze records.
- `src/`, `results/` and `tests/test_*_sim.py` are the zero-hardware simulators
  (decline-logic admission policy, split-frame boundary controller) and their
  results.
- `tools/probe/` is the Windows topology probe (C++/CMake) and the fail-closed
  bench-acceptance script.
- `tools/observed_manifest.py` validates probe captures plus the operator record
  into an observed manifest; `tests/test_observed_manifest.py` and
  `tests/raw_json_sweep.py` are its regression suite and raw-byte parser sweep.

## Status

Source frozen at the Round-8 digests (`docs/phase0/source-freeze-round8-v3.yaml`).
The bench-acceptance protocol v3 is awaiting a ruling. No G1 credit has been
granted, and studio and anti-cheat outreach remains send-locked.

## Checks

    python3 tests/test_observed_manifest.py
    python3 tests/raw_json_sweep.py
    python3 tests/test_decline_sim.py
    python3 tests/test_sfr_sim.py

Files are committed byte-exact (`.gitattributes: * -text`). Do not let an editor
or git setting convert line endings, or the pinned digests will not match.
