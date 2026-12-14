# Item 9 — Correctness, Latency, Power, Memory, and Transfer Accounting

One measurement discipline for every Phase 0 result. Anything not captured this way does
not exist for gate purposes.

## Image correctness

| Tier | Applies to | Test |
|------|-----------|------|
| T0 bitwise | Same adapter+driver replay | SHA-256 equality of accumulation buffer |
| T1 epsilon | Cross-adapter contribution (EXP-RT blend inputs) | Per-channel abs/rel tolerance + max-ULP bound, documented per scene |
| T2 perceptual | Final frames vs single-GPU reference | SSIM ≥ 0.999 and FLIP error below per-scene threshold on tonemapped output |
| Seam | EXP-SFR boundary | Gradient-discontinuity metric in a ±8 px band along the boundary vs reference; threshold per scene |
| Temporal | 120-frame windows | Per-pixel delta variance vs reference sequence (shimmer/flicker); NaN/Inf count must be zero |

Every failed image test quarantines the run and files the frame + inputs as a
reproducible case (blueprint §35: wins with seams/ghosting fail).

## Frame time and latency

- **Distributions, never averages** (§35): median, p90, p95, p99, p99.9, 1% low, 0.1% low
  per block; plots retain full CDFs.
- PresentMon 2.x per run: `msBetweenPresents`, `msUntilDisplayed`, dropped frames,
  present mode (must be recorded — an unexpected present-mode change invalidates a block).
- Component breakdown per frame: CPU submit, GPU busy per adapter, cross-adapter wait,
  present queue — reconstructed from ETW + renderer timestamps; the cross-adapter wait
  term is the direct evidence line for "sync cost erased the gain".
- Input-to-photon on LAB-A where the hardware rig exists; otherwise the PresentMon
  chain stands in, stated explicitly in the report.

## Power and thermals

- Per-GPU rail power (NVML/ADLX, ≥10 Hz) + wall power (≥1 Hz), aligned by timestamp.
- Report per block: J/frame, average W per adapter, perf/W vs primary-only twin. A plan
  that wins frame time but costs disproportionate energy is reported as such (the §16
  objective carries an energy term; Phase 0 measures it, doesn't optimize it).
- Clocks/temps logged; a block is annotated `thermally_compromised` if either GPU
  throttles below its sustained baseline from item 2's session sanity check.

## Memory

- `QueryVideoMemoryInfo` time series per adapter per process (budget, usage, reservation);
  peak working set vs budget with the blueprint's 10–20% headroom rule (§37) evaluated.
- Residency events (Evict/MakeResident) and page-fault/DRED breadcrumbs on any anomaly.
- Duplication ledger for EXP-RT: bytes duplicated on the secondary by asset class —
  the number that decides whether 8 GB secondaries are viable at all.

## Transfer accounting

- Every cross-adapter byte attributed to a named graph edge (pass → pass), per frame:
  payload bytes, wire time (GPU timestamps), route (from item 4's identification),
  queue, and the fence wait it gated.
- Reconciliation: measured bytes/times vs the cost-model prediction from item 4 curves;
  median model error reported — **>20% median error fails the G2 evidence bar** because
  the product thesis depends on the runtime predicting costs well enough to decline bad
  offloads.

## Run manifest (attached to every block)

```jsonc
{
  "schema": "constellation-run/0",
  "bench": "LAB-A", "topology_manifest_sha": "...",
  "driver_fingerprint_sha": "...", "binary_git_hash": "...",
  "scene_sha": "...", "camera_sha": "...", "settings_sha": "...",
  "experiment": "EXP-RT | EXP-SFR | baseline",
  "block": { "index": 0, "arm": "primary_only | offload", "frames": [0, 18000] },
  "environment": { "ambient_c": 24.1, "present_mode": "...", "hags": true, "rebar": true },
  "instruments": { "presentmon": "2.x", "nvml": "...", "wall_meter": "..." }
}
```

Results storage: one directory per block containing manifest, metrics JSON, CDF data,
image hashes, and quarantined artifacts; benches sync to the repository's results store
after each session. Every number in the go/no-go report must resolve to a block directory.
