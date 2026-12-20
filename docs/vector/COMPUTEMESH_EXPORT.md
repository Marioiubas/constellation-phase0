# ComputeMesh capability and calibration export (schema `constellation.capability_export/v1`)

Status: **draft v1, for independent review.** It has run on one machine (Apple M4). It changes
neither the ComputeMesh contract nor the runtime's scheduling behaviour, and nothing in it
counts toward G1/G2 or VC0–VC3.

## Why a separate document
ComputeMesh (checked read-only against 1.2.0–1.3.0-rc.1) advertises a worker through two
structures:
- `NodeInfo`: free-form `tags`, at most 64 tags of at most 64 bytes each.
- `GpuInfo`: index, name, VRAM, kind, plus the informational `uuid`, `driver` and
  `compute_capability`.

Neither has a field for measured performance, and the integration rules forbid changing
ComputeMesh from this repo. Measured capability therefore travels as a separate, versioned JSON
file, which joins to the worker's advertisement through shared keys. Packing numbers into tags
was rejected: the size limits would force rounding, and tags are matched as exact strings, so
they would carry no sample counts or spread.

## Producing it
```bash
constellation mesh-capabilities --out capability.json --source-commit "$(git rev-parse --short HEAD)"
```

**Defaults** (all overridable):
- Cold pass: 9 samples per (op, size), 300 ms idle before each sample.
- Warm pass: 5 samples per (op, size), 500 ms of sustained load before each batch.
- Element sizes 64K–4M, square matrix edges 64–512, and the runtime's transfer sizes.
- `--quick` is for smoke checks only.

**Cost:** 262–264 s of wall time on the M4, both devices.

**How it measures:** the runtime's own calibration path. A recording wrapper around the cost
model (`constellation_computemesh::capability::RecordingCostModel`) keeps every labelled sample,
and the export reports raw-sample statistics. The wrapper changes no predictions.

## Delivering it through ComputeMesh (existing surfaces only)
Run it as an ordinary job on the worker and collect the file:
```bash
cmesh submit -n cst-capabilities --require constellation --cpus <all logical CPUs> --gpus <all GPUs> --collect 'out/**' -- constellation mesh-capabilities --out out/capability.json
```
- Reserve the whole machine, so that no other task runs during calibration and distorts the
  timings. Even so, ComputeMesh cannot stop processes outside the mesh.
- ComputeMesh has no way to send a job to one named worker other than through tags. To measure a
  specific worker, give it a unique tag and `--require` that tag.
- Fetch the result with `cmesh fetch <id>`.
- The export contains no hostname. Identify the worker from `cmesh job <id>`, which names the
  worker that ran the task.

## Joining it to ComputeMesh's view
- `computemesh.tags` and `computemesh.gpus` are what `constellation mesh-tags` advertises for the
  worker (same code).
- `devices[].computemesh_gpu_index` is the `GpuInfo.index` that ComputeMesh hands out in
  `CMESH_GPUS` / `CUDA_VISIBLE_DEVICES`. It is `null` for CPUs.
- Every statistic refers to a device by `devices[].key`, the runtime's stable key
  `<backend>|<physical id or uuid or ->|<name>`.

## Fields
| Field | Meaning |
|---|---|
| `schema`, `produced_at_unix`, `producer{name, version, source_commit}` | Provenance |
| `node{os, arch, logical_cpus}` | Machine facts (no hostname or user name) |
| `computemesh{contract, tags, gpus}` | Read-only mirror of the advertisement |
| `devices[]` | `key`, `computemesh_gpu_index`, `backend`, `kind`, `name`, `vendor`, `driver`, `memory_bytes`, `unified_memory` |
| `calibration.protocol[]` | How the samples were taken |
| `calibration.compute[]` | Per (device, op, m, n, k, clock state): `work` (flops + bytes), `samples`, `median_s`, `mean_s`, `p10_s`, `p90_s`, `min_s`, `max_s` |
| `calibration.links[]` | Per device and direction (`h2d` / `d2h`): `bandwidth_bytes_per_s`, `latency_s`, `measured` |
| `calibration.sync[]` | Per device: per-submission overhead, `samples` and `median_s` |
| `calibration.failures[]` | Devices whose calibration failed |
| `validity[]` | Fixed statements about what the numbers mean (below) |

## Rules for consumers
1. **Match the clock state.** In the controlled estimator study
   (`results_runtime/estimators_m4/`), cold and warm kernel times differed 1.1–6.4× and pooled
   estimators had 22–39% placement regret. A consumer that ignores `state` repeats that error.
2. **Use the statistics as given.** The file reports median, mean and spread because the best
   central estimate is unresolved. The underprediction tail is real: p90 actual/predicted was
   1.5–1.8 even for state-conditional estimators.
3. **Don't extrapolate.** Values cover Constellation's own kernels at the listed sizes only:
   no other software, no model workloads and no other sizes.
4. **Read link figures carefully.** They describe the runtime's host staging path, not
   interconnect peaks. `latency_s` is the intercept of a line fitted to 4 transfer sizes. On the
   M4 it came out at 0.0–0.1 µs, below what the fit can resolve, so treat it as "not resolved",
   not as zero.
5. **Treat devices separately.** Report and schedule each device's memory on its own; nothing
   here implies pooled or unified memory across devices.
6. **Treat one export as one draw.** Two consecutive exports on the same M4, 9 minutes apart,
   disagreed materially:
   - the cold CPU 512³ matmul median was 8.13 ms in one and 2.01 ms in the other (cold-CPU timing
     has two modes, and 9 samples don't settle which one dominates);
   - Metal staging bandwidth was 15 GB/s in one and 52–58 GB/s in the other.

   Take at least two exports, and treat any value that differs between them by more than its
   p10–p90 range as unstable.

   A second pair of exports, taken under desktop load (load average up to 12.9), differed more:
   - the median spread was 1.56–1.61× on CPU groups;
   - some warm-pass Metal samples were labelled `cooling` or `cold`, so the two exports did not
     contain the same groups;
   - one group labelled warm ran at the cold time.

   A later back-to-back pair at low load (load 2.2–4.7) contained identical groups with correct
   labels, and every group agreed within 1.23×. Cold CPU timings still differed up to 4.6× from
   the first export, taken in an earlier session. Take the exports for a stability check in
   different sessions.

   A later-session export (session 3) did that. Labels held and cold Metal was stable, but cold
   CPU moved by more than 25% in 26 of 40 groups. The CodeProof gate blocked the
   cross-session pair on one small warm CPU matmul (spread 1.46).

   Expect the set of groups to differ between exports. Take exports on an idle machine, and
   treat labels from a loaded one as unreliable (`results_runtime/computemesh_export_m4/README.md`).
7. **Re-measure after changes.** Re-run after any driver, OS, firmware or hardware change, and
   whenever `producer.version` changes. The file records when and with what it was made, not how
   long it stays valid.

## Versioning
`v1` may gain optional fields. Renaming, removing or changing the meaning of a field means
`v2`. Consumers should reject an unknown `schema` value instead of guessing.

## Measured example
`results_runtime/computemesh_export_m4/`: Apple M4, Metal + CPU, source `54047c3`. See its
README for the second export's figures and the run-to-run comparison.

## Not done
- CUDA: no export from an NVIDIA machine yet. The Windows PC runbook (X3–X5) adds it as a
  follow-up step.
- No ComputeMesh-side consumer exists. Whether ComputeMesh, or IntelligenceOS above it, uses the
  file is that project's decision.
- Interfaces for NeuralSurgeon, deterministic simulation engines and CodeProof: drafts in `docs/vector/interfaces/` (offline converters only; nothing on the consumer side is built).
