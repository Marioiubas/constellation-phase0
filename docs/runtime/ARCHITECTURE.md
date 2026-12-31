# Constellation runtime: architecture (v0.1)

Constellation is a heterogeneous multi-GPU compute runtime written in Rust.
It takes a DAG of tensor ops, prices every placement and every cross-device
data move with a calibrated cost model, admits a multi-device plan only when
a lower bound on its net gain clears a margin, and runs the plan on
dissimilar devices: Metal, CUDA, HIP, Level Zero, Vulkan, D3D12 and CPU.
Generation tags, quarantine and replanning let it recover when a device
faults partway through a run.

The runtime carries forward the binding decisions of the Phase 0
feasibility program (`docs/phase0/`). In the Phase 0 record those
decisions concern frames and render passes. Here they apply to a general
compute DAG:

| Phase 0 ruling | Where it lives here |
|---|---|
| Net-margin admission `LCB(T_saved - T_secondary - T_transfer - T_sync - T_redundant) > delta`, with hysteresis | `core::admission`, applied by `core::scheduler::Scheduler::plan` |
| Assignment-aware critical-path lower bound (HEFT-style) | `core::scheduler::Scheduler::heft` |
| Generation-tagged resources/fences, quarantine of timed-out work, fallback to the remaining devices | `core::executor::{GenerationGuard, Executor}`, `core::fault` |
| Transfers priced explicitly; cross-adapter moves are never free (N2) | `core::topology`, `Device::read/write`, `PlannedTransfer` |
| Two-hop legs are additive; pipelining converges only to the slower leg | `Topology::link` (host-staged = sum of legs) |
| Cost model judged on prediction error, never on utilization | `core::cost::PredictionErrorReport`, CLI report |
| Unmeasured claims are hypotheses | `docs/runtime/STATUS.md` honesty table |

Related documents: `docs/runtime/STATUS.md` (what is hardware-validated,
how to run every check) and `docs/runtime/GRAPH_FORMAT.md` (graph/inputs
JSON used by the CLI and ComputeMesh tasks).

## 1. Components and language map

| Component | Crate / path | Language |
|---|---|---|
| Runtime core: types, error model, op set, reference oracle, graph IR | `crates/constellation-core` | Rust |
| Device scheduler (HEFT + admission) | `constellation-core::scheduler`, `::admission` | Rust |
| Memory planner | `constellation-core::memory` | Rust |
| Topology graph | `constellation-core::topology` | Rust |
| Cost estimator + calibration | `constellation-core::cost`, `::calibrate` | Rust |
| Executor (queues, transfers, generations, fallback) | `constellation-core::executor`, `::fault` | Rust |
| CPU backend + throttled virtual CPUs | `crates/constellation-cpu` | Rust |
| Apple backend | `crates/constellation-metal` | Rust (objc2-metal) + MSL compiled at runtime |
| NVIDIA backend | `crates/constellation-cuda` | Rust (libloading over libcuda/libnvrtc) + CUDA C++ `kernels/ops.cu` (NVRTC) |
| AMD backend | `crates/constellation-hip` | Rust (libloading over libamdhip64/hiprtc) + HIP C++ `kernels/ops.hip` |
| Intel backend | `crates/constellation-level-zero` | Rust (libloading over ze_loader) + OpenCL-kernel SPIR-V generated with `rspirv` (`kernels/ops.cl` as reference source) |
| Vulkan backend (portable AMD/Intel/NVIDIA path) | `crates/constellation-vulkan` | Rust (ash, loaded entry) + SPIR-V from WGSL (naga) |
| Windows graphics backend | `crates/constellation-d3d12` | Rust (`windows` crate) + HLSL compiled at runtime |
| Foreign-function interface | `crates/constellation-ffi` + `include/constellation.h` | C ABI |
| High-level ML bindings | `crates/constellation-py` (PyO3, module `constellation._native`) + `python/constellation` | Rust/PyO3 + Python |
| Scientific experimentation | `python/experiments/` | Python |
| ComputeMesh integration | `crates/constellation-computemesh` | Rust |
| CLI | `crates/constellation-cli` (bin `constellation`) | Rust |
| Workspace-level hardware integration tests (A3-A6 on Metal + CPU + virtual CPUs) | `crates/constellation-integration` (tests only) | Rust |

Dependency direction: backends depend only on `core`. `ffi` depends on
`core` and every backend, and owns `default_registry()`. `py` and `cli`
take the registry from `ffi`. `computemesh` depends on `core` alone. Core
never depends on a backend.

## 2. Data flow

```
GraphBuilder -> Graph (validated DAG, JSON-serializable)
     |
Runtime::new(registry) -- probe every backend --> DeviceSlots + BackendStatus
     |                                             (Unavailable reported, never panics)
     +-> Topology::seeded (per-device h2d/d2h link priors)
     +-> CalibratedCostModel (priors from DeviceCaps hints)
     |
Runtime::calibrate -> microbenchmarks -> cost fits + measured links
     |
Runtime::run(graph, inputs)
     -> Scheduler::plan: baseline (best single device) vs HEFT plan
            -> AdmissionPolicy::evaluate (net-margin LCB, hysteresis)
            -> Plan {placements, transfers, dispatch_order, makespan, decision}
     -> memory::plan_memory -> MemoryPlan (slots per device, liveness reuse)
     -> Executor::execute
            per-device worker threads, in-order queues,
            explicit read->host->write transfers,
            generation-tagged submissions, timeout -> quarantine -> replan
     -> ExecutionResult {outputs, report: per-node/per-transfer predicted vs actual}
     -> cost.observe_* (prediction error tracked)
```

## 3. Device and backend contract (`core::device`)

```rust
pub trait Backend: Send + Sync {
    fn kind(&self) -> BackendKind;
    fn probe(&self) -> Result<Vec<Arc<dyn Device>>>;   // Err(Unavailable) when absent
    fn describe(&self) -> String;
}
pub trait Device: Send + Sync {
    fn info(&self) -> &DeviceInfo;
    fn supports(&self, op: OpKind) -> bool;
    fn alloc(&self, bytes: u64) -> Result<BufferHandle>;
    fn free(&self, buf: BufferHandle) -> Result<()>;
    fn write(&self, buf: BufferHandle, offset: u64, data: &[u8]) -> Result<()>;   // host-immediate
    fn read(&self, buf: BufferHandle, offset: u64, out: &mut [u8]) -> Result<()>;  // host-immediate
    fn submit(&self, work: Submission) -> Result<Ticket>;                          // returns promptly
    fn wait(&self, ticket: Ticket, timeout: Duration) -> Result<Completion>;       // Err(Timeout) on deadline
    fn synchronize(&self) -> Result<()>;
    fn abandon(&self, _ticket: Ticket) {}                                          // default no-op
}
```

* Buffers are opaque per-device handles. A device owns its buffer table.
* A `Submission { generation, launches: Vec<Launch> }` holds launches that
  run in order on the device's in-order queue. A `Launch { op, dims,
  inputs, output }` is one kernel.
* `Completion` (built ONLY with `Completion::new(ticket, generation,
  status, device_time, host_time)`) echoes the generation. Durations cover
  the whole submission. **Rule:** whenever the executor needs a cost
  observation for a node it submits exactly one launch per submission.
  Per-dispatch GPU timestamps are not assumed (Apple Silicon samples
  counters only at stage boundaries).
* **Ordering contract.** `write`/`read` are host-immediate and not ordered
  against the queue. Caller guarantees: no in-flight reader or writer of
  `buf` during `write`; every submission writing `buf` has completed before
  `read`. `read` must not wait on unrelated queued work.
* **Prompt submit.** `submit` must return without executing long work, so
  `wait(timeout)` is a real deadline. Synchronous backends (CPU, virtual
  CPU) run an internal queue thread fed by a channel and report
  `async_submit = true`.
* **Quarantined devices.** After quarantine the executor never calls
  `synchronize` or `write` on the device in that run. Its buffers go to a
  deferred-free list, and `free` is called only when none of its work is
  outstanding (at the end of that run, in a later one, or on restore).
  `abandon(t)` is called for each ticket given up on; a later `wait(t)`
  may still return the real, stale completion.
* **Construction.** `DeviceInfo`, `DeviceCaps` and `Completion` are
  `#[non_exhaustive]`. Backends use `DeviceInfo::new(backend, kind, name,
  vendor, ordinal)`, `DeviceCaps::default()` and `Completion::new(..)`, then
  assign fields. `DeviceInfo` carries `uuid`, `physical_id`, `driver`,
  `compute_capability` (all `Option<String>`), `memory_bytes`,
  `unified_memory`, `caps`.
* **Physical identity.** `physical_id` is `pci:dddd:bb:dd.f` (lower-case
  hex) when the API exposes the PCI address, else `luid:<hex>` (Windows),
  else `uuid:<lower-case>`; `None` means never merged.
* Every backend crate exports `pub struct <X>Backend` with `new()` and a
  `pub fn backend() -> Box<dyn Backend>`.

**Registry.** `core::registry::BackendRegistry` holds boxed backends.
`constellation_ffi::default_registry()` registers Metal, CUDA, HIP, Level
Zero, Vulkan, D3D12 and CPU, in that order. `probe_all_with(only,
preference)` returns `DeviceSlot`s with dense ids and one `BackendStatus`
per backend. One physical GPU seen through several APIs (equal
`physical_id`) is kept once, through the most preferred backend
(`DEFAULT_PREFERENCE`: CUDA > HIP > Level Zero > Metal > Vulkan > D3D12 >
CPU; configurable through `RuntimeConfig::backend_preference`); dropped
aliases are listed in the losing backend's `detail`.

## 4. Buffer and transfer model

* There is no implicit sharing. A tensor needed on another device moves
  through an explicit transfer: `read` on the source into a host staging
  buffer, then `write` on the destination. On unified-memory Apple Silicon
  this is still a real memcpy, priced on a `LinkKind::Unified` link.
* `Topology` stores per-device `h2d`/`d2h` `LinkEstimate { bandwidth,
  latency, measured }` and optional direct `PeerLink`s. A pair without a
  peer link composes the two legs: `1/bw = 1/bw_d2h + 1/bw_h2d`, and the
  latencies add.
* Graph inputs are uploaded from `Location::Host`, and graph outputs are
  downloaded to it. All of these appear in `Plan::transfers` with predicted
  times. The executor records actual times in `TransferTiming`.
* Every move, host legs included, is priced by `CostModel::predict_move(topo,
  from: Location, to: Location, bytes)` and observed by `observe_move`.
  The scheduler and executor never call `Topology::upload_time` directly,
  so the admission LCB includes the uncertainty of every leg.

## 5. Portable op set (`core::op`, oracle `core::reference`)

Every op is f32, row-major and single-output.

| op | inputs | output | dims |
|---|---|---|---|
| fill(value) | none | given shape | n = numel |
| copy | a | like a | n |
| add, mul | a, b (same shape) | like a | n |
| scale(alpha) | a | like a | n |
| saxpy(alpha) | x, y | alpha*x + y | n |
| relu | a | like a | n |
| matmul | a[m,k], b[k,n] | [m,n] | m, k, n |
| reduce_sum | a (any shape) | [1] | n = numel(a) |
| softmax_rows | a[m,n] | [m,n] | m rows, n cols, max-subtracted |

**Kernel contract (all backends, frozen):**

* The entry point is `cst_<op>`, from `OpKind::kernel_name()`. CUDA and
  HIP kernels are `extern "C" __global__` (unmangled for
  `cuModuleGetFunction` / `hipModuleGetFunction`).
* One uniform binding layout for every op: binding/arg **0 = in0, 1 = in1,
  2 = out, 3 = params** (`core::op::BINDING_*`). Unused input slots get a
  dummy buffer (e.g. the output), so a single descriptor-set layout, root
  signature or argument list serves all ops.
* `KernelParams { m, n, k, _pad0, alpha, value, _pad1[2] }`: 32 bytes,
  16-byte aligned, std140-compatible.
* Backends own dispatch geometry and may allocate private scratch.
  `reduce_sum` is specified as one launch: one workgroup, strided loop over
  n, tree reduction in shared memory (WGSL has no f32 atomics).
* FMA contraction is allowed. Fast-math that changes `exp` or NaN semantics
  is not: Metal compiles with `MTLCompileOptions.mathMode = Safe`.
* Tolerance: every backend test compares with `reference::allclose` at
  `reference::tolerance_for(op, dims, inputs, acc)` where `acc` is the
  kernel's accumulation class (`reference::tolerance` = `Compensated`):
  fixed `rtol=1e-4, atol=1e-5` for elementwise ops; matmul
  `atol = 2 k eps max|a| max|b|`; reduce_sum `atol = 2 sqrt(n) eps sum|x|`
  for `Compensated` kernels (CPU f64 blocks, MSL/HLSL Kahan, CUDA/HIP f64)
  and `max(2 sqrt(n), ceil(n/256) + 8) eps sum|x|` for `Strided256` kernels
  (plain-f32 WGSL on Metal/Vulkan and Level Zero rspirv: 256 lanes, then an
  8-level tree; used only by those backends' tests); softmax_rows
  `rtol = max(1e-4, (max(2 sqrt(n), ceil(n/256)+8) + 8) eps)` (every
  softmax kernel sums its row per lane in f32) with `atol = 1e-30`, so the
  bound is relative even for wide rows. The reference accumulates
  reduce_sum and the softmax row sum in f64 (`reference::softmax_row`,
  shared with the CPU backend, which stays bit-identical). Tensors are
  limited to `u32::MAX` elements (`GraphBuilder` rejects larger ones);
  launch byte sizes are computed with checked arithmetic
  (`reference::launch_bytes`, plus `launch_bytes_u32` for the u32-indexed
  WGSL/HLSL/OpenCL kernels), so caller-chosen raw-API dims cannot wrap a
  size check.

**Kernel sources:**

| Backend | Source | Compilation |
|---|---|---|
| Metal | MSL string in `constellation-metal` | `MTLDevice newLibraryWithSource` at probe time (no `metal` CLI on the build host) |
| CUDA | `crates/constellation-cuda/kernels/ops.cu` | NVRTC → PTX → `cuModuleLoadData` |
| HIP | `crates/constellation-hip/kernels/ops.hip` | hiprtc → code object → `hipModuleLoadData` |
| Vulkan | `crates/constellation-core/shaders/ops.wgsl` | naga `wgsl-in` → `spv-out` (`core::shaders::wgsl_to_spirv`, feature `spirv`): Vulkan SPIR-V (Capability Shader, GLCompute) |
| Level Zero | `constellation-level-zero::kernels::opencl_spirv(op)` (rspirv); `kernels/ops.cl` reference | OpenCL-kernel SPIR-V (Capability Kernel, Addresses, Physical64, `OpEntryPoint Kernel`) → `zeModuleCreate(ZE_MODULE_FORMAT_IL_SPIRV)`; args set with `zeKernelSetArgumentValue`. The test parses the words: magic `0x07230203`, `OpCapability Kernel` present, `OpCapability Shader` absent |
| D3D12 | HLSL in `constellation-d3d12` | `D3DCompile` (cs_5_0) at device creation |
| CPU | Rust (`core::reference` semantics, multi-threaded) | none |

## 6. Graph IR (`core::graph`)

`Graph { tensors, nodes, inputs, outputs }` is an SSA DAG. Each tensor is
either an `Input` or produced by exactly one node, and node index order is
a topological order. `GraphBuilder` validates shapes on every append.
`Graph::validate`, `fingerprint` (which keys hysteresis) and
`to_json`/`from_json` (used by ComputeMesh payloads and the CLI) are
provided. `reference::run_graph` evaluates a whole graph on the oracle.
`Graph::residual(available) -> (Graph, ResidualMap)` (`core::residual`)
turns available tensors into inputs and keeps only the nodes still needed
for the outputs; fault recovery replans the residual graph.

## 7. Cost estimator (`core::cost`, `core::calibrate`)

* `trait CostModel` covers `predict_compute(device, op, dims)`,
  `predict_transfer(topo, from, to, bytes)`, `predict_sync(device)`, the
  matching `observe_*` methods, and `error_report()`.
* `Prediction { mean, std, samples }`. Sums are conservative:
  `std(a+b) = std a + std b`, which assumes no independence.
* `CalibratedCostModel` keeps one online least-squares fit per
  (device, op): `t = a + b*(flops + bytes)`. Priors come from
  `DeviceCaps::{peak_gflops_hint, mem_bandwidth_gbs_hint}` with 100%
  relative std. Fitted predictions keep a relative std floor of 5%.
* Quality is reported as MAPE, bias and maximum relative error per
  (device, op) and per transfer link. Utilization is never reported as a
  success metric.
* Transfers: `CalibratedCostModel` keeps an online fit per `(from, to)`
  `Location` pair (`t = a + b*bytes`, used once it has 2 samples) and keys
  transfer errors by link, so the report tells links apart.
* Persistence: `CalibratedCostModel::snapshot(&topo) -> CostSnapshot` and
  `from_snapshot(&snap, &topo)` key fits by `DeviceInfo::stable_key()`
  (`backend|physical_id-or-uuid|name`), never by the process-local
  `DeviceId`.
* Uncalibrated priors have std = mean, so `Auto` always declines before
  calibration. This is intended. Tests of admission/HEFT either run
  `Runtime::calibrate(&CalibrationOptions::quick())` or inject
  `core::testing::FixedCostModel` with `Runtime::set_cost_model`.
* `calibrate_device` runs every supported op at the configured sizes,
  measures h2d/d2h links (marking them `measured`), measures sync
  overhead, and reports held-out MAPE.

## 8. Scheduler and admission (`core::scheduler`, `core::admission`)

* **Baseline.** All nodes go on the single device with the lowest
  predicted makespan among the devices that support every op. Uploads and
  downloads are included.
* **HEFT.** Nodes are ranked by upward rank, using the mean compute
  across eligible devices plus mean transfer. Each node goes to the
  device that gives it the earliest finish time. That time counts the
  transfer of every input not yet resident on the device, the device's
  sync cost, and queue availability. Pinned nodes are fixed in advance.
  Every transfer is recorded with its predicted time.
* **Admission.** `Scheduler::offload_candidate` splits HEFT against the
  baseline into `t_saved, t_secondary, t_transfer, t_sync, t_redundant`
  along the critical path. `AdmissionPolicy::evaluate` then:

  * admits iff `LCB = net_mean - z * sum(std) > threshold`;
  * uses `threshold = delta` while the plan is already admitted, and
    `delta + enter_margin` otherwise (hysteresis, keyed by graph
    fingerprint);
  * never admits when `LCB <= delta`;
  * falls back to the baseline plan when declined.

  Defaults are `delta = 50 us`, `z = 1.645` and `enter_margin = 25 us`.
* **Identity (contract-tested).** `offload_candidate` walks the HEFT
  critical path and assigns every interval to exactly one term, so
  `net_mean == baseline.makespan.mean - hetero.makespan.mean` within
  1e-12 s. Queue waits, fence costs and idle slack go into `t_sync`.
  `t_redundant` is re-upload of one graph input to more than one device
  plus recomputed nodes. Without this identity the rule could admit plans
  that are predicted to be slower.
* **Hysteresis key** is `(fingerprint, sorted usable device set)`, so a
  quarantine or a device-set change resets the admission state.
* **Modes.** `Auto` is production. `SingleDevice(d)` is used for reference
  runs. `ForceHeterogeneous` runs HEFT without the gate and records the
  decision as `Forced`; when at least two eligible devices exist it must
  use at least two (if HEFT picks one, the heaviest node of the heaviest
  independent branch is pinned to the best second device and HEFT is
  recomputed). A single-node graph cannot be split (no intra-op split in
  v0.1).
* **A3/A4 test shapes.** A3 and the A4 "admit" case use a graph with at
  least two independent heavy branches under a calibrated or injected
  (`FixedCostModel`) cost model. The A4 "decline" case is a tiny
  two-branch graph where `t_transfer` dominates.

## 9. Memory planner (`core::memory`)

Each device has its own pool. Every tensor copy resident on a device takes
one whole slot (a device buffer) from the step that defines it to its last
use there. Uses include on-device reads, outbound transfers and output
downloads. Steps are positions in `dispatch_order`. Slots are reused
best-fit. `MemoryPlan::verify` checks that no two live intervals share a
slot and that `peak_bytes <= naive_bytes`.

**Executor obligation (release fences).** Liveness steps are a global
order, but devices run concurrently and `write`/`read` are not
queue-ordered. The executor therefore keeps, per slot, the set of tickets
and outbound reads consuming the slot's current tensor, and waits on that
whole set before any `write` into the slot or any launch that rebinds it.
As implemented, a launch that rebinds a slot on the SAME device waits for
nothing extra: every earlier fence member on that device sits earlier on
the same in-order queue, and host reads are synchronous, so queue order
already satisfies the fence. Host writes into a slot always wait on the
full fence. A test with three devices and a slowed reader forces slot reuse
and compares against the reference; disabling the fence wait makes it fail.

## 10. Executor and fault tolerance (`core::executor`, `core::fault`)

* Each used device's work follows `dispatch_order`. Cross-device
  dependencies wait on the completions and transfers they need. Release
  fences (section 9) protect slot reuse.
* `GenerationGuard` holds a current `Generation` and a quarantined flag
  per device. Every submission carries the current generation. A
  completion is accepted only when `guard.check(device, &c)` passes.
* On `Timeout`, a `Failed` completion or an `is_device_fault()` error
  (`Device`, `Timeout`):
  1. `quarantine(device)` bumps the generation. Quarantine is sticky across
     runs until `Runtime::restore(device)` (`cst_device_restore`).
  2. In-flight tickets are abandoned (`Device::abandon`) and recorded. The
     device's buffers go to a deferred-free list. It is never synchronized
     or written again in that run, and its memory is freed only when none
     of its work is outstanding (step 5).
  3. Every surviving tensor still needed is downloaded to the host (priced
     moves). `graph.residual(available)` gives the residual graph, which is
     planned and memory-planned over the run's devices minus the faulted
     one. Ids are mapped back through `ResidualMap`. `NodeTiming.node` and
     `FaultEvent.reexecuted` use original ids. `report.replans` are in
     residual ids, with `report.replan_maps` alongside.
  4. Execution continues, with at most `max_recoveries` recoveries per run.
  5. Before `execute` returns (success or failure), every abandoned ticket
     is drained with `wait(t, drain_timeout)`. Each late completion goes
     through `guard.check`; `StaleGeneration` is counted in
     `stale_rejected`. Late results are never used. Tickets still
     outstanding, and their device's deferred buffers, are kept by the
     `Executor` across runs and retried at the start of every run and on
     `Runtime::restore`, so they are freed once the work comes back.
* A device fault returned by `free` quarantines the device like any other.
  The outputs are complete by then, so the run still succeeds. That buffer
  and the device's remaining ones stay on the deferred list and are tried
  again at the end of the run, at the start of the next one and on restore.
* A device can fail again at one of those later tries, or at a later `wait`
  for its abandoned work. Unless it is in quarantine already, that
  quarantines it, and it is reported:
  - On restore: `restore` returns the error of the device it was asked
    about, which is back in quarantine. Calling it again is safe. Another
    device that fails meanwhile is quarantined too; only `quarantined()`
    shows that.
  - At the start of a run: as a `FaultEvent` with an empty `reexecuted`,
    also for a device outside `RunOptions::devices`. If the plan uses the
    device, the graph is planned again without it, as after a fault in the
    run (pins are dropped). That does not count as a recovery. With no other
    device the run ends with `NoDevices`, which names the error.
  - At the end of a run: as a `FaultEvent`. If the run already has an
    out-of-memory event for the device, that event names the device fault.
  A run that itself fails returns no report, so then only `quarantined()`
  shows it.
* Two things are not a new failure. A `Timeout` of abandoned work only says
  that it is not back yet; otherwise a device with one lost launch could
  never be restored. A late completion belongs to a retired generation and
  is dropped whatever its status.
* `OutOfMemory` from `free` keeps the buffer for a later try. During an
  attempt it is reported like any other out-of-memory; at the later tries
  nobody is told.
* Calibration has no such list: it reports the device as failed and
  quarantines it, and what was not freed is leaked.
* A resident copy is valid only after its producer's completion was
  checked and Ok. A failed completion (sticky or OOM) invalidates the
  producer's output and every still-pending copy on that device (later
  launches may have read garbage); salvage downloads confirmed copies only.
* No buffer is freed while a submission may use it: before freeing, every
  non-faulted device's in-flight queue is drained (also on a fatal stop and
  during salvage); a device whose drain fails has its tickets abandoned and
  its buffers deferred. A fatal error met during salvage is returned to the
  caller after the faults seen so far are recorded.
* `OutOfMemory` is `is_resource_exhaustion()`, not a device fault. The
  device is excluded for the rest of that run only (`FaultEvent.sticky =
  false`), also when several of its launches run out of memory. If a device
  fault follows, the device is quarantined and its `FaultEvent` names that
  fault. The one exception is `OutOfMemory` from `Device::wait` itself: the
  launch is then still queued and its state unknown, so it counts as a
  device fault and its buffers are kept. No backend here returns it.
* `Runtime::check_completion(device, &c)` exposes the runtime's own guard,
  so tests can show that a late completion is rejected end to end.
* `FaultyDevice` (from `FaultSpec { after_submissions, mode: FailSubmission
  | Hang }`) wraps any real device; `wrap_typed` keeps the typed handle. A
  `Hang` forwards the work, so a real late result exists. The first `wait`
  times out; any later `wait` returns the real old-generation completion.
  `release_hung()` collects the remaining late completions.
* The runtime passes the executor only the usable slots (non-quarantined,
  within `RunOptions::devices`), so restrictions such as ComputeMesh GPU
  reservations survive recovery.
* **Lock order** in `Runtime`: executor -> cost -> scheduler -> topology.
  It is never violated. Runs are serialized. A test runs `calibrate` and
  `run` concurrently from two threads under a timeout.

## 11. Error model (`core::error`)

There is one `Error` enum:

`Unavailable{backend, reason}`, `Unsupported`, `InvalidGraph`,
`InvalidArgument`, `OutOfMemory`, `Device`, `KernelCompile`, `Timeout`,
`StaleGeneration`, `Quarantined`, `NoDevices`, `Io`, `Internal`.

* `Error::code()` is the C ABI status (1..13; 99 means a panic was caught
  at the FFI boundary).
* `is_device_fault()` (`Device`, `Timeout`) selects the errors that
  trigger quarantine; `is_resource_exhaustion()` (`OutOfMemory`) triggers a
  per-run exclusion only.
* Backends never panic on a missing driver.

## 12. Topology graph and ComputeMesh adapter

`Topology` is plain, serializable data: devices with `DeviceInfo`, host
links, peer links and a host label. `constellation-computemesh` maps it
onto ComputeMesh's worker model (`docs/integration-spec.md` of computemesh
1.2.1):

* **GPU inventory.** `GpuInfo` mirrors the ComputeMesh field names:
  `index`, `name`, `vram_mb`, `kind`, plus optional `uuid`, `driver` and
  `compute_capability`. `kind` is `cuda` for NVIDIA, `metal` for Apple
  and `generic` otherwise. Apple unified memory is reported as
  `vram_mb = 0`, which matches `computemesh::gpu`.
* **Tags.** The adapter follows ComputeMesh's `auto_tags`: `gpu` and
  `cuda` for NVIDIA, `metal` for Apple (never `gpu`), `gpu` for anything
  else. It adds `constellation`, `cst-<backend>` for each available
  backend, and `cst-hetero` when at least two dissimilar non-virtual
  devices are usable (`DeviceKind::Virtual` never counts).
  `cmesh_worker_args` renders these as `--tags a,b,c`.
* **GPU index space.** `GpuInfo.index` is the CUDA ordinal for CUDA
  devices (nvidia-smi order with `CUDA_DEVICE_ORDER=PCI_BUS_ID`). Other GPUs
  follow densely after them in `DeviceId` order. CPU and virtual devices
  are never listed. `allowed_devices(topo, CMESH_GPUS)` maps reserved
  indices back to `DeviceId`s, matching on physical identity, and keeps
  every CPU device. `run_task` passes them as `RunOptions::devices`, so
  Vulkan, D3D12 and HIP cannot use GPUs that were not reserved.
* **inputs.json** is name-keyed: `{"<input name>": [f32, ...]}`.
* **Job adapter.** A ComputeMesh task runs `sh -c "<command>"` in its
  workspace with `CMESH_JOB`, `CMESH_TASK_INDEX`, `CMESH_ATTEMPT`,
  `CMESH_GPUS` and `CUDA_VISIBLE_DEVICES` set. The task command is:

  ```
  constellation cmesh-task --graph graph.json --inputs inputs.json --out out/
  ```

  It runs the graph, then writes `out/result.json` (outputs plus the run
  report) and `out/report.txt`, which `--collect 'out/**'` picks up. It
  exits 0 only if the run succeeded and every output can be written.
  * JSON has no infinity or NaN. If an output holds one, the task fails:
    `ok` is false, `error` names the output and its first such value,
    `outputs` is empty and the exit status is 1. The run report is kept.
  * `result.json` and `report.txt` of an earlier attempt in the same folder
    are removed before anything that can fail, also before the runtime is
    built; only a wrong command line leaves them. `result.json` is written
    last, so it says `ok` only if the whole attempt succeeded.

  The adapter also generates the
  matching `cmesh submit --require constellation --input graph.json
  --input inputs.json --collect 'out/**' -- …` command line.
* **Integration point.** The device scheduler works inside one machine
  and ComputeMesh schedules across machines. The adapter's advertisement
  is what lets ComputeMesh place jobs that need Constellation's
  heterogeneous capability.

## 13. FFI surface (`include/constellation.h`)

Opaque `cst_context` and `cst_graph` types. The functions are:

* `cst_context_create`, `cst_context_create_ex(const cst_context_options*,
  cst_context**)` (virtual-CPU spec, default timeout, fault injection
  `"<device>:<after>:<fail|hang>"`, backend filter), `cst_context_destroy`
* `cst_device_count`, `cst_device_info_get`, `cst_device_restore`
* `cst_backend_count`, `cst_backend_status_get`
* `cst_calibrate`
* `cst_graph_create/destroy`, `cst_graph_input`, `cst_graph_op`,
  `cst_graph_output`, `cst_graph_tensor_len`
* `cst_run`, which takes caller-owned `cst_tensor_data` buffers, an
  optional `cst_run_options` (mode, device, timeout, device allow-list) and
  an optional `cst_run_report`
* `cst_last_error` (thread-local), `cst_version`, `cst_abi_version`

**Extensibility rule (frozen).** Every boundary struct begins with
`uint32_t struct_size`, set by the caller (`CST_INIT`). The library reads
and writes only that many bytes and rejects sizes smaller than v1. Fields
are only appended. Any other new functionality arrives as new functions.

**Threads.** A context may be shared by threads; runs serialize. A graph
is single-threaded. Destroying an object during a call on it is UB.

Every entry point catches panics. The library builds as cdylib, staticlib
and rlib. The A7 test is a C program compiled with clang against the
header and the built library.

## 14. Python surface

The `constellation._native` module is built with PyO3 (abi3-py310)
through `maturin develop` into `.venv`. The `extension-module` feature is
enabled only by maturin; plain `cargo build`/`cargo test` link libpython
normally. The pure-Python package lives in `python/constellation/`:

* `Runtime`: `devices()`, `backend_status()`, `calibrate()`, `run(graph,
  inputs) -> (outputs, report)`.
* `Graph`: a builder mirroring `GraphBuilder`. Inputs and outputs are
  plain sequences of floats or `array('f')`, with optional NumPy support.
* `constellation.neuralsurgeon`: logs per-run cost-model prediction error
  and device timings as NeuralSurgeon scalars through
  `neuralsurgeon.log(...)` inside an active session. If torch or
  neuralsurgeon cannot be imported, the module reports itself unavailable
  and the tests skip.

Experiments live in `python/experiments/`, for example an admission sweep
that varies op size and records admit/decline decisions against measured
gain.

## 15. Testing and honesty policy

* Backends are tested against `core::reference`, op by op, with the
  stated tolerance.
* A Metal test that executes on the M4 must not skip itself silently. If
  Metal is unavailable on macOS, that is a failure.
* CUDA, HIP, Level Zero, Vulkan and D3D12 cannot run on the development
  Mac. Their tests assert a clean `Unavailable` here. They are documented
  as **implemented, not hardware-validated** until a test executes them on
  real hardware.
* Cross-compiling: `cargo check --workspace --target
  x86_64-pc-windows-msvc` and `--target x86_64-unknown-linux-gnu` must
  pass.
* `docs/runtime/STATUS.md` lists, per backend, what was validated on
  hardware and what is implemented only, plus the command for every check.
* The Phase 0 record (`docs/phase0/**`, `tools/**`, `src/*.py`,
  `results/*`, the frozen tests) stays byte-identical.

## 16. Rules for builders and ownership

1. Only the lead edits the root `Cargo.toml`. Add dependencies to your own
   crate's `Cargo.toml`, using `workspace = true` where possible.
2. The `constellation-core` public API is frozen. Do not change or remove
   existing public items, fields or variants. Adding items is allowed. All
   v0.1 bodies are implemented; no `todo!()` stubs remain.
3. Keep every source file under about 500 lines; split into modules.
4. Never panic on a missing driver. Return `Error::Unavailable`.
5. Never commit, push or switch branches.
6. Never modify the Phase 0 frozen files or the owner's other projects.

| Builder | Owns (exclusive write) |
|---|---|
| B1 scheduler | `core/src/scheduler.rs` (+ new `scheduler_*.rs`), `core/src/memory.rs` (+ `memory_*.rs`), `core/tests/scheduler_*.rs`, `core/tests/memory_*.rs` |
| B2 executor | `core/src/executor.rs` (+ `executor_*.rs`), `core/src/calibrate.rs`, `core/tests/executor_*.rs`, `core/tests/runtime_*.rs`, `core/tests/calibrate_*.rs` |
| B3 cpu | `crates/constellation-cpu/**` |
| B4 metal | `crates/constellation-metal/**` |
| B5 cuda+hip | `crates/constellation-cuda/**`, `crates/constellation-hip/**` |
| B6 vulkan+level-zero | `crates/constellation-vulkan/**`, `crates/constellation-level-zero/**`, `core/src/shaders.rs` (body of `wgsl_to_spirv` only), `core/shaders/ops.wgsl` |
| B7 d3d12 | `crates/constellation-d3d12/**` |
| B8 ffi+cli | `crates/constellation-ffi/**`, `crates/constellation-cli/**`, `include/constellation.h` (implementation-faithful edits only; frozen rules above), `tests/c/**`, `scripts/**` |
| B9 python+computemesh | `crates/constellation-py/**`, `crates/constellation-computemesh/**`, `python/**`, `pyproject.toml` |
| Lead | root `Cargo.toml`, `.gitignore`, every other `core/src/*.rs`, `core/tests/contract.rs`, `docs/runtime/**`, `README.md` |

## 17. Design review decisions

All findings of the v0.1 design review were accepted. Some were accepted
in part, as noted below.

| Finding | Decision |
|---|---|
| Level Zero cannot load naga SPIR-V (blocking) | Accepted. Level Zero gets OpenCL-kernel SPIR-V generated by `rspirv` in its own crate, with `kernels/ops.cl` as a reference source. The test checks the magic number, that `OpCapability Kernel` is present and that `Shader` is absent. |
| Hang makes stale rejection unobservable (blocking) | Accepted. In `Hang` the first wait times out and later waits return the real completion. The executor drains abandoned tickets through its own guard. Added `Runtime::check_completion`, `Runtime::restore`, `FaultyDevice::wrap_typed` and `Device::abandon`. |
| Lock-order deadlock | Accepted. Global order is executor -> cost -> scheduler -> topology. `calibrate`, `plan` and `run_with` were rewritten to follow it. A concurrent test is required of B2. |
| Replanning cannot express resident tensors | Accepted. Added `Graph::residual` and `ResidualMap`, plus `ExecutionReport::replan_maps`. |
| write/read not queue-ordered | Accepted. The contract is documented and the executor must keep per-slot release fences. A slowed-reader test is required. |
| Per-launch timing | Accepted as option (a): one launch per submission whenever a node is observed, and `Completion::new` is mandatory (`#[non_exhaustive]`). |
| Physical GPU aliasing | Accepted. Added `DeviceInfo::physical_id` and de-duplication in `probe_all_with` by preference. ComputeMesh reservations map to `RunOptions::devices`. |
| Host legs unpriced / transfer keys dropped | Accepted. Added `predict_move` and `observe_move` over `Location`, per-link fits, and link-keyed errors. |
| Net-margin identity | Accepted. The identity is specified and contract-tested by B1. |
| Priors never admit / forced not heterogeneous | Accepted. Added `FixedCostModel`. `ForceHeterogeneous` must use at least two devices. Test shapes are specified. The conservative priors are kept on purpose: an uncalibrated runtime should decline. |
| read/sync/free deadline semantics | Accepted, through documentation only plus `abandon`, with no signature change. |
| Fixed tolerance / fast-math / u32 overflow | Accepted. Added `reference::tolerance`. Metal uses `mathMode = Safe`. Length arithmetic is in `usize`, and tensors larger than `u32::MAX` are rejected. |
| Metal Send/Sync and autorelease | Accepted. These are B4 requirements: an unsafe Send/Sync newtype over a Mutex-guarded buffer table, `autoreleasepool` around every call, and a completion handler plus Condvar for the deadline wait. |
| C ABI structs not extensible | Accepted. `struct_size` is the first field everywhere. Added `cst_context_create_ex`, `cst_device_restore` and the thread-safety rules. |
| Uniform kernel binding ABI | Accepted. The layout is 0 = in0, 1 = in1, 2 = out, 3 = params; `extern "C"` is required; reduce_sum is specified as a single launch. |
| DeviceInfo/DeviceCaps extensibility | Accepted. Added `driver`, `physical_id` and `compute_capability`, the `DeviceInfo::new` and `DeviceCaps::default` constructors, and `#[non_exhaustive]`. |
| OOM quarantines | Accepted. OOM is `is_resource_exhaustion` and causes a per-run exclusion only. Quarantine is sticky with `restore`. |
| Synchronous CPU cannot time out | Accepted. The CPU and virtual CPU devices get an internal queue thread (B3). |
| Advertisement ambiguities | Accepted. Virtual devices are excluded from `cst-hetero`, the GPU index space is defined, and `inputs.json` is name-keyed. |
| Runtime-local keys | Accepted. `CostSnapshot` is keyed by `stable_key`, and hysteresis by (fingerprint, device set). |
