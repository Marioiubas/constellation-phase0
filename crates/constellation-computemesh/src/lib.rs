//! ComputeMesh adapter (per computemesh docs/integration-spec.md):
//!
//! * **Advertisement**: map the runtime topology to worker tags and a GPU
//!   inventory compatible with ComputeMesh `NodeInfo.tags` / `GpuInfo`
//!   (`kind` = `cuda` | `metal` | `generic`; Apple GPUs get tag `metal`
//!   but NOT `gpu`, matching `computemesh::gpu::auto_tags`), plus
//!   `constellation`-specific tags (`constellation`, `cst-<backend>`,
//!   `cst-hetero` when >= 2 dissimilar NON-virtual devices are usable:
//!   `DeviceKind::Virtual` never counts toward heterogeneity).
//!   `cmesh worker` takes one repeatable `--tag T` flag per tag (there is no
//!   `--tags a,b` form in computemesh 1.2.1), so `cmesh_worker_args` renders
//!   `--tag constellation --tag cst-metal ...`.
//! * **GPU index space**: `GpuInfo.index` = CUDA backend ordinal for CUDA
//!   devices (ComputeMesh/nvidia-smi order, `CUDA_DEVICE_ORDER=PCI_BUS_ID`);
//!   other GPUs follow densely after the CUDA ones in DeviceId order. CPU and
//!   virtual devices are never listed. `CMESH_GPUS` indices are mapped back
//!   through this space (and physical_id) to `RunOptions::devices`, so
//!   non-CUDA backends cannot use GPUs that were not reserved; CPU devices
//!   stay allowed.
//! * **inputs.json** is name-keyed: `{"x": [f32, ...], ...}` (graph input
//!   names, via `runtime::inputs_by_name`).
//! * **Job adapter**: a task-side entry point that a `cmesh submit` task
//!   invokes (`constellation cmesh-task --graph graph.json --inputs
//!   inputs.json --out out/`), reading `CMESH_JOB`, `CMESH_TASK_INDEX`,
//!   `CMESH_ATTEMPT`, `CMESH_GPUS` and writing results under the workspace
//!   for `--collect`.
//!
//! No dependency on the computemesh crate: the wire types are mirrored with
//! serde-compatible field names.
//!
//! Modules: [`advertise`] (tags, inventory, index space), [`task`] (task
//! entry point), [`report`] (text report shared with the CLI).

pub mod advertise;
pub mod capability;
pub mod report;
pub mod task;

use constellation_core::{DeviceId, Graph, HostTensors, Result, Runtime, Topology};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Mirror of `computemesh::protocol::GpuInfo` (same JSON field names).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuInfo {
    pub index: u32,
    pub name: String,
    #[serde(default)]
    pub vram_mb: u64,
    #[serde(default)]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uuid: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driver: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_capability: Option<String>,
}

/// What a worker running Constellation should advertise.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerAdvertisement {
    pub tags: Vec<String>,
    pub gpus: Vec<GpuInfo>,
    /// Ready-made `cmesh worker` flags, e.g. `--tag constellation --tag metal`.
    pub cmesh_worker_args: Vec<String>,
}

/// Map a topology to a ComputeMesh advertisement.
pub fn advertise(topology: &Topology) -> WorkerAdvertisement {
    let gpus = advertise::gpu_inventory(topology);
    let tags = advertise::tags(topology, &gpus);
    let cmesh_worker_args = advertise::worker_args(&tags, &gpus);
    WorkerAdvertisement {
        tags,
        gpus,
        cmesh_worker_args,
    }
}

/// ComputeMesh task environment (`CMESH_*` variables).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TaskEnv {
    pub job: Option<String>,
    pub task_index: Option<u32>,
    pub attempt: Option<u32>,
    /// Parsed `CMESH_GPUS` (comma list of GpuInfo indices); `None` = unset.
    pub gpus: Option<Vec<u32>>,
}

impl TaskEnv {
    /// Read from the process environment.
    pub fn from_env() -> TaskEnv {
        TaskEnv::from_vars(|k| std::env::var(k).ok())
    }
    /// Read through a lookup function (tests).
    pub fn from_vars(get: impl Fn(&str) -> Option<String>) -> TaskEnv {
        task::env_from_vars(get)
    }
}

/// Devices a task may use given reserved GPU indices: reserved GPUs (by
/// the `GpuInfo.index` space of [`advertise`]) plus every CPU/virtual
/// device. Unknown indices are ignored.
///
/// This is the worker-side view (every GPU visible). Inside a task,
/// [`run_task`] uses [`advertise::allowed_in_task`], which also accounts for
/// `CUDA_VISIBLE_DEVICES` renumbering of the CUDA backend.
pub fn allowed_devices(topology: &Topology, reserved_gpus: &[u32]) -> Vec<DeviceId> {
    advertise::allowed(topology, reserved_gpus)
}

/// Parse name-keyed inputs.json into host tensors for `graph`.
pub fn parse_inputs(graph: &Graph, json: &str) -> Result<HostTensors> {
    task::parse_inputs(graph, json)
}

/// Outcome of [`run_task`], also written to `out/result.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskSummary {
    pub env: TaskEnv,
    pub ok: bool,
    /// Graph outputs keyed by tensor name.
    pub outputs: std::collections::BTreeMap<String, Vec<f32>>,
    /// `ExecutionReport` serialized (absent when the run itself failed).
    pub report: Option<serde_json::Value>,
    pub error: Option<String>,
}

/// The `constellation cmesh-task` body: load graph + inputs, restrict to
/// `allowed_devices` when `env.gpus` is set, run, write `out_dir/result.json`
/// and `out_dir/report.txt`. Returns the summary (ok=false on run failure,
/// or when an output holds an infinity or NaN, which JSON cannot; then no
/// outputs are returned and `error` names the output). `Err` only for I/O or
/// malformed files. The files of an earlier attempt are removed first, so
/// after an `Err` there is no `result.json`. The CLI exits 0 iff `ok`.
pub fn run_task(
    runtime: &Runtime,
    graph_path: &Path,
    inputs_path: &Path,
    out_dir: &Path,
    env: &TaskEnv,
) -> Result<TaskSummary> {
    task::run(runtime, graph_path, inputs_path, out_dir, env)
}

/// Remove `result.json` and `report.txt` of an earlier attempt from
/// `out_dir` (nothing else; no error if they are absent). [`run_task`] does
/// this itself. Call it earlier when something before `run_task` can fail,
/// such as building the runtime.
pub fn clear_results(out_dir: &Path) -> Result<()> {
    task::clear_results(out_dir)
}

/// The matching `cmesh submit` argv: `cmesh submit --require constellation
/// --input <graph>:<name> --input <inputs>:<name> --collect 'out/**' --
/// 'constellation cmesh-task --graph <graph file name> --inputs <inputs file
/// name> --out out'` (the task command is ONE argv element, shell-quoted).
pub fn submit_command(graph_file: &str, inputs_file: &str) -> Vec<String> {
    task::submit_argv(graph_file, inputs_file)
}
