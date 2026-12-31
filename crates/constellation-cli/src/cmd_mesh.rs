//! ComputeMesh commands: `mesh-tags` (alias `cmesh-advertise`), `mesh-run`
//! (alias `cmesh-task`, the task-side entry point) and `mesh-submit`.

use crate::ctx::Global;
use clap::Args;
use constellation_computemesh::{
    TaskEnv, advertise, clear_results, run_task, submit_command, task::sh_quote,
};
use constellation_core::{Error, Result};
use std::path::PathBuf;
use std::process::ExitCode;

pub fn tags(g: &Global, json: bool) -> Result<ExitCode> {
    let rt = g.runtime()?;
    let topo = rt.topology();
    let a = advertise(&topo);
    if json {
        println!("{}", serde_json::to_string_pretty(&a).unwrap_or_default());
        return Ok(ExitCode::SUCCESS);
    }
    println!("tags: {}", a.tags.join(","));
    for gpu in &a.gpus {
        println!(
            "gpu {}: {} kind={} vram_mb={}{}",
            gpu.index,
            gpu.name,
            gpu.kind,
            gpu.vram_mb,
            gpu.uuid
                .as_deref()
                .map(|u| format!(" uuid={u}"))
                .unwrap_or_default()
        );
    }
    let args: Vec<String> = a.cmesh_worker_args.iter().map(|s| sh_quote(s)).collect();
    println!("cmesh worker {}", args.join(" "));
    Ok(ExitCode::SUCCESS)
}

#[derive(Args, Debug, Clone)]
pub struct MeshRunArgs {
    /// Graph JSON (positional form: `mesh-run graph.json`).
    #[arg(value_name = "GRAPH", conflicts_with = "graph")]
    pub graph_pos: Option<PathBuf>,
    /// Graph JSON (`cmesh-task --graph graph.json`).
    #[arg(long)]
    pub graph: Option<PathBuf>,
    /// Name-keyed inputs JSON.
    #[arg(long, default_value = "inputs.json")]
    pub inputs: PathBuf,
    /// Output directory (collected with `--collect 'out/**'`).
    #[arg(long, default_value = "out")]
    pub out: PathBuf,
}

pub fn run(g: &Global, a: &MeshRunArgs) -> Result<ExitCode> {
    let graph = a
        .graph
        .as_ref()
        .or(a.graph_pos.as_ref())
        .ok_or_else(|| Error::InvalidArgument("a graph file is required".into()))?;
    let env = TaskEnv::from_env();
    // Before the runtime: without a usable backend `run_task` is not reached.
    clear_results(&a.out)?;
    let rt = g.runtime()?;
    let s = run_task(&rt, graph, &a.inputs, &a.out, &env)?;
    // stdout tail is kept by ComputeMesh (last 8 KiB): one summary line.
    if s.ok {
        println!(
            "constellation task ok: {} output(s) -> {}",
            s.outputs.len(),
            a.out.join("result.json").display()
        );
        Ok(ExitCode::SUCCESS)
    } else {
        eprintln!(
            "constellation task failed: {}",
            s.error.as_deref().unwrap_or("unknown error")
        );
        Ok(ExitCode::from(1))
    }
}

pub fn submit(graph: &str, inputs: &str) {
    let argv = submit_command(graph, inputs);
    let quoted: Vec<String> = argv.iter().map(|s| sh_quote(s)).collect();
    println!("{}", quoted.join(" "));
}

#[derive(Args, Debug, Clone)]
pub struct CapabilityArgs {
    /// Output file (`-` = stdout).
    #[arg(long, default_value = "-")]
    pub out: String,
    /// Timed samples per (op, size) in the cold pass.
    #[arg(long, default_value_t = 9)]
    pub cold_repeats: u32,
    /// Timed samples per (op, size) in the warm pass.
    #[arg(long, default_value_t = 5)]
    pub warm_repeats: u32,
    /// Idle before each cold sample, ms.
    #[arg(long, default_value_t = 300)]
    pub cold_gap_ms: u32,
    /// Sustained load before each warm batch, ms.
    #[arg(long, default_value_t = 500)]
    pub heat_ms: u32,
    /// Small sizes and 2 repeats (tests and smoke checks only).
    #[arg(long)]
    pub quick: bool,
    /// Source revision to record in the export (e.g. `git rev-parse HEAD`).
    #[arg(long)]
    pub source_commit: Option<String>,
    /// Also write every timed sample, in order, as JSON lines (the raw
    /// observations the measurement protocol asks for). Not part of the
    /// export schema.
    #[arg(long, value_name = "FILE")]
    pub raw_out: Option<PathBuf>,
}

/// One JSON line per sample: the pass it belongs to, the label the runtime
/// gave it, and when it was taken.
fn write_raw(
    path: &std::path::Path,
    rt: &constellation_core::Runtime,
    obs: &[constellation_computemesh::capability::Observation],
    cold_len: usize,
) -> Result<()> {
    let topo = rt.topology();
    let mut text = String::new();
    for (i, o) in obs.iter().enumerate() {
        let key = topo.devices.iter().find(|d| d.id == o.device);
        let line = serde_json::json!({
            "pass": if i < cold_len { "cold" } else { "warm" },
            "device": key.map(|d| d.info.stable_key()),
            "op": o.op, "m": o.dims.m, "n": o.dims.n, "k": o.dims.k,
            "state": o.state.map_or("unlabelled", |s| s.name()),
            "seconds": o.seconds, "at_unix_s": o.at_unix_s,
        });
        text.push_str(&line.to_string());
        text.push('\n');
    }
    std::fs::write(path, text)
        .map_err(|e| Error::InvalidArgument(format!("write {}: {e}", path.display())))
}

/// `mesh-capabilities`: calibrate cold, then warm, recording every labelled
/// sample, and write the capability export.
pub fn capabilities(g: &Global, a: &CapabilityArgs) -> Result<ExitCode> {
    use constellation_computemesh::capability::{RecordingCostModel, build};
    use constellation_core::{CalibratedCostModel, CalibrationOptions};
    let rt = g.runtime()?;
    let mut inner = CalibratedCostModel::new();
    for s in rt.devices() {
        inner.seed_device(s.id, s.device.info());
    }
    let rec = RecordingCostModel::new(Box::new(inner));
    let (log, sync) = (rec.log(), rec.sync_log());
    rt.set_cost_model(Box::new(rec));
    let base = if a.quick {
        CalibrationOptions::quick()
    } else {
        CalibrationOptions {
            sizes: vec![1 << 16, 1 << 18, 1 << 20, 1 << 22],
            matrix_sizes: vec![64, 128, 256, 512],
            ..CalibrationOptions::default()
        }
    };
    let (cold_n, warm_n) = if a.quick {
        (2, 2)
    } else {
        (a.cold_repeats, a.warm_repeats)
    };
    let cold = CalibrationOptions {
        cold_gap_ms: a.cold_gap_ms,
        repeats: cold_n,
        ..base.clone()
    };
    let warm = CalibrationOptions {
        heat_ms: a.heat_ms,
        repeats: warm_n,
        ..base.clone()
    };
    eprintln!("calibrating (cold pass, then warm pass)...");
    let r1 = rt.calibrate(&cold)?;
    let cold_len = log.lock().unwrap_or_else(|e| e.into_inner()).len();
    let r2 = rt.calibrate(&warm)?;
    let protocol = vec![
        format!(
            "pass 1 (cold): {} timed samples per (op, size), {} ms idle before each sample",
            cold_n, a.cold_gap_ms
        ),
        format!(
            "pass 2 (warm): {} timed samples per (op, size), {} ms sustained load before each batch",
            warm_n, a.heat_ms
        ),
        format!(
            "sizes: elements {:?}, square matrix edges {:?}; transfer bytes {:?}",
            base.sizes, base.matrix_sizes, base.transfer_sizes
        ),
        "each sample is labelled with the runtime heat tracker's clock state at launch; statistics are grouped by that label".into(),
    ];
    let obs = log.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(path) = &a.raw_out {
        write_raw(path, &rt, &obs, cold_len)?;
    }
    let sy = sync.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let export = build(&rt, &[r1, r2], &obs, &sy, protocol, a.source_commit.clone());
    let json = serde_json::to_string_pretty(&export)
        .map_err(|e| Error::Internal(format!("serialize export: {e}")))?;
    if a.out == "-" {
        println!("{json}");
    } else {
        std::fs::write(&a.out, json + "\n")
            .map_err(|e| Error::InvalidArgument(format!("write {}: {e}", a.out)))?;
        eprintln!(
            "wrote {} ({} compute groups, {} links)",
            a.out,
            export.calibration.compute.len(),
            export.calibration.links.len()
        );
    }
    Ok(ExitCode::SUCCESS)
}
