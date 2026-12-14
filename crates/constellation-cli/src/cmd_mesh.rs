//! ComputeMesh commands: `mesh-tags` (alias `cmesh-advertise`), `mesh-run`
//! (alias `cmesh-task`, the task-side entry point) and `mesh-submit`.

use crate::ctx::Global;
use clap::Args;
use constellation_computemesh::{TaskEnv, advertise, run_task, submit_command, task::sh_quote};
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
