//! `constellation` CLI: list devices, calibrate, benchmark the cost model,
//! run demo or user graphs across devices with a per-device timing /
//! cost-model report, and act as a ComputeMesh task entry point.
//!
//! Exit codes: 0 success; 1 error (message on stderr); 2 usage error
//! (clap); 3 result mismatch against the CPU reference; for `mesh-run` /
//! `cmesh-task`, 1 when the run failed (the result files are still written).

mod cmd_bench;
mod cmd_devices;
mod cmd_mesh;
mod cmd_run;
mod ctx;
mod demo;

use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser, Debug)]
#[command(
    name = "constellation",
    version,
    about = "Constellation heterogeneous multi-GPU runtime"
)]
struct Cli {
    #[command(flatten)]
    global: ctx::Global,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// List every compiled backend (availability) and every usable device
    /// with its capabilities.
    Devices {
        #[arg(long)]
        json: bool,
    },
    /// Build the demo graph, schedule it across the available devices, run
    /// it and verify it against the CPU reference.
    Demo(DemoArgs),
    /// Run a graph: `--demo` or `--graph graph.json [--inputs inputs.json]`.
    Run(RunArgs),
    /// Calibrate every device (microbenchmarks -> cost model, links).
    Calibrate {
        /// Use the full (slower) calibration sweep.
        #[arg(long)]
        full: bool,
        #[arg(long)]
        json: bool,
    },
    /// Per-device, per-op timings vs cost-model predictions (with error).
    Bench(cmd_bench::BenchArgs),
    /// ComputeMesh worker tags / GPU inventory for this machine.
    #[command(name = "mesh-tags", alias = "cmesh-advertise")]
    MeshTags {
        #[arg(long)]
        json: bool,
    },
    /// ComputeMesh task entry point: run a graph inside a task workspace,
    /// write out/result.json + out/report.txt (honours CMESH_GPUS).
    #[command(name = "mesh-run", alias = "cmesh-task")]
    MeshRun(cmd_mesh::MeshRunArgs),
    /// Measure this machine (cold and warm calibration) and write the
    /// ComputeMesh capability export (schema
    /// `constellation.capability_export/v1`, docs/vector/COMPUTEMESH_EXPORT.md).
    #[command(name = "mesh-capabilities")]
    MeshCapabilities(cmd_mesh::CapabilityArgs),
    /// Print the `cmesh submit` command line for a graph + inputs.
    #[command(name = "mesh-submit")]
    MeshSubmit {
        #[arg(long)]
        graph: String,
        #[arg(long)]
        inputs: String,
    },
    /// Write the demo graph and matching name-keyed inputs to files.
    #[command(name = "export-demo")]
    ExportDemo {
        #[command(flatten)]
        demo: demo::DemoShape,
        #[arg(long, default_value = "graph.json")]
        graph: PathBuf,
        #[arg(long, default_value = "inputs.json")]
        inputs: PathBuf,
    },
}

#[derive(Args, Debug, Clone)]
pub struct DemoArgs {
    #[command(flatten)]
    pub shape: demo::DemoShape,
    #[command(flatten)]
    pub exec: cmd_run::ExecArgs,
}

#[derive(Args, Debug, Clone)]
pub struct RunArgs {
    /// Run the built-in demo graph.
    #[arg(long, conflicts_with = "graph")]
    pub demo: bool,
    /// Graph JSON (format: docs/runtime/GRAPH_FORMAT.md).
    #[arg(long, required_unless_present = "demo")]
    pub graph: Option<PathBuf>,
    /// Name-keyed inputs JSON; omitted = deterministic test data.
    #[arg(long, requires = "graph")]
    pub inputs: Option<PathBuf>,
    #[command(flatten)]
    pub shape: demo::DemoShape,
    #[command(flatten)]
    pub exec: cmd_run::ExecArgs,
}

fn main() -> ExitCode {
    #[cfg(unix)]
    // SAFETY: called before any other thread exists; restores the default
    // disposition so a closed stdout pipe terminates quietly (as cmesh does).
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    let cli = Cli::parse();
    let r = match cli.cmd {
        Cmd::Devices { json } => cmd_devices::run(&cli.global, json),
        Cmd::Demo(a) => cmd_run::demo(&cli.global, &a.shape, &a.exec),
        Cmd::Run(a) => cmd_run::run(&cli.global, &a),
        Cmd::Calibrate { full, json } => cmd_bench::calibrate(&cli.global, full, json),
        Cmd::Bench(a) => cmd_bench::bench(&cli.global, &a),
        Cmd::MeshTags { json } => cmd_mesh::tags(&cli.global, json),
        Cmd::MeshRun(a) => cmd_mesh::run(&cli.global, &a),
        Cmd::MeshCapabilities(a) => cmd_mesh::capabilities(&cli.global, &a),
        Cmd::MeshSubmit { graph, inputs } => {
            cmd_mesh::submit(&graph, &inputs);
            Ok(ExitCode::SUCCESS)
        }
        Cmd::ExportDemo {
            demo,
            graph,
            inputs,
        } => demo::export(&demo, &graph, &inputs),
    };
    match r {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}
