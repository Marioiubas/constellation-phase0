//! `constellation demo` / `constellation run`: plan, execute, report,
//! verify against the CPU reference.

use crate::RunArgs;
use crate::ctx::{Global, parse_mode};
use crate::demo::{self, DemoShape};
use clap::Args;
use constellation_computemesh::task::check_output_names;
use constellation_core::{
    CalibrationOptions, DeviceId, Error, Graph, HostTensors, Result, RunOptions, Runtime,
    ScheduleMode,
};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Args, Debug, Clone, Default)]
pub struct ExecArgs {
    /// Scheduling mode: auto | hetero | single:<id>. Default: `hetero` for
    /// the demo when >= 2 devices are usable, else `auto`.
    #[arg(long)]
    pub mode: Option<String>,
    /// Restrict to these device ids, e.g. "0,2".
    #[arg(long, value_name = "IDS")]
    pub devices: Option<String>,
    /// Calibrate the cost model before running (quick sweep).
    #[arg(long)]
    pub calibrate: bool,
    /// Skip the comparison with the CPU reference.
    #[arg(long)]
    pub no_verify: bool,
    /// Print the full result (outputs + report) as JSON instead of text.
    #[arg(long)]
    pub json: bool,
    /// Also write {outputs, report, checks} as JSON to this file.
    #[arg(long)]
    pub out: Option<PathBuf>,
}

fn parse_ids(s: &str) -> Result<Vec<DeviceId>> {
    s.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| {
            x.trim()
                .trim_start_matches("dev")
                .parse::<u32>()
                .map(DeviceId)
                .map_err(|_| Error::InvalidArgument(format!("bad device id {x:?}")))
        })
        .collect()
}

pub fn demo(g: &Global, shape: &DemoShape, exec: &ExecArgs) -> Result<ExitCode> {
    let graph = demo::graph(shape.size)?;
    let inputs = demo::inputs(&graph, shape.seed);
    execute(g, &graph, &inputs, exec, true)
}

pub fn run(g: &Global, a: &RunArgs) -> Result<ExitCode> {
    if a.demo {
        return demo(g, &a.shape, &a.exec);
    }
    let path = a
        .graph
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("--graph or --demo required".into()))?;
    let io = |p: &PathBuf, e: std::io::Error| Error::Io(format!("{}: {e}", p.display()));
    let graph = Graph::from_json(&std::fs::read_to_string(path).map_err(|e| io(path, e))?)?;
    let inputs = match &a.inputs {
        Some(p) => constellation_computemesh::parse_inputs(
            &graph,
            &std::fs::read_to_string(p).map_err(|e| io(p, e))?,
        )?,
        None => demo::inputs(&graph, a.shape.seed),
    };
    execute(g, &graph, &inputs, &a.exec, false)
}

fn options(rt: &Runtime, exec: &ExecArgs, is_demo: bool) -> Result<RunOptions> {
    let devices = exec.devices.as_deref().map(parse_ids).transpose()?;
    let usable = devices.as_ref().map_or(rt.devices().len(), |d| d.len());
    let mode = match &exec.mode {
        Some(m) => parse_mode(m)?,
        None if is_demo && usable >= 2 => ScheduleMode::ForceHeterogeneous,
        None => ScheduleMode::Auto,
    };
    Ok(RunOptions {
        mode: Some(mode),
        devices,
        ..RunOptions::default()
    })
}

fn execute(
    g: &Global,
    graph: &Graph,
    inputs: &HostTensors,
    exec: &ExecArgs,
    is_demo: bool,
) -> Result<ExitCode> {
    check_output_names(graph)?;
    let rt = g.runtime()?;
    if exec.calibrate {
        let r = rt.calibrate(&CalibrationOptions::quick())?;
        crate::cmd_bench::warn_failures(&r);
        if !exec.json {
            println!(
                "calibrated {} device(s) in {:.1} ms",
                r.devices.len(),
                r.wall_time * 1e3
            );
        }
    }
    let opts = options(&rt, exec, is_demo)?;
    let res = rt.run_with(graph, inputs, &opts)?;
    let checks = if exec.no_verify {
        Vec::new()
    } else {
        demo::verify(graph, inputs, &res.outputs)?
    };
    let all_ok = checks.iter().all(|c| c.ok);
    let checks_json: Vec<_> = checks
        .iter()
        .map(|c| {
            serde_json::json!({"output": c.name, "max_abs_err": c.max_abs_err,
                "bound": c.bound, "ok": c.ok})
        })
        .collect();
    let full = serde_json::json!({
        "outputs": demo::named(graph, &res.outputs),
        "report": res.report,
        "checks": checks_json,
        "verified": !exec.no_verify && all_ok,
    });
    if let Some(p) = &exec.out {
        std::fs::write(p, serde_json::to_vec_pretty(&full).unwrap_or_default())
            .map_err(|e| Error::Io(format!("{}: {e}", p.display())))?;
    }
    if exec.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&full).unwrap_or_default()
        );
    } else {
        let topo = rt.topology();
        println!(
            "graph: {} node(s), {} input(s), {} output(s); {} device(s) usable",
            graph.nodes.len(),
            graph.inputs.len(),
            graph.outputs.len(),
            opts.devices
                .as_ref()
                .map_or(rt.devices().len(), |d| d.len())
        );
        for (i, p) in res.report.plan.placements.iter().enumerate() {
            let name = topo
                .device(p.device)
                .map_or("?".to_string(), |d| d.info.name.clone());
            println!(
                "  n{i} {:<13} -> dev{} ({name})",
                graph.nodes[i].op.kind().name(),
                p.device.0
            );
        }
        print!("{}", constellation_computemesh::report::render(&res.report));
        for c in &checks {
            println!(
                "verify {:<10} max_abs_err {:.3e} bound {:.3e} {}",
                c.name,
                c.max_abs_err,
                c.bound,
                if c.ok { "OK" } else { "MISMATCH" }
            );
        }
        if !exec.no_verify {
            println!(
                "result {} the CPU reference (within the heuristic graph bound of \
                 demo::verify: a smoke check, not an accuracy check; per-op \
                 accuracy is tested by the backend op suites)",
                if all_ok { "matches" } else { "DOES NOT match" }
            );
        }
    }
    Ok(if all_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(3)
    })
}
