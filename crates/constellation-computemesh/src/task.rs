//! Task side of the adapter: what `constellation cmesh-task` (alias
//! `mesh-run`) does inside a ComputeMesh workspace (integration-spec 5).

use crate::{TaskEnv, TaskSummary, advertise};
use constellation_core::{Error, Graph, HostTensors, Result, RunOptions, Runtime};
use std::collections::BTreeMap;
use std::path::Path;

const RESULT: &str = "result.json";
const REPORT: &str = "report.txt";

/// Parse a comma list of GPU indices; garbage items are dropped (so a
/// malformed reservation restricts to CPU devices rather than widening).
pub fn parse_gpu_list(s: &str) -> Vec<u32> {
    let mut v: Vec<u32> = s
        .split(',')
        .filter_map(|x| x.trim().parse::<u32>().ok())
        .collect();
    v.sort();
    v.dedup();
    v
}

pub(crate) fn env_from_vars(get: impl Fn(&str) -> Option<String>) -> TaskEnv {
    let num = |k: &str| get(k).and_then(|v| v.trim().parse::<u32>().ok());
    TaskEnv {
        job: get("CMESH_JOB")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
        task_index: num("CMESH_TASK_INDEX"),
        attempt: num("CMESH_ATTEMPT"),
        gpus: get("CMESH_GPUS").map(|s| parse_gpu_list(&s)),
    }
}

/// Name-keyed inputs: `{"<input name>": [f32, ...]}`. Every graph input
/// must be present with exactly `numel` values; unknown names are errors.
pub fn parse_inputs(graph: &Graph, json: &str) -> Result<HostTensors> {
    let named: BTreeMap<String, Vec<f32>> = serde_json::from_str(json)
        .map_err(|e| Error::InvalidArgument(format!("inputs.json: {e}")))?;
    for name in named.keys() {
        if graph.input_by_name(name).is_none() {
            return Err(Error::InvalidArgument(format!(
                "inputs.json: no graph input named {name:?}"
            )));
        }
    }
    let mut out = HostTensors::new();
    for &t in &graph.inputs {
        let desc = graph.tensor(t);
        let v = named.get(&desc.name).ok_or_else(|| {
            Error::InvalidArgument(format!("inputs.json: missing input {:?}", desc.name))
        })?;
        if v.len() as u64 != desc.shape.numel() {
            return Err(Error::InvalidArgument(format!(
                "inputs.json: input {:?} has {} values, shape {} needs {}",
                desc.name,
                v.len(),
                desc.shape,
                desc.shape.numel()
            )));
        }
        out.insert(t, v.clone());
    }
    Ok(out)
}

fn io(what: &str, p: &Path, e: std::io::Error) -> Error {
    Error::Io(format!("{what} {}: {e}", p.display()))
}

/// Outputs are returned keyed by name, so two outputs sharing one would
/// silently lose a result.
pub fn check_output_names(graph: &Graph) -> Result<()> {
    let mut seen = std::collections::BTreeSet::new();
    for &t in &graph.outputs {
        let name = &graph.tensor(t).name;
        if !seen.insert(name) {
            return Err(Error::InvalidGraph(format!("two outputs named {name:?}")));
        }
    }
    Ok(())
}

/// Write via a temp file + rename so a retried attempt never sees a torn
/// file. A write that fails (full disk) leaves no temp file behind.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    let r = std::fs::write(&tmp, bytes)
        .map_err(|e| io("write", &tmp, e))
        .and_then(|()| std::fs::rename(&tmp, path).map_err(|e| io("rename", path, e)));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

pub(crate) fn clear_results(out_dir: &Path) -> Result<()> {
    for name in [RESULT, REPORT] {
        let p = out_dir.join(name);
        match std::fs::remove_file(&p) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(io("remove", &p, e));
            }
            _ => {}
        }
    }
    Ok(())
}

/// JSON has no infinity or NaN (serde_json writes `null`, which does not
/// read back as a number), so an output holding one cannot be delivered.
/// Names every such output and its first bad value.
fn not_finite(outputs: &BTreeMap<String, Vec<f32>>) -> Option<String> {
    let bad: Vec<String> = outputs
        .iter()
        .filter_map(|(name, v)| {
            let i = v.iter().position(|x| !x.is_finite())?;
            let n = v.iter().filter(|x| !x.is_finite()).count();
            Some(format!(
                "output {name:?} has {n} of {} values that are not finite (first: {} at index {i})",
                v.len(),
                v[i]
            ))
        })
        .collect();
    (!bad.is_empty()).then(|| format!("{}; result.json cannot hold them", bad.join(", ")))
}

pub(crate) fn run(
    runtime: &Runtime,
    graph_path: &Path,
    inputs_path: &Path,
    out_dir: &Path,
    env: &TaskEnv,
) -> Result<TaskSummary> {
    // First, so that no way of failing leaves the files of an older attempt.
    clear_results(out_dir)?;
    let gtext = std::fs::read_to_string(graph_path).map_err(|e| io("read", graph_path, e))?;
    let graph = Graph::from_json(&gtext)?;
    let itext = std::fs::read_to_string(inputs_path).map_err(|e| io("read", inputs_path, e))?;
    let inputs = parse_inputs(&graph, &itext)?;
    check_output_names(&graph)?;
    std::fs::create_dir_all(out_dir).map_err(|e| io("create", out_dir, e))?;

    let topo = runtime.topology();
    let opts = RunOptions {
        devices: env
            .gpus
            .as_ref()
            .map(|r| advertise::allowed_in_task(&topo, r)),
        ..RunOptions::default()
    };
    let mut summary = TaskSummary {
        env: env.clone(),
        ok: false,
        outputs: BTreeMap::new(),
        report: None,
        error: None,
    };
    let mut text = String::new();
    text.push_str(&format!(
        "constellation {} on {} job={} task={} attempt={} gpus={:?}\n",
        constellation_core::VERSION,
        topo.host,
        env.job.as_deref().unwrap_or("-"),
        env.task_index.map_or("-".into(), |i| i.to_string()),
        env.attempt.map_or("-".into(), |i| i.to_string()),
        env.gpus
    ));
    if let Some(d) = &opts.devices {
        text.push_str(&format!(
            "allowed devices: {}\n",
            d.iter()
                .map(|x| format!("dev{}", x.0))
                .collect::<Vec<_>>()
                .join(",")
        ));
    }
    match runtime.run_with(&graph, &inputs, &opts) {
        Ok(res) => {
            summary.ok = true;
            for (t, v) in res.outputs {
                summary.outputs.insert(graph.tensor(t).name.clone(), v);
            }
            text.push_str(&crate::report::render(&res.report));
            summary.report = Some(
                serde_json::to_value(&res.report)
                    .map_err(|e| Error::Internal(format!("report json: {e}")))?,
            );
            if let Some(e) = not_finite(&summary.outputs) {
                text.push_str(&format!("task failed: {e}\n"));
                summary.ok = false;
                summary.outputs.clear();
                summary.error = Some(e);
            }
        }
        Err(e) => {
            text.push_str(&format!("run failed: {e}\n"));
            summary.error = Some(e.to_string());
        }
    }
    let json = serde_json::to_vec_pretty(&summary)
        .map_err(|e| Error::Internal(format!("result json: {e}")))?;
    // result.json last: once it says ok, nothing after it can still fail.
    write_atomic(&out_dir.join(REPORT), text.as_bytes())?;
    write_atomic(&out_dir.join(RESULT), &json)?;
    Ok(summary)
}

/// Quote for `sh -c` when needed (ComputeMesh joins words with spaces and
/// runs them through the worker's shell).
pub fn sh_quote(s: &str) -> String {
    let safe = !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || "._-/+=,@%:".contains(c));
    if safe {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

pub(crate) fn submit_argv(graph_file: &str, inputs_file: &str) -> Vec<String> {
    let base = |p: &str| {
        Path::new(p)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| p.to_string())
    };
    let (g, i) = (base(graph_file), base(inputs_file));
    let task = format!(
        "constellation cmesh-task --graph {} --inputs {} --out out",
        sh_quote(&g),
        sh_quote(&i)
    );
    // Explicit `:DEST` so the split at the last ':' is always ours.
    vec![
        "cmesh".into(),
        "submit".into(),
        "--require".into(),
        "constellation".into(),
        "--input".into(),
        format!("{graph_file}:{g}"),
        "--input".into(),
        format!("{inputs_file}:{i}"),
        "--collect".into(),
        "out/**".into(),
        "--".into(),
        task,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_write_removes_its_temp_file() {
        let d = std::env::temp_dir().join(format!("cst-write-{}", std::process::id()));
        // A folder in the way: the temp file is written, the rename fails.
        std::fs::create_dir_all(d.join("r.json/x")).unwrap();
        write_atomic(&d.join("r.json"), b"{}").unwrap_err();
        assert!(!d.join("r.tmp").exists());
        let _ = std::fs::remove_dir_all(&d);
    }
}
