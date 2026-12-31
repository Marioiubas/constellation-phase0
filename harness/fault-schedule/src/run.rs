//! One run of a scenario: starts the processes, places what happens to a task's files and to the task itself, and looks
//! at what is left.

use crate::device::{Engine, MOST_LINES};
use crate::log::{self, Line, Values};
use crate::scenario::{Command, Result, Scenario, Step, What};
use crate::trace::{self, End, Watched};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command as Program, Stdio};
use std::time::{Duration, Instant};

/// Nothing here takes a second. A process that needs so long hangs.
const LIMIT: Duration = Duration::from_secs(60);

/// What a run needs beside its folder.
pub struct Setup<'a> {
    pub scenario: &'a Scenario,
    /// The scenario's file for the processes. It can name other faults than the witness is given: the self-check does so.
    pub file: &'a Path,
    pub engine: Engine,
    /// The program `constellation`, for `Engine::Program`.
    pub program: Option<&'a Path>,
}

fn told<T>(what: &str, r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| format!("{what}: {e}"))
}

/// Runs it in `folder`, which is new, and gives the log.
pub fn run(setup: &Setup, folder: &Path) -> Result<Vec<Line>> {
    told("create a folder", std::fs::create_dir_all(folder))?;
    let folder = told("find a folder", folder.canonicalize())?;
    let path = folder.join("calls.log");
    told("create the log", std::fs::write(&path, ""))?;
    match setup.scenario.has_tasks() {
        true => tasks(setup, &folder, &path)?,
        false => session(setup, &folder, &path)?,
    }
    let text = told("read the log", std::fs::read_to_string(&path))?;
    log::parse(&text)
}

fn append(path: &Path, line: &Line) -> Result<()> {
    let mut file = told("open the log", OpenOptions::new().append(true).open(path))?;
    told(
        "write the log",
        file.write_all(format!("{line}\n").as_bytes()),
    )
}

fn this_program(command: &str, setup: &Setup) -> Result<Program> {
    let mut p = Program::new(told("find this program", std::env::current_exe())?);
    p.args(["child", command])
        .arg(setup.file)
        .arg(setup.engine.word());
    Ok(p)
}

/// What a process says goes to a file.
fn said_to(p: &mut Program, folder: &Path) -> Result<PathBuf> {
    let path = folder.join("said.txt");
    let file = told("create said.txt", std::fs::File::create(&path))?;
    p.stdin(Stdio::null()).stdout(Stdio::null()).stderr(file);
    Ok(path)
}

fn last_said(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    text.lines()
        .rfind(|l| !l.trim().is_empty())
        .map(str::to_string)
}

fn session(setup: &Setup, folder: &Path, log: &Path) -> Result<()> {
    if setup.engine == Engine::Program {
        return Err("the program does tasks only".into());
    }
    let mut p = this_program("session", setup)?;
    p.arg(log);
    let said = said_to(&mut p, folder)?;
    let mut child = told("start", p.spawn())?;
    let begin = Instant::now();
    let why = loop {
        match told("wait", child.try_wait())? {
            Some(status) if status.success() => return Ok(()),
            Some(status) => break format!("{status}"),
            None if begin.elapsed() > LIMIT => {
                told("kill", child.kill())?;
                told("wait", child.wait())?;
                break format!("no end within {LIMIT:?}");
            }
            None => std::thread::sleep(Duration::from_millis(2)),
        }
    };
    let said = last_said(&said).unwrap_or_default();
    append(log, &Line::Broken(format!("{why}: {said}")))
}

/// Places what the devices do not see: a full disk, and the end of a task.
struct Around<'a> {
    scenario: &'a Scenario,
    seen: Vec<i64>,
    now: i64,
    out: PathBuf,
    linked: Vec<PathBuf>,
    problem: Option<String>,
}

impl Around<'_> {
    fn strikes(&mut self, what: impl Fn(&What) -> bool) -> bool {
        let mut hit = false;
        for (seen, fault) in self.seen.iter_mut().zip(&self.scenario.faults) {
            if fault.at <= self.now && what(&fault.what) {
                hit |= fault.strikes(*seen);
                *seen += 1;
            }
        }
        hit
    }

    /// A step begins, and the task is stopped. Says whether it is killed.
    fn step(&mut self, step: Step) -> bool {
        if self.strikes(|w| matches!(w, What::Kill { before } if *before == step)) {
            return true;
        }
        let result = match step {
            Step::WriteResult => true,
            Step::WriteReport => false,
            _ => return false,
        };
        if self.strikes(|w| matches!(w, What::Full { result: r } if *r == result)) {
            // The kernel's own full disk: whatever is written there finds no room.
            let name = if result { "result.tmp" } else { "report.tmp" };
            let path = self.out.join(name);
            let _ = std::fs::remove_file(&path);
            if let Err(e) = std::os::unix::fs::symlink("/dev/full", &path) {
                self.problem = Some(format!("place a full disk: {e}"));
            }
            self.linked.push(path);
        }
        false
    }
}

fn tasks(setup: &Setup, folder: &Path, log: &Path) -> Result<()> {
    let [graph, inputs, out, counts] =
        ["graph.json", "inputs.json", "out", "counts"].map(|n| folder.join(n));
    crate::child::write_inputs(setup.scenario, &graph, &inputs)?;
    let watched = Watched {
        graph: graph.clone(),
        out: out.clone(),
    };
    let mut around = Around {
        scenario: setup.scenario,
        seen: vec![0; setup.scenario.faults.len()],
        now: 0,
        out: out.clone(),
        linked: Vec::new(),
        problem: None,
    };
    for (i, work) in setup.scenario.workload.iter().enumerate() {
        let Command::Task { devices, ready } = &work.command else {
            return Err("a scenario with tasks has nothing else".into());
        };
        append(log, &Line::Command(i + 1, work.command.clone()))?;
        around.now = work.at;
        // Without its inputs a task fails before it runs anything.
        let inputs = match ready {
            true => inputs.clone(),
            false => folder.join("not-there.json"),
        };
        let mut p = match (setup.engine, setup.program) {
            (Engine::Program, Some(program)) => {
                let mut p = Program::new(program);
                let virtual_cpus = vec!["1"; devices.len()].join(",");
                p.args([
                    "--backends",
                    "cpu",
                    "--virtual-cpus",
                    &virtual_cpus,
                    "cmesh-task",
                ]);
                p.arg("--graph").arg(&graph).arg("--inputs").arg(&inputs);
                p.arg("--out").arg(&out);
                p
            }
            (Engine::Program, None) => return Err("the program constellation is needed".into()),
            _ => {
                let mut p = this_program("task", setup)?;
                p.arg(log).arg((i + 1).to_string());
                p.args([&graph, &inputs, &out, &counts]);
                p
            }
        };
        p.current_dir(folder)
            .env_remove("CMESH_GPUS")
            .env("CMESH_JOB", "fault-schedule")
            .env("CMESH_TASK_INDEX", "0")
            .env("CMESH_ATTEMPT", (i + 1).to_string());
        let said = said_to(&mut p, folder)?;
        let mut problem = None;
        let mut lines = 0;
        let end = trace::run(p, &watched, LIMIT, |s| around.step(s), &mut |line| {
            lines += 1;
            if lines > MOST_LINES {
                problem = Some(format!(
                    "a task used its files more than {MOST_LINES} times"
                ));
            } else if let Err(e) = append(log, &line) {
                problem = Some(e);
            }
        })?;
        if let Some(e) = problem.or(around.problem.take()) {
            return Err(e);
        }
        if let Some(text) = last_said(&said) {
            append(log, &Line::Said(text))?;
        }
        append(
            log,
            &match end {
                End::Exit(code) => Line::Exit(code),
                End::Killed(step) => Line::Killed(step),
                End::Broken(why) => Line::Broken(why),
            },
        )?;
        for path in around.linked.drain(..) {
            // What a full disk leaves behind is a file without its text.
            if path.symlink_metadata().is_ok_and(|m| m.is_symlink()) {
                told("remove a link", std::fs::remove_file(&path))?;
                told("leave a file", std::fs::write(&path, ""))?;
            }
        }
        let left = found(&out).unwrap_or_else(|e| vec![Line::Broken(e)]);
        for line in left {
            append(log, &line)?;
        }
    }
    Ok(())
}

/// The files that a task left, or an earlier one.
fn found(out: &Path) -> Result<Vec<Line>> {
    let mut lines = Vec::new();
    for name in ["result.json", "report.txt", "result.tmp", "report.tmp"] {
        // A name can lead to a full disk, which has no end when it is read.
        if let Ok(m) = out.join(name).symlink_metadata()
            && !(m.is_file() && m.len() < 1 << 20)
        {
            return Err(format!("{name} is no small file"));
        }
    }
    let read = |name: &str| std::fs::read_to_string(out.join(name)).ok();
    if let Some(text) = read("result.json") {
        let json: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("result.json: {e}"))?;
        let attempt = json["env"]["attempt"]
            .as_u64()
            .ok_or("result.json has no attempt")?;
        let outputs = json["outputs"]
            .as_object()
            .ok_or("result.json has no outputs")?;
        let one = |(name, v): (&String, &serde_json::Value)| -> Result<(String, Values)> {
            let v = v.as_array().ok_or("an output is no list")?;
            let bits = v.iter().map(|x| x.as_f64().map(|x| (x as f32).to_bits()));
            Ok((name.clone(), bits.collect()))
        };
        let ok = json["ok"]
            .as_bool()
            .ok_or("result.json does not say if it is ok")?;
        let outputs = match ok {
            true => Some(outputs.iter().map(one).collect::<Result<_>>()?),
            false => None,
        };
        lines.push(Line::FoundResult(attempt as usize, outputs));
    }
    if let Some(text) = read("report.txt") {
        let mut words = text.split_whitespace();
        let attempt = words.find_map(|w| w.strip_prefix("attempt="));
        let attempt = attempt
            .and_then(|w| w.parse().ok())
            .ok_or("report.txt has no attempt")?;
        let failed = text.lines().any(|l| l.starts_with("run failed: "));
        lines.push(Line::FoundReport(attempt, failed));
    }
    for name in ["result.tmp", "report.tmp"] {
        if read(name).is_some() {
            lines.push(Line::FoundTemporary(name.into()));
        }
    }
    Ok(lines)
}
