//! Runs fault schedules against the real executor of Constellation and writes down what it does. See README.md.

mod check;
mod child;
mod device;
mod judge;
mod log;
mod run;
mod scenario;
mod trace;
mod witness;

use device::{Engine, Work};
use judge::{CHECKS, Judged, Status, judge};
use log::{Line, Values};
use run::{Setup, run};
use scenario::{Result, Scenario, What};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use witness::{Witness, witness};

const USAGE: &str = "\
fault-schedule run --out DIR [--runs N] [--engine late|cpu|program] [--program FILE] [--known FILE] SCENARIO...
fault-schedule check --out DIR SCENARIO...        whether the harness notices its own mistakes
fault-schedule judge SCENARIO LOG                 reads a log again
";

/// What build.sh wrote: the commits of Constellation and of this harness.
struct Build {
    constellation: String,
    harness: String,
}

impl Build {
    fn read() -> Result<Build> {
        let program = std::env::current_exe().map_err(|e| e.to_string())?;
        let file = program
            .ancestors()
            .map(|p| p.join("build.json"))
            .find(|p| p.is_file())
            .ok_or("there is no build.json above this program; build.sh writes it")?;
        let text = std::fs::read_to_string(&file).map_err(|e| e.to_string())?;
        let json: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let commit = |key: &str| {
            let text = json[key].as_str().map(str::to_string);
            text.ok_or_else(|| format!("build.json has no {key}"))
        };
        Ok(Build {
            constellation: commit("constellation")?,
            harness: commit("harness")?,
        })
    }
}

pub struct Case {
    pub file: PathBuf,
    pub scenario: Scenario,
    /// What an undisturbed run returns.
    pub right: BTreeMap<String, Values>,
}

impl Case {
    fn read(file: &str) -> Result<Case> {
        let told = |e: String| format!("{file}: {e}");
        let path = Path::new(file)
            .canonicalize()
            .map_err(|e| told(e.to_string()))?;
        let text = std::fs::read_to_string(&path).map_err(|e| told(e.to_string()))?;
        let scenario = Scenario::parse(&text).map_err(told)?;
        let right = Work::of(&scenario).and_then(|w| w.right());
        let right = right.map_err(|e| told(e.to_string()))?;
        let some = |v: Vec<u32>| v.into_iter().map(Some).collect();
        Ok(Case {
            file: path,
            scenario,
            right: right.into_iter().map(|(k, v)| (k, some(v))).collect(),
        })
    }

    /// The program can only do tasks, and nobody can place a fault in its devices.
    fn fits(&self, engine: Engine) -> bool {
        let outside = |w: &What| matches!(w, What::Full { .. } | What::Kill { .. });
        engine != Engine::Program
            || self.scenario.has_tasks() && self.scenario.faults.iter().all(|f| outside(&f.what))
    }

    pub fn judged(&self, engine: Engine, log: &[Line]) -> (Witness, Judged) {
        let mut seen = witness(&self.scenario, log);
        let calls = engine != Engine::Program;
        let judged = judge(&self.scenario, &self.right, log, calls, seen.struck.len());
        // Two rules that were written apart have to agree on the devices that a run goes on without.
        for ((line, lost), other) in seen.lost.iter().zip(&judged.troubled) {
            if lost != other {
                let words = |s: &BTreeSet<usize>| log::devices(&Vec::from_iter(s.iter().copied()));
                let (lost, other) = (words(lost), words(other));
                seen.reasons.push(format!(
                    "line {line}: the run goes on without {lost}, and for the checks without {other}"
                ));
                seen.from = seen.from.min(*line);
                break;
            }
        }
        (seen, judged)
    }
}

/// The checks of a run. If it left its schedule at some line, what failed before that line still counts, and nothing else.
fn statuses(seen: &Witness, judged: &Judged) -> [Status; 10] {
    if seen.reasons.is_empty() {
        return judged.checks;
    }
    std::array::from_fn(|k| {
        let mut early = judged.violations.iter().filter(|v| v.line < seen.from);
        match early.any(|v| v.check == k) {
            true => Status::Fail,
            false => Status::NotObservable,
        }
    })
}

/// The short names of the checks with this result.
fn named(checks: &[Status; 10], status: Status) -> Vec<&'static str> {
    let those = CHECKS.iter().zip(checks).filter(|(_, s)| **s == status);
    those
        .map(|(k, _)| k.split('-').next().unwrap_or(k))
        .collect()
}

fn failing(checks: &[Status; 10]) -> Option<String> {
    let names = named(checks, Status::Fail);
    (!names.is_empty()).then(|| format!("fails {}", names.join(" ")))
}

/// The run as `chronos-observation/1` has it.
fn run_json(number: usize, seen: &Witness, judged: &Judged) -> Value {
    let valid = seen.reasons.is_empty();
    let properties: BTreeMap<&str, &str> = CHECKS
        .iter()
        .zip(statuses(seen, judged))
        .map(|(k, s)| (*k, s.word()))
        .collect();
    let counts: BTreeMap<&str, u64> = match valid {
        true => judged.counts.iter().copied().collect(),
        false => BTreeMap::new(),
    };
    json!({
        "run": number,
        "outcome": valid.then_some(&judged.outcome),
        "properties": properties,
        "measurements": counts,
    })
}

/// Where a run differs from what is known, in words.
fn differs(known: &Value, judged: &Judged) -> Vec<String> {
    let mut out = Vec::new();
    if known["outcome"].as_str() != Some(&judged.outcome) {
        out.push(format!(
            "outcome {:?} instead of {}",
            judged.outcome, known["outcome"]
        ));
    }
    for (check, status) in CHECKS.iter().zip(judged.checks) {
        let has = |key: &str| {
            let list = known[key].as_array().map(Vec::as_slice).unwrap_or_default();
            list.iter().any(|c| c.as_str() == Some(check))
        };
        let expected = match (has("pass"), has("fail")) {
            (true, _) => Status::Pass,
            (_, true) => Status::Fail,
            _ => Status::NotExercised,
        };
        if status != Status::NotObservable && status != expected {
            out.push(format!(
                "{check} {} instead of {}",
                status.word(),
                expected.word()
            ));
        }
    }
    for (name, count) in &judged.counts {
        let expected = &known["measurements"][name];
        if expected.as_u64() != Some(*count) {
            out.push(format!("{name} {count} instead of {expected}"));
        }
    }
    out
}

fn sha256(file: &Path) -> Result<String> {
    let out = std::process::Command::new("sha256sum").arg(file).output();
    let out = out.map_err(|e| format!("sha256sum: {e}"))?;
    let text = String::from_utf8_lossy(&out.stdout);
    let word = text.split_whitespace().next().filter(|w| w.len() == 64);
    word.map(str::to_string)
        .ok_or("sha256sum gave no digest".into())
}

struct Options {
    out: PathBuf,
    runs: usize,
    engines: Vec<Engine>,
    program: Option<PathBuf>,
    known: Option<PathBuf>,
    files: Vec<String>,
}

impl Options {
    fn read(args: &[String]) -> Result<Options> {
        let mut o = Options {
            out: PathBuf::new(),
            runs: 1,
            engines: Vec::new(),
            program: None,
            known: None,
            files: Vec::new(),
        };
        let mut args = args.iter();
        while let Some(a) = args.next() {
            let mut value = || args.next().ok_or_else(|| format!("{a} needs a value"));
            match a.as_str() {
                "--out" => o.out = value()?.into(),
                "--runs" => o.runs = value()?.parse().map_err(|_| "--runs needs a number")?,
                "--program" => {
                    let path = Path::new(value()?).canonicalize();
                    o.program = Some(path.map_err(|e| format!("--program: {e}"))?);
                }
                "--known" => o.known = Some(value()?.into()),
                "--engine" => {
                    let name = value()?;
                    let engine = Engine::ALL.into_iter().find(|e| e.word() == name);
                    o.engines
                        .push(engine.ok_or_else(|| format!("no engine {name}"))?);
                }
                a if a.starts_with("--") => return Err(format!("unknown option {a}")),
                a => o.files.push(a.into()),
            }
        }
        if o.engines.is_empty() {
            o.engines = Engine::ALL.to_vec();
        }
        if o.out.as_os_str().is_empty() || o.files.is_empty() || o.runs == 0 {
            return Err(format!("nothing to do\n{USAGE}"));
        }
        if o.out.exists() {
            return Err(format!("{} is there already", o.out.display()));
        }
        Ok(o)
    }
}

/// Runs everything. False: something differs from what is known, or says nothing.
fn run_all(o: &Options) -> Result<bool> {
    let build = Build::read()?;
    let write = |path: &Path, text: &str| {
        std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
    };
    let known: Option<Value> = match &o.known {
        None => None,
        Some(path) => {
            let text = std::fs::read_to_string(path).map_err(|e| format!("--known: {e}"))?;
            let all: Value = serde_json::from_str(&text).map_err(|e| format!("--known: {e}"))?;
            let of_commit = all.get(&build.constellation).cloned();
            Some(of_commit.ok_or("--known does not have this commit of Constellation")?)
        }
    };
    let mut good = true;
    for file in &o.files {
        let case = Case::read(file)?;
        let name = &case.scenario.name;
        for engine in o.engines.iter().copied().filter(|e| case.fits(*e)) {
            let title = format!("{name}-{}", engine.word());
            let mut runs = Vec::new();
            let mut verdicts: Vec<(String, usize)> = Vec::new();
            for number in 1..=o.runs {
                let folder = o.out.join("runs").join(&title).join(number.to_string());
                let setup = Setup {
                    scenario: &case.scenario,
                    file: &case.file,
                    engine,
                    program: o.program.as_deref(),
                };
                let log =
                    run(&setup, &folder).map_err(|e| format!("{title}, run {number}: {e}"))?;
                let (seen, judged) = case.judged(engine, &log);
                let mut text = String::new();
                for reason in &seen.reasons {
                    text += &format!("inconclusive: {reason}\n");
                }
                for v in &judged.violations {
                    text += &format!("fails: {}\n", v.message);
                }
                write(&folder.join("found.txt"), &text)?;
                runs.push(run_json(number, &seen, &judged));
                let fails = failing(&statuses(&seen, &judged));
                let verdict = if let Some(reason) = seen.reasons.first() {
                    good = false;
                    let before = fails.map_or(String::new(), |f| format!("; before that it {f}"));
                    format!("INCONCLUSIVE, {reason}{before}")
                } else {
                    let mut fails = fails.unwrap_or("all checks hold".into());
                    let hidden = named(&judged.checks, Status::NotObservable);
                    if !hidden.is_empty() && engine != Engine::Program {
                        fails += &format!(" ({} not observable)", hidden.join(" "));
                    }
                    let known = known.as_ref().map(|k| match k.get(name) {
                        None => vec!["nothing is known about it".to_string()],
                        Some(k) => differs(k, &judged),
                    });
                    match known {
                        None => fails,
                        Some(d) if d.is_empty() => format!("{fails}, as known"),
                        Some(d) => {
                            good = false;
                            format!("{fails}, DIFFERS: {}", d.join("; "))
                        }
                    }
                };
                match verdicts.iter_mut().find(|(v, _)| *v == verdict) {
                    Some((_, n)) => *n += 1,
                    None => verdicts.push((verdict, 1)),
                }
            }
            for (verdict, n) in &verdicts {
                println!("{title:<34} {n:>3} of {} {verdict}", o.runs);
            }
            let unseen = match engine {
                Engine::Program => {
                    "what its devices were asked, so also not device_calls, plans_after_a_fault, buffers_taken_at_the_end"
                }
                _ if case.scenario.has_tasks() => {
                    "how the run of a task ended that was killed or could not write its files"
                }
                _ => "nothing",
            };
            let observation = json!({
                "schema": "chronos-observation/1",
                "evidence_class": "implementation test (Constellation, local host)",
                "name": title,
                "system": {"name": "constellation", "revision": build.constellation},
                "harness": {"name": "fault-schedule", "revision": build.harness},
                "scenario": {
                    "file": case.file.file_name().map(|n| n.to_string_lossy()),
                    "sha256": sha256(&case.file)?,
                },
                "time_mapping": "none: the commands follow each other in the order of the scenario, and a fault \
                    comes at the call that it names; ticks only say from which command on a fault counts",
                "injected": case.scenario.faults.iter().map(|f| f.to_string()).collect::<Vec<_>>(),
                "runs": runs,
                "volatile": {
                    "engine": engine.word(),
                    "not_observed": unseen,
                    "host": format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
                },
            });
            let folder = o.out.join("observations");
            std::fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
            let text = serde_json::to_string_pretty(&observation).map_err(|e| e.to_string())?;
            write(&folder.join(format!("{title}.json")), &(text + "\n"))?;
        }
    }
    Ok(good)
}

fn child(args: &[String]) -> Result<bool> {
    let [what, file, engine, log, rest @ ..] = args else {
        return Err("a child needs more arguments".into());
    };
    let text = std::fs::read_to_string(file).map_err(|e| e.to_string())?;
    let scenario = Scenario::parse(&text)?;
    let engine = Engine::ALL.into_iter().find(|e| e.word() == engine);
    let engine = engine.ok_or("no such engine")?;
    match (what.as_str(), rest) {
        ("session", []) => child::session(&scenario, engine, Path::new(log)).map(|_| true),
        ("task", [number, graph, inputs, out, counts]) => {
            let number = number.parse().map_err(|_| "a task has a number")?;
            let files = child::Files {
                graph: Path::new(graph),
                inputs: Path::new(inputs),
                out: Path::new(out),
                counts: Path::new(counts),
            };
            child::task(&scenario, number, engine, Path::new(log), &files)
        }
        _ => Err("a child is a session or a task".into()),
    }
}

fn judge_again(file: &str, log: &str) -> Result<bool> {
    let case = Case::read(file)?;
    let text = std::fs::read_to_string(log).map_err(|e| format!("{log}: {e}"))?;
    let lines = log::parse(&text)?;
    // The program's calls are not in its log.
    let calls = lines.iter().any(|l| matches!(l, Line::Called(..)));
    let engine = if calls { Engine::Late } else { Engine::Program };
    let (seen, judged) = case.judged(engine, &lines);
    seen.reasons
        .iter()
        .for_each(|r| println!("inconclusive: {r}"));
    judged
        .violations
        .iter()
        .for_each(|v| println!("fails: {}", v.message));
    println!("{}", run_json(1, &seen, &judged));
    Ok(seen.reasons.is_empty())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    let done = match words[..] {
        ["child", ..] => child(&args[1..]),
        ["run", ..] => Options::read(&args[1..]).and_then(|o| run_all(&o)),
        ["check", ..] => Options::read(&args[1..]).and_then(|o| check::check(&o.files, &o.out)),
        ["judge", file, log] => judge_again(file, log),
        _ => Err(USAGE.into()),
    };
    match done {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("fault-schedule: {e}");
            ExitCode::from(if words.first() == Some(&"child") {
                1
            } else {
                2
            })
        }
    }
}
