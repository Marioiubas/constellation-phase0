//! Whether the harness notices its own mistakes: faults put somewhere else than the scenario says, answers that nobody
//! gave, and logs in which one of the ten checks is broken.

use crate::Case;
use crate::device::Engine;
use crate::judge::{CHECKS, Status};
use crate::log::{self, Answer, Call, Ending, Line};
use crate::run::{Setup, run};
use crate::scenario::{Command, Kind, Result, Scenario, Step, Trouble};
use serde_json::{Value, json};
use std::path::Path;

#[derive(Default)]
struct Score {
    /// How many mistakes were made, and how many were noticed.
    made: usize,
    noticed: usize,
    /// Those that changed nothing at all, because the scenario never comes to the place.
    empty: usize,
    problems: Vec<String>,
}

/// The faults of a scenario, each one in turn somewhere else. The other ones keep their places in the file.
fn displaced(json: &Value, scenario: &Scenario) -> Vec<(String, Value)> {
    let mut all = Vec::new();
    let faults = json["faults"].as_array().cloned().unwrap_or_default();
    let ticks: Vec<i64> = scenario.workload.iter().map(|w| w.at).collect();
    for (i, fault) in faults.iter().enumerate() {
        let mut put = |what: String, changes: &[(&str, Value)]| {
            let mut fault = fault.clone();
            for (key, value) in changes {
                fault[*key] = value.clone();
            }
            let mut json = json.clone();
            json["faults"][i] = fault;
            all.push((format!("fault {} {what}", i + 1), json));
        };
        let number = fault["number"].as_i64().unwrap_or(0);
        put("never".into(), &[("number", json!(1_000_000))]);
        put("one later".into(), &[("number", json!(number + 1))]);
        if number > 0 {
            put("one earlier".into(), &[("number", json!(number - 1))]);
        }
        for at in &ticks {
            if fault["at"].as_i64() != Some(*at) {
                put(format!("counted from tick {at}"), &[("at", json!(at))]);
            }
        }
        if let Some(device) = fault["device"].as_str() {
            for d in (0..scenario.devices).map(|d| format!("d{d}")) {
                if d != device {
                    put(format!("on {d}"), &[("device", json!(d))]);
                }
            }
        }
        if let Some(call) = fault["call"].as_str() {
            for kind in Kind::ALL
                .map(|k| k.to_string())
                .iter()
                .filter(|k| *k != call)
            {
                put(format!("at {kind}"), &[("call", json!(kind))]);
            }
            for t in Trouble::ALL.map(|t| t.to_string()) {
                if fault["kind"] != json!(t) {
                    put(format!("as {t}"), &[("kind", json!(t))]);
                }
            }
        }
        if fault["kind"] != json!("kill") && fault["stays"] != json!(true) {
            let times = fault["times"].as_i64().unwrap_or(1);
            put("once more".into(), &[("times", json!(times + 1))]);
        }
        if let Some(waits) = fault["waits"].as_i64() {
            put("for one more wait".into(), &[("waits", json!(waits + 1))]);
        }
        match fault["file"].as_str() {
            Some("result") => put("for the other file".into(), &[("file", json!("report"))]),
            Some(_) => put("for the other file".into(), &[("file", json!("result"))]),
            None => {}
        }
        if let Some(before) = fault["before"].as_str() {
            for step in Step::ORDER
                .iter()
                .map(|s| s.to_string())
                .filter(|s| s != before)
            {
                put(format!("before {step}"), &[("before", json!(step))]);
            }
        }
    }
    all
}

/// A log without what differs between equal runs: the order in which memory is freed, and paths.
fn plain(log: &[Line]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut frees: Vec<String> = Vec::new();
    for line in log {
        match line {
            Line::Called(d, Call::Free(_), answer) => frees.push(format!("free d{d} {answer}")),
            Line::Said(_) => {}
            line => {
                frees.sort();
                out.append(&mut frees);
                out.push(line.to_string());
            }
        }
    }
    frees.sort();
    out.append(&mut frees);
    out
}

fn device_error(n: usize) -> Answer {
    Answer::Refused((Trouble::DeviceError, n))
}

/// Logs that did not happen, each with one line changed.
fn forged(log: &[Line], devices: usize) -> Vec<(String, Vec<Line>)> {
    let mut all = Vec::new();
    for (i, line) in log.iter().enumerate() {
        let mut other = Vec::new();
        match line {
            Line::Called(d, call, answer) => {
                other.push(match answer {
                    Answer::Ok => Line::Called(*d, call.clone(), device_error(1)),
                    _ => Line::Called(*d, call.clone(), Answer::Ok),
                });
                if let Answer::Refused((t, n)) | Answer::Failed((t, n)) = answer {
                    other.push(Line::Called(*d, call.clone(), Answer::Refused((*t, n + 1))));
                }
                if let Call::Submit { .. } = call {
                    other.push(Line::Called(
                        (d + 1) % devices,
                        call.clone(),
                        answer.clone(),
                    ));
                }
            }
            Line::File(what, name, how) if what == "write" => {
                let how = if how == "full" { "ok" } else { "full" };
                other.push(Line::File(what.clone(), name.clone(), how.into()));
            }
            Line::Exit(_) => other.push(Line::Killed(Step::Exit)),
            Line::Killed(step) => {
                let steps = Step::ORDER.iter().filter(|s| *s != step);
                other.extend(steps.map(|s| Line::Killed(*s)));
            }
            _ => {}
        }
        for new in other {
            let mut log = log.to_vec();
            let what = format!("line {}, \"{line}\", as \"{new}\"", i + 1);
            log[i] = new;
            all.push((what, log));
        }
    }
    all
}

/// Logs in which check `k` is broken, as far as this log has a place for it.
fn broken(k: usize, scenario: &Scenario, log: &[Line]) -> Vec<Vec<Line>> {
    let mut all = Vec::new();
    let mut allowed: Vec<usize> = Vec::new();
    for (i, line) in log.iter().enumerate() {
        if let Line::Command(_, Command::Run { devices } | Command::Task { devices, .. }) = line {
            allowed = devices.clone();
        }
        let mut instead = |lines: Vec<Line>| {
            let mut log = log.to_vec();
            log.splice(i..=i, lines);
            all.push(log);
        };
        let same = line.clone();
        let reserve = |d: usize| Line::Called(d, Call::Reserve(Some(999)), Answer::Ok);
        match (k, line) {
            (1, Line::Output(name, v)) if !v.is_empty() => {
                let mut v = v.clone();
                v[0] = v[0].map(|x| x ^ 1);
                instead(vec![Line::Output(name.clone(), v)]);
            }
            (2, Line::Called(d, Call::Submit { output, .. }, Answer::Ok)) => {
                instead(vec![
                    same,
                    Line::Called(*d, Call::Free(*output), Answer::Ok),
                ]);
            }
            (3, Line::Ended(Ending::Ok, q)) => {
                instead(vec![Line::Ended(Ending::NoDevice(None), q.clone())]);
            }
            (4, Line::Called(d, _, Answer::Refused((t, _)))) if *t != Trouble::OutOfMemory => {
                instead(vec![same, reserve(*d)]);
            }
            (5, Line::Ended(ending, q)) => {
                let mut q = q.clone();
                match q.pop() {
                    Some(_) => {}
                    None => q.push(0),
                }
                instead(vec![Line::Ended(ending.clone(), q)]);
            }
            (6, Line::Called(_, Call::Free(_), Answer::Ok)) => instead(vec![]),
            (7, Line::Plan) => {
                if let Some(d) = (0..scenario.devices).find(|d| !allowed.contains(d)) {
                    instead(vec![same, reserve(d)]);
                }
            }
            (8, Line::FoundResult(n, Some(v))) if *n > 1 => {
                instead(vec![Line::FoundResult(n - 1, Some(v.clone()))]);
            }
            (9, Line::Event { .. }) => instead(vec![]),
            (10, Line::Exit(1)) => instead(vec![Line::Exit(0)]),
            _ => {}
        }
    }
    all
}

pub fn check(files: &[String], out: &Path) -> Result<bool> {
    let mut faults = Score::default();
    let mut lines = Score::default();
    let mut checks: Vec<Score> = CHECKS.iter().map(|_| Score::default()).collect();
    for file in files {
        let case = Case::read(file)?;
        let name = &case.scenario.name;
        let text = std::fs::read_to_string(&case.file).map_err(|e| e.to_string())?;
        let json: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        for engine in [Engine::Late, Engine::Cpu] {
            let folder = out.join(format!("{name}-{}", engine.word()));
            let setup = Setup {
                scenario: &case.scenario,
                file: &case.file,
                engine,
                program: None,
            };
            let right = run(&setup, &folder.join("right"))?;
            let (seen, judged) = case.judged(engine, &right);
            for reason in seen.reasons {
                faults
                    .problems
                    .push(format!("{name}, undisturbed: {reason}"));
            }
            for (n, (what, json)) in displaced(&json, &case.scenario).into_iter().enumerate() {
                // Some are no faults at all, such as a calculation that is not done in time and is no hang.
                let text = json.to_string();
                let Ok(other) = Scenario::parse(&text) else {
                    continue;
                };
                let folder = folder.join(n.to_string());
                let file = out.join(format!("{name}-{}-{n}.json", engine.word()));
                std::fs::write(&file, text).map_err(|e| e.to_string())?;
                let setup = Setup {
                    scenario: &other,
                    file: &file,
                    engine,
                    program: None,
                };
                let log = run(&setup, &folder)?;
                faults.made += 1;
                if !case.judged(engine, &log).0.reasons.is_empty() {
                    faults.noticed += 1;
                } else if plain(&log) == plain(&right) {
                    faults.empty += 1;
                } else {
                    let place = folder.display();
                    faults
                        .problems
                        .push(format!("{name}, {what}: not noticed ({place})"));
                }
            }
            for (what, log) in forged(&right, case.scenario.devices) {
                lines.made += 1;
                match case.judged(engine, &log).0.reasons.is_empty() {
                    false => lines.noticed += 1,
                    true => lines.problems.push(format!("{name}, {what}: not noticed")),
                }
            }
            for (k, score) in checks.iter_mut().enumerate() {
                if judged.checks[k] == Status::Fail {
                    // It cannot get worse.
                    continue;
                }
                for log in broken(k + 1, &case.scenario, &right) {
                    score.made += 1;
                    score.noticed +=
                        usize::from(case.judged(engine, &log).1.checks[k] == Status::Fail);
                }
            }
            for line in &right {
                if log::parse(&line.to_string()) != Ok(vec![line.clone()]) {
                    lines
                        .problems
                        .push(format!("{name}: \"{line}\" is read as something else"));
                }
            }
        }
    }
    println!(
        "faults somewhere else: {} made, {} noticed, {} without any effect",
        faults.made, faults.noticed, faults.empty
    );
    println!(
        "lines that did not happen: {} made, {} noticed",
        lines.made, lines.noticed
    );
    for (check, score) in CHECKS.iter().zip(&mut checks) {
        println!(
            "{check}: broken {} times, seen {} times",
            score.made, score.noticed
        );
        if score.noticed == 0 {
            score.problems.push(format!("{check} never fails"));
        }
    }
    let problems = [faults, lines]
        .into_iter()
        .chain(checks)
        .flat_map(|s| s.problems);
    let mut good = true;
    for problem in problems {
        good = false;
        println!("PROBLEM {problem}");
    }
    Ok(good)
}
