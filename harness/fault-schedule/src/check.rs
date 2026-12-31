//! Whether the harness notices its own mistakes: faults put somewhere else than the scenario says, lines that did not
//! happen, and logs in which a rule of one of the ten checks is broken. It also looks for faults by the words of the file
//! alone, without the harness's own reader of scenarios.

use crate::Case;
use crate::device::Engine;
use crate::judge::Status;
use crate::log::{self, Answer, Call, Ending, Line};
use crate::run::{Setup, run};
use crate::scenario::{Command, Kind, Result, Scenario, Step, Trouble, What};
use serde_json::{Value, json};
use std::collections::BTreeMap;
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

/// Logs that did not happen, each with one line changed or added.
fn forged(log: &[Line], devices: usize) -> Vec<(String, Vec<Line>)> {
    let mut all = Vec::new();
    for (i, line) in log.iter().enumerate() {
        let mut other: Vec<Vec<Line>> = Vec::new();
        let same = line.clone();
        match line {
            Line::Command(..) => other.push(vec![]),
            Line::Called(d, call, answer) => {
                other.push(vec![match answer {
                    Answer::Ok => Line::Called(*d, call.clone(), device_error(1)),
                    _ => Line::Called(*d, call.clone(), Answer::Ok),
                }]);
                if let Answer::Refused((t, n)) | Answer::Failed((t, n)) = answer {
                    let answer = Answer::Refused((*t, n + 1));
                    other.push(vec![Line::Called(*d, call.clone(), answer)]);
                }
                if let Call::Submit { .. } = call {
                    let call = call.clone();
                    other.push(vec![Line::Called((d + 1) % devices, call, answer.clone())]);
                    other.push(vec![same.clone(), same]);
                }
            }
            Line::File(what, name, how) if what == "write" => {
                let how = if how == "full" { "ok" } else { "full" };
                other.push(vec![Line::File(what.clone(), name.clone(), how.into())]);
            }
            Line::Exit(_) => {
                other.push(vec![Line::Killed(Step::Exit)]);
                other.push(vec![Line::Exit(101)]);
            }
            Line::Killed(step) => {
                let steps = Step::ORDER.iter().filter(|s| *s != step);
                other.extend(steps.map(|s| vec![Line::Killed(*s)]));
                let later = Line::File("write".into(), "report.tmp".into(), "ok".into());
                other.push(vec![same, later]);
            }
            Line::Event {
                device,
                fault: (t, n),
                sticky,
                again,
            } => other.push(vec![Line::Event {
                device: *device,
                fault: (*t, n + 7),
                sticky: *sticky,
                again: again.clone(),
            }]),
            Line::Ended(Ending::NoDevice(Some((t, n))), q) => {
                let ending = Ending::NoDevice(Some((*t, n + 7)));
                other.push(vec![Line::Ended(ending, q.clone())]);
            }
            Line::Ended(Ending::TooManyRecoveries((t, n)), q) => {
                let ending = Ending::TooManyRecoveries((*t, n + 7));
                other.push(vec![Line::Ended(ending, q.clone())]);
            }
            Line::Restored(Some((t, n)), q) => {
                other.push(vec![Line::Restored(Some((*t, n + 7)), q.clone())]);
            }
            _ => {}
        }
        for new in other {
            let words: Vec<String> = new.iter().map(Line::to_string).collect();
            let what = format!("line {}, \"{line}\", as {words:?}", i + 1);
            let mut log = log.to_vec();
            log.splice(i..=i, new);
            all.push((what, log));
        }
    }
    all
}

/// This one is judged as if the scenario allowed no more recoveries than there were.
const LAST_TRY: &str = "a run fails with as many failures as recoveries";

/// The rules of the checks, each of which has to be able to fail: the check, and what is done to a log to break it.
const RULES: &[(usize, &str)] = &[
    (1, "another value is returned"),
    (1, "a late result is read"),
    (2, "memory in use is freed"),
    (2, "memory in use is written"),
    (2, "memory in use is read"),
    (3, "a run fails although another device had no fault"),
    (3, LAST_TRY),
    (3, "a run fails although its work was done"),
    (4, "memory is reserved after a device fault"),
    (4, "memory is written after a device fault"),
    (4, "a calculation is submitted after a device fault"),
    (4, "memory is freed after a device fault"),
    (5, "a device is missing in quarantine"),
    (5, "a device too many is in quarantine"),
    (6, "memory is not freed"),
    (7, "a device is used that is not allowed"),
    (7, "a device in quarantine is used"),
    (7, "a device is used again that was out of memory"),
    (8, "result.json is of an earlier task"),
    (8, "result.json has another value"),
    (8, "result.json says ok and the exit status is 1"),
    (8, "the exit status is 0 and result.json does not say ok"),
    (8, "report.txt is of an earlier task"),
    (9, "a fault is not in the report"),
    (
        9,
        "a device fault is in the report as only not used further",
    ),
    (9, "a device without a fault is in the report"),
    (9, "a restore tells a fault that was none"),
    (10, "the exit status is 0 and the run failed"),
];
/// The rules that only the repaired commit has.
const REPAIRED_RULES: &[(usize, &str)] = &[
    (6, "memory of an earlier command is not freed"),
    (9, "a restore does not tell a fault"),
    (9, "a fault is in the report under another name"),
    (9, "too little memory is in the report as a device fault"),
    (10, "the exit status is 0 and an output is infinite"),
];

/// Logs in which one rule is broken, wherever this log has a place for it. Not every place breaks it: memory that is kept
/// may be in use, for example.
fn broken(scenario: &Scenario, log: &[Line]) -> Vec<(&'static str, Vec<Line>)> {
    let mut all = Vec::new();
    // Where the present command began, what it may use, and what was in quarantine then and is now.
    let (mut start, mut allowed) = (0, Vec::new());
    let (mut before, mut quarantined): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
    let mut no_memory: Vec<usize> = Vec::new();
    let mut faulty: Vec<usize> = Vec::new();
    let mut outputs: Vec<(usize, u64, u64)> = Vec::new();
    let (mut ran, mut plans) = (false, 0);
    // The command that took each memory.
    let mut taken: BTreeMap<(usize, u64), usize> = BTreeMap::new();
    let reserve = |d: usize| Line::Called(d, Call::Reserve(Some(999)), Answer::Ok);
    let ok = |d: usize, call: Call| Line::Called(d, call, Answer::Ok);
    for (i, line) in log.iter().enumerate() {
        let mut instead = |rule: &'static str, lines: Vec<Line>| {
            let mut log = log.to_vec();
            log.splice(i..=i, lines);
            all.push((rule, log));
        };
        let same = line.clone();
        match line {
            Line::Command(_, command) => {
                start = i;
                match command {
                    Command::Run { devices } => allowed = devices.clone(),
                    Command::Task { devices, .. } => {
                        allowed = devices.clone();
                        quarantined.clear();
                    }
                    Command::Restore { .. } => {}
                }
                before = quarantined.clone();
                no_memory.clear();
                faulty.clear();
                (ran, plans) = (false, 0);
            }
            Line::Plan => {
                plans += 1;
                if let Some(d) = (0..scenario.devices).find(|d| !allowed.contains(d)) {
                    instead(
                        "a device is used that is not allowed",
                        vec![same.clone(), reserve(d)],
                    );
                }
                if let Some(d) = before.first() {
                    instead(
                        "a device in quarantine is used",
                        vec![same.clone(), reserve(*d)],
                    );
                }
                if let Some(d) = no_memory.iter().find(|d| !faulty.contains(d)) {
                    let rule = "a device is used again that was out of memory";
                    instead(rule, vec![same, reserve(*d)]);
                }
                if plans > 1 {
                    // It fails before it begins again. After its work, another rule would forbid that too.
                    let mut log = log[..=i].to_vec();
                    log.push(Line::Ended(Ending::NoDevice(None), quarantined.clone()));
                    all.push((LAST_TRY, log));
                }
            }
            Line::Called(d, call, answer) => {
                if let (
                    Call::Submit {
                        ticket: Some(t),
                        inputs,
                        output,
                        ..
                    },
                    Answer::Ok,
                ) = (call, answer)
                {
                    outputs.push((*d, *t, *output));
                    let mut then = |rule, call| instead(rule, vec![same.clone(), ok(*d, call)]);
                    then("memory in use is freed", Call::Free(*output));
                    then("memory in use is written", Call::CopyIn(inputs[0]));
                    then("memory in use is read", Call::CopyOut(*output, vec![]));
                }
                if let Call::Abandon(t) = call
                    && let Some((_, _, b)) = outputs.iter().rfind(|(x, y, _)| (x, y) == (d, t))
                {
                    let read = ok(*d, Call::CopyOut(*b, vec![]));
                    instead("a late result is read", vec![same.clone(), read]);
                }
                if let (Call::Reserve(Some(b)), Answer::Ok) = (call, answer) {
                    taken.insert((*d, *b), start);
                }
                if let (Call::Free(b), Answer::Ok) = (call, answer) {
                    let rule = match taken.remove(&(*d, *b)) == Some(start) {
                        true => "memory is not freed",
                        false => "memory of an earlier command is not freed",
                    };
                    instead(rule, vec![]);
                }
                if let Answer::Refused((t, _)) | Answer::Failed((t, _)) = answer {
                    if *t == Trouble::OutOfMemory {
                        no_memory.push(*d);
                    } else {
                        faulty.push(*d);
                        let mut then = |rule, call| instead(rule, vec![same.clone(), ok(*d, call)]);
                        then(
                            "memory is reserved after a device fault",
                            Call::Reserve(Some(999)),
                        );
                        then("memory is written after a device fault", Call::CopyIn(999));
                        then(
                            "a calculation is submitted after a device fault",
                            Call::Submit {
                                ticket: Some(999),
                                makes: scenario.operations[0].makes.clone(),
                                inputs: vec![998],
                                output: 999,
                            },
                        );
                        then("memory is freed after a device fault", Call::Free(999));
                    }
                }
            }
            Line::Output(name, v) if !v.is_empty() => {
                let mut v = v.clone();
                v[0] = v[0].map(|x| x ^ 1);
                instead(
                    "another value is returned",
                    vec![Line::Output(name.clone(), v)],
                );
            }
            Line::Ended(ending, q) => {
                ran = *ending == Ending::Ok;
                let fails = Line::Ended(Ending::NoDevice(None), q.clone());
                if ran {
                    let rule = "a run fails although another device had no fault";
                    instead(rule, vec![fails.clone()]);
                    let troubled = [no_memory.clone(), faulty.clone()].concat();
                    if let (Line::Command(n, Command::Run { .. }), false) =
                        (&log[start], troubled.is_empty())
                    {
                        // The caller allowed only devices that had trouble.
                        let mut log = log.to_vec();
                        log[start] = Line::Command(*n, Command::Run { devices: troubled });
                        log[i] = fails;
                        all.push(("a run fails although its work was done", log));
                    }
                }
                let mut settles = |rule, q| {
                    let mut log = log.to_vec();
                    log[i] = Line::Ended(ending.clone(), q);
                    // What comes later contradicts the changed line too, and is not what is asked here.
                    log.truncate(i + 1);
                    all.push((rule, log));
                };
                if !q.is_empty() {
                    settles("a device is missing in quarantine", q[1..].to_vec());
                }
                if let Some(d) = (0..scenario.devices).find(|d| !q.contains(d)) {
                    let q = [q.clone(), vec![d]].concat();
                    settles("a device too many is in quarantine", q);
                }
                quarantined = q.clone();
            }
            Line::Restored(fault, q) => {
                match fault {
                    Some(_) => instead(
                        "a restore does not tell a fault",
                        vec![Line::Restored(None, q.clone())],
                    ),
                    None => instead(
                        "a restore tells a fault that was none",
                        vec![Line::Restored(Some((Trouble::DeviceError, 1)), q.clone())],
                    ),
                }
                quarantined = q.clone();
            }
            Line::Event {
                device,
                fault: (t, n),
                sticky,
                again,
            } => {
                let event = |device, t, sticky| Line::Event {
                    device,
                    fault: (t, *n),
                    sticky,
                    again: again.clone(),
                };
                instead("a fault is not in the report", vec![]);
                if *sticky {
                    let rule = "a device fault is in the report as only not used further";
                    instead(rule, vec![event(*device, *t, false)]);
                    let other = match t {
                        Trouble::Timeout => Trouble::DeviceError,
                        _ => Trouble::Timeout,
                    };
                    let rule = "a fault is in the report under another name";
                    instead(rule, vec![event(*device, other, true)]);
                } else {
                    let rule = "too little memory is in the report as a device fault";
                    instead(rule, vec![event(*device, *t, true)]);
                }
                let healthy = |d: &usize| !no_memory.contains(d) && !faulty.contains(d);
                if let Some(d) = (0..scenario.devices).find(healthy) {
                    let rule = "a device without a fault is in the report";
                    instead(rule, vec![same, event(d, *t, *sticky)]);
                }
            }
            Line::Exit(0) => {
                let rule = "result.json says ok and the exit status is 1";
                instead(rule, vec![Line::Exit(1)]);
            }
            Line::Exit(_) => {
                let rule = match ran {
                    true => "the exit status is 0 and an output is infinite",
                    false => "the exit status is 0 and the run failed",
                };
                instead(rule, vec![Line::Exit(0)]);
            }
            Line::FoundResult(n, Some(outputs)) => {
                if *n > 1 {
                    let rule = "result.json is of an earlier task";
                    instead(rule, vec![Line::FoundResult(n - 1, Some(outputs.clone()))]);
                }
                let rule = "the exit status is 0 and result.json does not say ok";
                instead(rule, vec![Line::FoundResult(*n, None)]);
                let mut outputs = outputs.clone();
                if let Some(x) = outputs.first_mut().and_then(|(_, v)| v.first_mut()) {
                    *x = x.map(|x| x ^ 1);
                }
                let rule = "result.json has another value";
                instead(rule, vec![Line::FoundResult(*n, Some(outputs))]);
            }
            Line::FoundReport(n, failed) if *n > 1 => {
                let rule = "report.txt is of an earlier task";
                instead(rule, vec![Line::FoundReport(n - 1, *failed)]);
            }
            _ => {}
        }
    }
    all
}

/// Every key of a scenario with its default, read from the words of the file. It shares nothing with `scenario.rs`.
fn meant(json: &Value) -> Value {
    let or = |v: &Value, key: &str, default: Value| match &v[key] {
        Value::Null => default,
        given => given.clone(),
    };
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    let cluster = &json["cluster"];
    let count = cluster["devices"].as_u64().unwrap_or(2);
    let all: Vec<Value> = (0..count).map(|d| json!(format!("d{d}"))).collect();
    let operations = list(&cluster["operations"]).into_iter().map(|o| {
        let mut on = list(&o["on"]);
        on.extend(all.iter().filter(|d| !list(&o["on"]).contains(d)).cloned());
        json!([o["makes"], o["from"], on, or(&o, "infinite", json!(false))])
    });
    let workload = list(&json["workload"]).into_iter().map(|w| {
        let allowed = |v: &Value| {
            let mut v = list(&or(v, "devices", json!(all)));
            v.sort_by_key(|d| d.to_string());
            v
        };
        if w["restore"].is_object() {
            json!([w["at"], "restore", w["restore"]["device"]])
        } else if w["task"].is_object() {
            let ready = or(&w["task"], "ready", json!(true));
            json!([w["at"], "task", allowed(&w["task"]), ready])
        } else {
            json!([w["at"], "run", allowed(&w["run"])])
        }
    });
    let faults = list(&json["faults"]).into_iter().map(|f| {
        let times = match f["stays"] == json!(true) {
            true => json!("all"),
            false => or(&f, "times", json!(1)),
        };
        let place = [
            &f["device"],
            &f["call"],
            &f["waits"],
            &f["file"],
            &f["before"],
        ];
        json!([f["at"], f["kind"], place, or(&f, "number", json!(0)), times])
    });
    json!({
        "devices": count,
        "recoveries": or(cluster, "recoveries", json!(2)),
        "operations": operations.collect::<Vec<_>>(),
        "outputs": cluster["outputs"],
        "workload": workload.collect::<Vec<_>>(),
        "faults": faults.collect::<Vec<_>>(),
    })
}

/// The same from what `scenario.rs` read.
fn read(s: &Scenario) -> Value {
    let name = |d: &usize| format!("d{d}");
    let names = |v: &[usize]| v.iter().map(name).collect::<Vec<_>>();
    let operations = s.operations.iter();
    let operations = operations.map(|o| json!([o.makes, o.from, names(&o.on), o.infinite]));
    let workload = s.workload.iter().map(|w| match &w.command {
        Command::Run { devices } => json!([w.at, "run", names(devices)]),
        Command::Restore { device } => json!([w.at, "restore", name(device)]),
        Command::Task { devices, ready } => json!([w.at, "task", names(devices), ready]),
    });
    let faults = s.faults.iter().map(|f| {
        let (kind, place) = match f.what {
            What::Device {
                device,
                call,
                trouble,
            } => {
                let kind = match trouble {
                    Trouble::OutOfMemory => "out-of-memory",
                    Trouble::DeviceError => "device-error",
                    Trouble::Timeout => "timeout",
                };
                let call = match call {
                    Kind::Reserve => "reserve",
                    Kind::CopyIn => "copy-in",
                    Kind::Submit => "submit",
                    Kind::Wait => "wait",
                    Kind::CopyOut => "copy-out",
                    Kind::Free => "free",
                    Kind::Work => "work",
                };
                (kind, json!([name(&device), call, null, null, null]))
            }
            What::Hang { device, waits } => {
                ("hang", json!([name(&device), null, waits, null, null]))
            }
            What::Full { result } => {
                let file = if result { "result" } else { "report" };
                ("full", json!([null, null, null, file, null]))
            }
            What::Kill { before } => {
                let before = match before {
                    Step::ClearResult => "clear-result",
                    Step::ClearReport => "clear-report",
                    Step::Prepare => "prepare",
                    Step::Run => "run",
                    Step::WriteReport => "write-report",
                    Step::RenameReport => "rename-report",
                    Step::WriteResult => "write-result",
                    Step::RenameResult => "rename-result",
                    Step::Exit => "exit",
                };
                ("kill", json!([null, null, null, null, before]))
            }
        };
        let times = f.times.map_or(json!("all"), |n| json!(n));
        json!([f.at, kind, place, f.number, times])
    });
    json!({
        "devices": s.devices,
        "recoveries": s.recoveries,
        "operations": operations.collect::<Vec<_>>(),
        "outputs": s.outputs,
        "workload": workload.collect::<Vec<_>>(),
        "faults": faults.collect::<Vec<_>>(),
    })
}

/// Two scenarios that use every key and every word of the format, none with its default.
fn every_word() -> [Value; 2] {
    let with = |workload: Value, faults: Vec<Value>| {
        json!({
            "schema": "chronos-scenario/1", "name": "every-word", "model": "constellation-exec-any",
            "cluster": {
                "devices": 3, "recoveries": 1, "outputs": ["d", "c"],
                "operations": [
                    {"makes": "c", "from": ["a", "b"], "on": ["d2", "d0"]},
                    {"makes": "d", "from": ["c"], "on": ["d1"], "infinite": true},
                ],
            },
            "workload": workload, "faults": faults,
        })
    };
    let mut of_devices = vec![
        json!({"at": 3, "kind": "hang", "device": "d1", "number": 2, "waits": 4}),
        json!({"at": 4, "kind": "hang", "device": "d2", "stays": true}),
    ];
    for (i, call) in ["reserve", "copy-in", "submit", "wait", "copy-out", "free"]
        .iter()
        .enumerate()
    {
        for kind in ["out-of-memory", "device-error", "timeout"] {
            of_devices.push(json!({"at": i, "kind": kind, "device": "d2", "call": call, "number": i, "times": 5}));
        }
    }
    of_devices.push(
        json!({"at": 1, "kind": "device-error", "device": "d1", "call": "work", "stays": true}),
    );
    let mut of_tasks = vec![
        json!({"at": 7, "kind": "full", "file": "result", "number": 1}),
        json!({"at": 8, "kind": "full", "file": "report", "times": 2}),
    ];
    for (i, step) in Step::ORDER.iter().enumerate() {
        of_tasks.push(json!({"at": i, "kind": "kill", "before": step.to_string(), "number": i}));
    }
    [
        with(
            json!([
                {"at": 1, "run": {"devices": ["d2", "d1"]}},
                {"at": 2, "restore": {"device": "d2"}},
                {"at": 9, "run": {}},
            ]),
            of_devices,
        ),
        with(
            json!([{"at": 5, "task": {"devices": ["d1"], "ready": false}}, {"at": 9, "task": {}}]),
            of_tasks,
        ),
    ]
}

/// One fault, as the words of a file, put into a scenario without any.
fn single_faults(json: &Value) -> Vec<Value> {
    let ticks: Vec<&Value> = json["workload"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|w| &w["at"])
        .collect();
    let mut all = Vec::new();
    for (i, at) in ticks.into_iter().enumerate() {
        for device in ["d0", "d1"] {
            for number in [0, 1, 3] {
                for call in [
                    "reserve", "copy-in", "submit", "wait", "copy-out", "free", "work",
                ] {
                    // Each kind comes at each call; it does not need all combinations with the rest.
                    let kinds = ["out-of-memory", "device-error", "timeout"];
                    let kind =
                        kinds[(i + number + call.len()) % if call == "work" { 2 } else { 3 }];
                    all.push(json!({"at": at, "kind": kind, "device": device, "call": call, "number": number}));
                }
                all.push(json!({"at": at, "kind": "hang", "device": device, "number": number}));
            }
            for (key, value) in [("times", json!(2)), ("stays", json!(true))] {
                for call in ["copy-in", "wait"] {
                    let mut fault =
                        json!({"at": at, "kind": "device-error", "device": device, "call": call});
                    fault[key] = value.clone();
                    all.push(fault);
                }
            }
        }
    }
    all
}

/// Looks for the one fault of a scenario in the words of its log. Gives how often it struck, or what is wrong. This is a
/// third way to count: it reads neither the scenario nor the log with the code of the harness.
fn by_words(json: &Value, log: &str) -> std::result::Result<usize, String> {
    let fault = &json["faults"][0];
    let word = |key: &str| fault[key].as_str().unwrap_or("");
    let (kind, device) = (word("kind"), word("device"));
    let late = kind == "hang" || word("call") == "work";
    let call = if late { "submit" } else { word("call") };
    let number = fault["number"].as_u64().unwrap_or(0);
    let last = match fault["stays"].as_bool() {
        Some(true) => u64::MAX,
        _ => number + fault["times"].as_u64().unwrap_or(1) - 1,
    };
    let mut counts = false;
    let (mut seen, mut struck) = (0, 0);
    // The calculations that it struck and nobody has waited for.
    let mut tickets: Vec<&str> = Vec::new();
    for (i, line) in log.lines().enumerate() {
        let words: Vec<&str> = line.split(' ').collect();
        if words[0] == "command" {
            let n: usize = words[1].parse().map_err(|_| "a command has no number")?;
            counts |= json["workload"][n - 1]["at"].as_i64() >= fault["at"].as_i64();
            if words[2] == "task" {
                tickets.clear();
            }
        }
        if words[0] != "call" {
            continue;
        }
        let here = words[1] == device;
        let mut refused = false;
        if here && counts && words[2] == call && !(late && words[3] == "none") {
            let hit = (number..=last).contains(&seen);
            seen += 1;
            if hit && late {
                struck += 1;
                tickets.push(words[3]);
            }
            refused = hit && !late;
            struck += usize::from(refused);
        }
        let mut expected = if refused {
            format!(" refused {kind}:1")
        } else {
            " ok".into()
        };
        if here && words[2] == "wait" && late {
            if kind == "hang" && !tickets.is_empty() {
                // It is not known here whether this one comes before the one that hangs.
                if words[3] == tickets[0] {
                    expected = " refused timeout:1".into();
                } else if line.ends_with(" refused timeout:1") {
                    continue;
                }
            } else if let Some(at) = tickets.iter().position(|t| *t == words[3]) {
                tickets.remove(at);
                expected = format!(" failed {kind}:1");
            }
        }
        if !line.ends_with(&expected) {
            return Err(format!(
                "line {}, \"{line}\", should end with \"{expected}\"",
                i + 1
            ));
        }
    }
    Ok(struck)
}

/// The placement by the words of the file, for a scenario without a fault.
fn words_of(case: &Case, json: &Value, out: &Path, score: &mut Score) -> Result<()> {
    let name = &case.scenario.name;
    for (n, fault) in single_faults(json).into_iter().enumerate() {
        let mut json = json.clone();
        json["faults"] = json!([fault]);
        let file = out.join(format!("{name}-words-{n}.json"));
        std::fs::write(&file, json.to_string()).map_err(|e| e.to_string())?;
        let one = Case::read(&file.to_string_lossy())?;
        let folder = out.join(format!("{name}-words")).join(n.to_string());
        let setup = Setup {
            scenario: &one.scenario,
            file: &one.file,
            engine: if n % 2 == 0 {
                Engine::Late
            } else {
                Engine::Cpu
            },
            program: None,
        };
        let log = run(&setup, &folder)?;
        let text = std::fs::read_to_string(folder.join("calls.log")).map_err(|e| e.to_string())?;
        score.made += 1;
        let seen = one.judged(setup.engine, &log).0;
        let problem = match (by_words(&json, &text), seen.reasons.first()) {
            (Err(why), _) => Some(why),
            (Ok(struck), None) if (struck > 0) != !seen.struck.is_empty() => Some(format!(
                "{struck} times by the words, and the witness says otherwise"
            )),
            (Ok(_), Some(why)) => Some(format!("the witness: {why}")),
            (Ok(0), None) => {
                score.empty += 1;
                None
            }
            (Ok(_), None) => {
                score.noticed += 1;
                None
            }
        };
        if let Some(why) = problem {
            score.problems.push(format!("{name} with {fault}: {why}"));
        }
    }
    Ok(())
}

pub fn check(files: &[String], out: &Path) -> Result<bool> {
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let out = &out.canonicalize().map_err(|e| e.to_string())?;
    let mut faults = Score::default();
    let mut lines = Score::default();
    let mut words = Score::default();
    let mut rules: Vec<(usize, &str)> = RULES.to_vec();
    if cfg!(feature = "repaired") {
        rules.extend(REPAIRED_RULES);
    }
    let mut broke: Vec<Score> = rules.iter().map(|_| Score::default()).collect();
    for json in every_word() {
        match Scenario::parse(&json.to_string()) {
            Ok(s) if meant(&json) == read(&s) => {}
            Ok(s) => words
                .problems
                .push(format!("{} is read as {}", meant(&json), read(&s))),
            Err(e) => words
                .problems
                .push(format!("a scenario with every word is refused: {e}")),
        }
    }
    for file in files {
        let case = Case::read(file)?;
        let name = &case.scenario.name;
        let text = std::fs::read_to_string(&case.file).map_err(|e| e.to_string())?;
        let json: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        if meant(&json) != read(&case.scenario) {
            words
                .problems
                .push(format!("{name} is read as something else than it says"));
        }
        if case.scenario.faults.is_empty() {
            words_of(&case, &json, out, &mut words)?;
        }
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
            for (rule, log) in broken(&case.scenario, &right) {
                let Some(at) = rules.iter().position(|(_, r)| *r == rule) else {
                    continue;
                };
                let k = rules[at].0 - 1;
                if judged.checks[k] == Status::Fail {
                    // It cannot get worse.
                    continue;
                }
                broke[at].made += 1;
                let mut asked = Case {
                    scenario: case.scenario.clone(),
                    file: case.file.clone(),
                    right: case.right.clone(),
                };
                if rule == LAST_TRY {
                    let start = log.iter().rposition(|l| matches!(l, Line::Command(..)));
                    let run = &log[start.unwrap_or(0)..];
                    let plans = run.iter().filter(|l| **l == Line::Plan).count();
                    asked.scenario.recoveries = plans as u32 - 1;
                }
                let seen = asked.judged(engine, &log).1.checks[k] == Status::Fail;
                broke[at].noticed += usize::from(seen);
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
        "faults found by the words of the file: {} placed, {} found, {} never reached",
        words.made, words.noticed, words.empty
    );
    if words.noticed == 0 {
        words
            .problems
            .push("no scenario without a fault to place one in".into());
    }
    println!(
        "faults somewhere else: {} made, {} noticed, {} without any effect",
        faults.made, faults.noticed, faults.empty
    );
    println!(
        "lines that did not happen: {} made, {} noticed",
        lines.made, lines.noticed
    );
    println!("rules of the checks, broken in logs in which the check holds:");
    for ((k, rule), score) in rules.iter().zip(&mut broke) {
        println!(
            "  k{k:<3} {rule}: at {} places, seen at {}",
            score.made, score.noticed
        );
        if score.noticed == 0 {
            score.problems.push(format!("k{k} never fails when {rule}"));
        }
    }
    let problems = [words, faults, lines]
        .into_iter()
        .chain(broke)
        .flat_map(|s| s.problems);
    let mut good = true;
    for problem in problems {
        good = false;
        println!("PROBLEM {problem}");
    }
    Ok(good)
}
