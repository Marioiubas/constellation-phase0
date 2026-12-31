//! The ten checks and what a run counts, from the log alone. They are the checks `k1` to `k10` of the models, written
//! again here from their definitions; README.md has them in words.
//!
//! The checks know what the host knows: a calculation is outstanding from its submission until a wait says that it is
//! over, also if the device was done with it earlier.

use crate::log::{Answer, Call, Ending, Line, Values};
use crate::scenario::{Command, Scenario, Step, Trouble};
use std::collections::{BTreeMap, BTreeSet};

pub const CHECKS: [&str; 10] = [
    "k1-same-result",
    "k2-no-memory-in-use",
    "k3-another-device-does-it",
    "k4-left-alone-after-a-fault",
    "k5-quarantine-is-for-faults",
    "k6-memory-comes-back",
    "k7-only-allowed-devices",
    "k8-ok-file-is-this-run",
    "k9-every-fault-is-told",
    "k10-exit-status-0-means-success",
];
const REPAIRED: bool = cfg!(feature = "repaired");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Pass,
    Fail,
    NotExercised,
    NotObservable,
}

impl Status {
    pub fn word(self) -> &'static str {
        match self {
            Status::Pass => "pass",
            Status::Fail => "fail",
            Status::NotExercised => "not_exercised",
            Status::NotObservable => "not_observable",
        }
    }
}

pub struct Judged {
    pub outcome: String,
    pub checks: [Status; 10],
    pub violations: Vec<Violation>,
    /// The devices that the run should go on without, at each plan.
    pub troubled: Vec<BTreeSet<usize>>,
    /// What could not be counted is not here.
    pub counts: Vec<(&'static str, u64)>,
}

pub struct Violation {
    /// The check, from 0, and the line at which it was seen, from 1.
    pub check: usize,
    pub line: usize,
    pub message: String,
}

/// A device and a number that this device gave.
type Of = (usize, u64);

struct Outstanding {
    inputs: Vec<u64>,
    output: u64,
    given_up: bool,
    command: usize,
}

/// What happened to a device in the present command.
#[derive(Default)]
struct Condition {
    /// The kinds of its device faults.
    faults: BTreeSet<Trouble>,
    /// It had too little memory for work of this command.
    no_memory: bool,
}

/// What is known since the present command began.
struct Now {
    number: usize,
    command: Command,
    /// The devices that were in quarantine when it began.
    before: BTreeSet<usize>,
    troubled: BTreeMap<usize, Condition>,
    /// The devices that refused a wait or a free and have not answered a wait since: for what an earlier command left
    /// behind (true), and for what this one took.
    refused: BTreeSet<(usize, bool)>,
    plans: u64,
    tries_failed: u32,
    this_try_failed: bool,
    this_try_began: bool,
    /// Whether a plan of this command began.
    any_try_began: bool,
    /// The devices with trouble that this commit does not pass over.
    lost: BTreeSet<usize>,
    outputs: BTreeMap<String, Values>,
    events: Vec<(usize, Trouble, bool, Vec<String>)>,
    /// How the run ended, of a run or in a task.
    ending: Option<Ending>,
    end: Option<TaskEnd>,
    result: Option<(usize, Option<BTreeMap<String, Values>>)>,
    report: Option<(usize, bool)>,
}

#[derive(Clone, Copy)]
enum TaskEnd {
    Exit(i32),
    Killed(Step),
}

struct Judge<'a> {
    scenario: &'a Scenario,
    right: &'a BTreeMap<String, Values>,
    /// Whether the log has the calls to the devices.
    calls_seen: bool,
    seen: [bool; 10],
    failed: [bool; 10],
    /// Something about it happened that the log does not show.
    hidden: [bool; 10],
    said: BTreeSet<(usize, String)>,
    violations: Vec<Violation>,
    line: usize,
    troubled: Vec<BTreeSet<usize>>,
    outstanding: BTreeMap<Of, Outstanding>,
    /// Where calculations that were given up on put their results.
    late: BTreeSet<Of>,
    /// The memory that is taken, and the command that took it.
    taken: BTreeMap<Of, usize>,
    /// The operation whose result was put there last.
    holds: BTreeMap<Of, String>,
    should_be: BTreeSet<usize>,
    quarantined: BTreeSet<usize>,
    now: Option<Now>,
    outcome: Vec<String>,
    files: Vec<String>,
    calls: u64,
    ran: Option<u64>,
    did_not_run: Option<u64>,
    plans_after_a_fault: u64,
}

fn finite(v: &Values) -> bool {
    v.iter()
        .all(|x| x.is_some_and(|x| f32::from_bits(x).is_finite()))
}

impl Judge<'_> {
    /// Check `k` was asked something, and this is wrong about it. Said once for each `about`.
    fn wrong(&mut self, k: usize, about: impl ToString, message: String) {
        self.seen[k - 1] = true;
        self.failed[k - 1] = true;
        if self.said.insert((k, about.to_string())) {
            self.violations.push(Violation {
                check: k - 1,
                line: self.line,
                message: format!("line {}, {}: {message}", self.line, CHECKS[k - 1]),
            });
        }
    }

    fn sees(&mut self, k: usize) {
        self.seen[k - 1] = true;
    }

    fn begins(&mut self, number: usize, command: &Command) {
        self.is_over();
        if let Command::Task { .. } = command {
            // A process of its own.
            self.outstanding.clear();
            self.late.clear();
            self.taken.clear();
            self.holds.clear();
            self.should_be.clear();
            self.quarantined.clear();
            self.files.clear();
        }
        let mut before = self.quarantined.clone();
        if let Command::Restore { device } = command {
            before.remove(device);
            self.should_be.remove(device);
        }
        self.now = Some(Now {
            number,
            command: command.clone(),
            before,
            troubled: BTreeMap::new(),
            refused: BTreeSet::new(),
            plans: 0,
            tries_failed: 0,
            this_try_failed: false,
            this_try_began: false,
            any_try_began: false,
            lost: BTreeSet::new(),
            outputs: BTreeMap::new(),
            events: Vec::new(),
            ending: None,
            end: None,
            result: None,
            report: None,
        });
    }

    fn called(&mut self, now: &mut Now, d: usize, call: &Call, answer: &Answer) {
        self.calls += u64::from(*call != Call::Synchronize);
        let n = now.number;
        let work_of = |b: &u64, output_only: bool| {
            let mut users = self.outstanding.iter().filter(|((x, _), w)| {
                *x == d && (w.output == *b || !output_only && w.inputs.contains(b))
            });
            users.next().map(|((_, t), _)| *t)
        };
        // k2: a call that the device refused counts too, because nobody knows what it did.
        let used = match call {
            Call::CopyIn(b) => Some((b, "written", work_of(b, false))),
            Call::CopyOut(b, _) => Some((b, "read", work_of(b, true))),
            Call::Free(b) => Some((b, "freed", work_of(b, false))),
            _ => None,
        };
        if let Some((b, what, user)) = used {
            self.sees(2);
            if let Some(t) = user {
                let message = format!("b{b} of d{d} was {what}, and t{t} may still use it");
                self.wrong(2, format!("{d} {b} {what}"), message);
            }
        }
        // k4: from the first device fault of the run on.
        let is_run = !matches!(now.command, Command::Restore { .. });
        if is_run && now.troubled.get(&d).is_some_and(|t| !t.faults.is_empty()) {
            self.sees(4);
            let busy = self.outstanding.keys().any(|(x, _)| *x == d);
            let what = match call {
                Call::Reserve(_) => Some("memory was reserved"),
                Call::CopyIn(_) => Some("memory was written"),
                Call::Submit { .. } => Some("a calculation was submitted"),
                Call::Free(_) if !REPAIRED => Some("memory was freed"),
                Call::Free(_) if busy => Some("memory was freed while work of it was outstanding"),
                _ => None,
            };
            if let Some(what) = what {
                let message =
                    format!("command {n}: d{d} had a device fault, and then {what} on it");
                self.wrong(4, format!("{n} {d}"), message);
            }
        }
        // k7
        let uses = matches!(
            call,
            Call::Reserve(_) | Call::CopyIn(_) | Call::Submit { .. }
        );
        if uses {
            now.this_try_began = true;
            now.any_try_began = true;
            let allowed = match &now.command {
                Command::Run { devices } | Command::Task { devices, .. } => devices.contains(&d),
                Command::Restore { .. } => false,
            };
            let t = now.troubled.get(&d);
            let why = if !allowed {
                Some("the caller did not allow it")
            } else if now.before.contains(&d) {
                Some("it was in quarantine")
            } else if t.is_some_and(|t| t.no_memory && t.faults.is_empty()) {
                Some("it ran out of memory in this run")
            } else {
                None
            };
            if let Some(why) = why {
                self.wrong(
                    7,
                    format!("{n} {d}"),
                    format!("command {n} used d{d}, and {why}"),
                );
            }
        }
        // k1: a late result is never used.
        if let Call::CopyOut(b, _) = call
            && self.late.contains(&(d, *b))
        {
            let message = format!("b{b} of d{d} was read, the result of work that was given up on");
            self.wrong(1, format!("{d} {b}"), message);
        }
        self.trouble(now, d, call, answer);
        match (call, answer) {
            (Call::Reserve(Some(b)), Answer::Ok) => {
                self.taken.insert((d, *b), n);
            }
            (Call::Free(b), Answer::Ok) => {
                self.taken.remove(&(d, *b));
                self.holds.remove(&(d, *b));
            }
            (Call::CopyIn(b), _) => {
                self.holds.remove(&(d, *b));
            }
            (
                Call::Submit {
                    ticket: Some(t),
                    makes,
                    inputs,
                    output,
                },
                Answer::Ok,
            ) => {
                self.holds.insert((d, *output), makes.clone());
                let work = Outstanding {
                    inputs: inputs.clone(),
                    output: *output,
                    given_up: false,
                    command: n,
                };
                self.outstanding.insert((d, *t), work);
            }
            (Call::Wait(t), Answer::Ok | Answer::Failed(_)) => {
                let work = self.outstanding.remove(&(d, *t));
                let old = work.is_some_and(|w| w.command != n);
                now.refused.remove(&(d, old));
            }
            (Call::Abandon(t), _) => {
                if let Some(work) = self.outstanding.get_mut(&(d, *t)) {
                    work.given_up = true;
                    self.late.insert((d, work.output));
                }
            }
            (Call::CopyOut(b, bits), Answer::Ok) => {
                // What a task's run returns nobody hands out: it is what was read of the outputs.
                if let (Command::Task { .. }, Some(name)) = (&now.command, self.holds.get(&(d, *b)))
                {
                    let bits = bits.iter().copied().map(Some).collect();
                    now.outputs.insert(name.clone(), bits);
                }
            }
            _ => {}
        }
    }

    /// What an answer says about its device.
    fn trouble(&mut self, now: &mut Now, d: usize, call: &Call, answer: &Answer) {
        let (trouble, refused) = match answer {
            Answer::Refused((t, _)) => (*t, true),
            Answer::Failed((t, _)) => (*t, false),
            Answer::Ok | Answer::Wrong(_) => return,
        };
        let work = match call {
            Call::Wait(t) => self.outstanding.get(&(d, *t)),
            _ => None,
        };
        let from = match call {
            Call::Free(b) => self.taken.get(&(d, *b)).copied(),
            _ => work.map(|w| w.command),
        };
        let old = from.is_some_and(|n| n != now.number);
        let (waits, frees) = (matches!(call, Call::Wait(_)), matches!(call, Call::Free(_)));
        if refused && (waits || frees) {
            now.refused.insert((d, old));
        }
        // Work that was given up on says nothing new when it comes back or is still away.
        if work.is_some_and(|w| w.given_up) && (!refused || trouble == Trouble::Timeout) {
            return;
        }
        // Memory of an earlier command that cannot be freed for lack of memory is tried again, and nobody is told.
        if frees && old && trouble == Trouble::OutOfMemory {
            return;
        }
        // Since the repairs, a wait that is refused leaves the calculation in an unknown state, whatever the reason.
        let fault = trouble != Trouble::OutOfMemory || REPAIRED && waits && refused;
        // The commit before the repairs passes over what happens while it clears up (T1 to T3, T6).
        let given_up = work.is_some_and(|w| w.given_up);
        if REPAIRED || now.any_try_began && !frees && !given_up {
            now.lost.insert(d);
        }
        let t = now.troubled.entry(d).or_default();
        if fault {
            t.faults.insert(trouble);
            self.should_be.insert(d);
        } else if !old {
            t.no_memory = true;
        }
        if !old && !frees && !now.this_try_failed {
            now.this_try_failed = true;
            now.tries_failed += 1;
        }
    }

    /// The run of a command is over, and the checks of a run are asked.
    fn run_is_over(&mut self, now: &Now, ending: &Ending) {
        let n = now.number;
        let failed = *ending != Ending::Ok;
        // k3
        let (Command::Run { devices } | Command::Task { devices, .. }) = &now.command else {
            return;
        };
        let healthy = devices
            .iter()
            .any(|d| !now.before.contains(d) && !now.troubled.contains_key(d));
        let within = now.tries_failed <= self.scenario.recoveries && healthy;
        let done = now.this_try_began && !now.this_try_failed;
        if (failed || !now.troubled.is_empty()) && (within || done) {
            self.sees(3);
            if failed {
                let why = if within {
                    "another device had no fault"
                } else {
                    "its work was done"
                };
                self.wrong(3, n, format!("command {n} failed although {why}"));
            }
        }
        if failed {
            if let Some(x) = &mut self.did_not_run {
                *x += 1;
            }
            return;
        }
        if let Some(x) = &mut self.ran {
            *x += 1;
        }
        // k1
        self.sees(1);
        if now
            .outputs
            .iter()
            .filter(|(k, _)| self.right.contains_key(*k))
            .ne(self.right)
        {
            let message = format!("command {n} did not return what an undisturbed run returns");
            self.wrong(1, format!("command {n}"), message);
        }
    }

    /// k9 for a run that succeeded, whose report is known.
    fn report_is_right(&mut self, now: &Now) {
        let n = now.number;
        for (d, t) in &now.troubled {
            if now.before.contains(d) {
                continue;
            }
            self.sees(9);
            let event = now.events.iter().find(|e| e.0 == *d);
            let fault = !t.faults.is_empty();
            let why = match event {
                None => "is not in the report",
                Some((_, _, false, _)) if fault => "is in the report as only not used further",
                Some((_, named, _, _)) if REPAIRED && fault && !t.faults.contains(named) => {
                    "is in the report with another fault"
                }
                Some((_, named, sticky, _))
                    if REPAIRED && !fault && (*sticky || *named != Trouble::OutOfMemory) =>
                {
                    "is in the report with a device fault that it did not have"
                }
                Some(_) => continue,
            };
            let had = if fault {
                "had a device fault"
            } else {
                "was out of memory"
            };
            self.wrong(
                9,
                format!("{n} {d}"),
                format!("command {n}: d{d} {had} and {why}"),
            );
        }
        for e in &now.events {
            if !now.troubled.contains_key(&e.0) {
                let message = format!("command {n}: d{} is in the report and had no fault", e.0);
                self.wrong(9, format!("{n} {}", e.0), message);
            }
        }
    }

    /// k5 and k6, when a run or a restore says which devices are in quarantine.
    fn settles(&mut self, now: &Now, told: &[usize]) {
        let n = now.number;
        let told: BTreeSet<usize> = told.iter().copied().collect();
        self.sees(5);
        let differ: Vec<usize> = told
            .symmetric_difference(&self.should_be)
            .copied()
            .collect();
        for d in differ {
            let why = match told.contains(&d) {
                true => "is in quarantine and had no device fault",
                false => "had a device fault and is not in quarantine",
            };
            self.wrong(5, format!("{n} {d}"), format!("command {n}: d{d} {why}"));
        }
        // Said once: from here on the answer counts.
        self.should_be = told.clone();
        self.quarantined = told;
        let is_run = !matches!(now.command, Command::Restore { .. });
        if is_run && now.plans == 0 {
            // Refused before it began: it clears nothing up.
            return;
        }
        self.sees(6);
        let kept: Vec<(Of, usize)> = self.taken.iter().map(|(b, n)| (*b, *n)).collect();
        for ((d, b), from) in kept {
            let busy = self.outstanding.keys().any(|(x, _)| *x == d);
            if !busy && !now.refused.contains(&(d, from != n)) {
                let message = format!(
                    "b{b} of d{d}, taken by command {from}, is not freed after command {n}, and nothing uses it"
                );
                self.wrong(6, format!("{d} {b}"), message);
            }
        }
    }

    /// k8 and k10, when a task is over.
    fn task_is_over(&mut self, now: &Now, end: TaskEnd, ran: Option<bool>) {
        let n = now.number;
        if matches!(end, TaskEnd::Killed(step) if step == Step::ORDER[0]) {
            // It has done nothing.
            return;
        }
        let outputs: BTreeMap<&String, &Values> = match self.calls_seen {
            true => {
                let known = |k: &&String| self.right.contains_key(*k);
                now.outputs.iter().filter(|(k, _)| known(k)).collect()
            }
            // Nobody saw them, so they are taken for right.
            false => self.right.iter().collect(),
        };
        self.sees(8);
        if let TaskEnd::Exit(code) = end {
            self.sees(10);
            let whole = !REPAIRED || outputs.values().all(|v| finite(v));
            if code == 0 && !(ran == Some(true) && whole) {
                let message =
                    format!("task {n} ended with 0, and its run did not give all outputs");
                self.wrong(10, n, message);
            }
        }
        let ok = now
            .result
            .as_ref()
            .and_then(|(of, v)| Some((*of, v.as_ref()?)));
        let stale_report = now.report.is_some_and(|(of, _)| of != n);
        let early = match end {
            TaskEnd::Exit(_) => false,
            TaskEnd::Killed(step) => {
                let place = |s: Step| Step::ORDER.iter().position(|x| *x == s);
                place(Step::ClearReport).is_none_or(|cleared| place(step) <= Some(cleared))
            }
        };
        let why = match (ok, end) {
            (Some((of, _)), _) if of != n => {
                format!("result.json says ok and belongs to task {of}")
            }
            (Some((_, v)), _)
                if ran != Some(true) || !v.iter().eq(outputs.iter().map(|(k, v)| (*k, *v))) =>
            {
                "result.json says ok and does not hold what the run returned".into()
            }
            (Some(_), TaskEnd::Exit(code)) if code != 0 => {
                format!("it ended with {code}, and result.json says ok")
            }
            (None, TaskEnd::Exit(0)) => "it ended with 0, and result.json does not say ok".into(),
            _ if stale_report && !early => "the report.txt of an earlier task is there".into(),
            _ => return,
        };
        self.wrong(8, n, format!("task {n} is over: {why}"));
    }

    /// The present command is over with all its lines.
    fn is_over(&mut self) {
        let Some(now) = self.now.take() else {
            return;
        };
        self.plans_after_a_fault += now.plans.saturating_sub(1);
        let Command::Task { .. } = now.command else {
            return;
        };
        let Some(end) = now.end else {
            self.outcome.push(format!("{}:running", now.number));
            return;
        };
        self.outcome.push(match end {
            TaskEnd::Exit(code) => format!("{}:{code}", now.number),
            TaskEnd::Killed(_) => format!("{}:killed", now.number),
        });
        let mut ran = None;
        if self.calls_seen {
            // A task that was killed says nothing about its run. If every output was read and nothing had failed since the
            // last plan, the run had succeeded.
            let all_read = self.right.keys().all(|k| now.outputs.contains_key(k));
            let inferred = match all_read && now.this_try_began && !now.this_try_failed {
                true => Some(Ending::Ok),
                false => None,
            };
            if let Some(ending) = now.ending.clone().or(inferred) {
                if now.ending.is_none() {
                    self.run_is_over(&now, &ending);
                }
                ran = Some(ending == Ending::Ok);
            }
            if now.plans > 0 && now.ending.is_none() {
                // The run ended, or was ended, and nobody could say how: which devices were in quarantine, what was in
                // its report, and, if it did not deliver, why.
                let mut hidden = vec![5, 6, 9];
                if ran.is_none() {
                    hidden.extend([1, 3]);
                    (self.ran, self.did_not_run) = (None, None);
                }
                for k in hidden {
                    self.hidden[k - 1] = true;
                }
            }
        } else {
            // From its files, as far as they are its own.
            let own = |of: usize| of == now.number;
            let ok = now
                .result
                .as_ref()
                .filter(|r| own(r.0))
                .and_then(|r| r.1.as_ref());
            if let Some((_, failed)) = now.report.filter(|r| own(r.0)) {
                ran = Some(!failed);
            } else if ok.is_some() {
                ran = Some(true);
            } else if matches!(now.command, Command::Task { ready: false, .. }) {
                ran = Some(false);
            }
            if let Some(ok) = ok {
                self.sees(1);
                // JSON has no infinity: a null stands for one.
                let same = |(a, b): (&Option<u32>, &Option<u32>)| {
                    a == b || a.is_none() && b.is_some_and(|b| !f32::from_bits(b).is_finite())
                };
                let equal = ok.len() == self.right.len()
                    && ok.iter().zip(self.right).all(|((k, v), (l, w))| {
                        k == l && v.len() == w.len() && v.iter().zip(w).all(same)
                    });
                if !equal {
                    let message = format!(
                        "task {} did not write what an undisturbed run returns",
                        now.number
                    );
                    self.wrong(1, now.number, message);
                }
            }
            let started = !matches!(now.command, Command::Task { ready: false, .. });
            match ran {
                Some(true) => self.ran = self.ran.map(|n| n + 1),
                Some(false) if started => self.did_not_run = self.did_not_run.map(|n| n + 1),
                Some(false) => {}
                None => (self.ran, self.did_not_run) = (None, None),
            }
        }
        self.task_is_over(&now, end, ran);
    }
}

pub fn judge(
    scenario: &Scenario,
    right: &BTreeMap<String, Values>,
    log: &[Line],
    calls_seen: bool,
    struck: usize,
) -> Judged {
    let mut j = Judge {
        scenario,
        right,
        calls_seen,
        seen: [false; 10],
        failed: [false; 10],
        hidden: [false; 10],
        said: BTreeSet::new(),
        violations: Vec::new(),
        line: 0,
        troubled: Vec::new(),
        outstanding: BTreeMap::new(),
        late: BTreeSet::new(),
        taken: BTreeMap::new(),
        holds: BTreeMap::new(),
        should_be: BTreeSet::new(),
        quarantined: BTreeSet::new(),
        now: None,
        outcome: Vec::new(),
        files: Vec::new(),
        calls: 0,
        ran: Some(0),
        did_not_run: Some(0),
        plans_after_a_fault: 0,
    };
    let mut over = 0;
    for (i, line) in log.iter().enumerate() {
        j.line = i + 1;
        if let Line::Command(n, command) = line {
            j.begins(*n, command);
            continue;
        }
        let Some(mut now) = j.now.take() else {
            continue;
        };
        let n = now.number;
        match line {
            Line::Plan => {
                j.troubled.push(now.lost.clone());
                now.plans += 1;
                now.this_try_failed = false;
                now.this_try_began = false;
                // The first plan of a run without a fault says nothing about k7.
                if now.plans > 1 || !now.before.is_empty() {
                    j.sees(7);
                }
            }
            Line::Called(d, call, answer) => j.called(&mut now, *d, call, answer),
            Line::Output(name, v) => {
                now.outputs.insert(name.clone(), v.clone());
            }
            Line::Event {
                device,
                fault,
                sticky,
                again,
            } => now.events.push((*device, fault.0, *sticky, again.clone())),
            Line::Ended(ending, told) => {
                j.run_is_over(&now, ending);
                if *ending == Ending::Ok {
                    j.report_is_right(&now);
                }
                j.settles(&now, told);
                now.ending = Some(ending.clone());
                if matches!(now.command, Command::Run { .. }) {
                    over += 1;
                    j.outcome.push(format!(
                        "{n}:{}/{}",
                        run_words(&now, ending),
                        crate::log::devices(told)
                    ));
                }
            }
            Line::Restored(fault, told) => {
                over += 1;
                let Command::Restore { device } = now.command else {
                    continue;
                };
                // k9 for a restore, which answers for its own device.
                let own = now.troubled.get(&device).map(|t| &t.faults);
                let had = own.filter(|f| !f.is_empty());
                if had.is_some() || fault.is_some() {
                    j.sees(9);
                }
                let why = match (had, fault) {
                    (Some(_), None) => Some("failed again, and the restore said ok"),
                    (None, Some(_)) => Some("had no fault, and the restore named one"),
                    (Some(had), Some((t, _))) if !had.contains(t) => {
                        Some("failed again, and the restore named another fault")
                    }
                    _ => None,
                };
                if let Some(why) = why {
                    j.wrong(9, n, format!("command {n}: d{device} {why}"));
                }
                j.settles(&now, told);
                let word = fault.map_or("none".into(), |f| f.0.to_string());
                j.outcome
                    .push(format!("{n}:restored/{word}/{}", crate::log::devices(told)));
            }
            Line::Exit(code) => {
                over += 1;
                now.end = Some(TaskEnd::Exit(*code));
            }
            Line::Killed(step) => {
                over += 1;
                now.end = Some(TaskEnd::Killed(*step));
            }
            Line::FoundResult(of, outputs) => {
                let word = if outputs.is_some() { "ok" } else { "failed" };
                j.files.push(format!("result.json:{of}:{word}"));
                now.result = Some((*of, outputs.clone().map(|o| o.into_iter().collect())));
            }
            Line::FoundReport(of, failed) => {
                j.files.push("report.txt".into());
                now.report = Some((*of, *failed));
            }
            Line::FoundTemporary(name) => j.files.push(name.clone()),
            _ => {}
        }
        j.now = Some(now);
    }
    j.is_over();
    j.outcome.append(&mut j.files.clone());
    let calls_needed = [2, 3, 4, 5, 6, 7, 9];
    let status = |k: usize| {
        if j.failed[k - 1] {
            Status::Fail
        } else if j.hidden[k - 1] {
            Status::NotObservable
        } else if !calls_seen && (calls_needed.contains(&k) || k == 1 && !j.seen[0]) {
            // Of k1 a task's files show only what they hold.
            Status::NotObservable
        } else if j.seen[k - 1] {
            Status::Pass
        } else {
            Status::NotExercised
        }
    };
    let mut counts = vec![("commands_not_over", (scenario.workload.len() - over) as u64)];
    counts.extend(j.ran.map(|n| ("runs_that_succeeded", n)));
    counts.extend(j.did_not_run.map(|n| ("runs_that_failed", n)));
    if calls_seen {
        counts.push(("plans_after_a_fault", j.plans_after_a_fault));
        counts.push(("device_calls", j.calls));
        counts.push(("buffers_taken_at_the_end", j.taken.len() as u64));
    }
    counts.push(("faults_in_the_file", scenario.faults.len() as u64));
    counts.push(("faults_that_struck", struck as u64));
    Judged {
        outcome: j.outcome.join(" "),
        checks: std::array::from_fn(|i| status(i + 1)),
        violations: j.violations,
        troubled: j.troubled,
        counts,
    }
}

/// `ok/d0:device-error:quarantined:c&d`, or why the run failed.
fn run_words(now: &Now, ending: &Ending) -> String {
    match ending {
        Ending::Ok => {
            let mut events: Vec<String> = now
                .events
                .iter()
                .map(|(d, t, sticky, again)| {
                    let sticky = if *sticky { "quarantined" } else { "excluded" };
                    let again = match again.is_empty() {
                        true => "none".into(),
                        false => again.join("&"),
                    };
                    format!("d{d}:{t}:{sticky}:{again}")
                })
                .collect();
            events.sort();
            let events = match events.is_empty() {
                true => "none".into(),
                false => events.join("+"),
            };
            format!("ok/{events}")
        }
        Ending::TooManyRecoveries((t, _)) => format!("failed:too-many-recoveries:{t}"),
        Ending::NoDevice(None) => "failed:no-device".into(),
        Ending::NoDevice(Some((t, _))) => format!("failed:no-device:{t}"),
        Ending::Other(_) => "failed:other".into(),
    }
}
