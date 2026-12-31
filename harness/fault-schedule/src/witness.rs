//! Says whether the faults of a run landed where the scenario names them. It counts again, from the log alone, with code of
//! its own: every call has to have the answer that this count expects, also those that no fault names. From the first line
//! that has not, the run says nothing about Constellation.
//!
//! What it shares with the placer is the reader of the scenario (`scenario.rs`) and the table that says which use of a file
//! begins which step (`trace::step`). The self-check has a second reader of its own for the first.

use crate::log::{Answer, Call, Ending, Line, Named};
use crate::scenario::{Command, Kind, Scenario, Step, Trouble, What};
use crate::trace::step;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub struct Witness {
    /// Why the run says nothing; empty if it does.
    pub reasons: Vec<String>,
    /// The line from which on it says nothing, from 1.
    pub from: usize,
    /// The line of each plan, and the devices that the run goes on without.
    pub lost: Vec<(usize, BTreeSet<usize>)>,
    /// The faults that struck, from 1.
    pub struck: BTreeSet<usize>,
}

struct Entry {
    ticket: u64,
    fails: Option<Named>,
    /// The fault that keeps it, and the waits that it keeps it for.
    kept: Option<(usize, Option<i64>)>,
}

struct Count<'a> {
    scenario: &'a Scenario,
    /// The tick of the present command.
    now: i64,
    /// How often what each fault names has happened.
    happened: Vec<i64>,
    queues: BTreeMap<usize, VecDeque<Entry>>,
    over: BTreeMap<(usize, u64), Option<Named>>,
    struck: BTreeSet<usize>,
    given_up: BTreeSet<(usize, u64)>,
    /// The memory that the present command took.
    own: BTreeSet<(usize, u64)>,
    /// The devices that the present command may use, those that are out of it, and those that were when it was planned.
    allowed: Vec<usize>,
    lost: BTreeSet<usize>,
    planned_without: BTreeSet<usize>,
    began: bool,
    /// The place of the last operation of the present plan.
    last: Option<usize>,
    quarantined: Vec<usize>,
}

impl Count<'_> {
    /// Something happens that faults may name. The one that comes first in the file strikes.
    fn happens(&mut self, named: impl Fn(&What) -> bool) -> Option<usize> {
        let faults = &self.scenario.faults;
        let counted: Vec<usize> = (0..faults.len())
            .filter(|i| faults[*i].at <= self.now && named(&faults[*i].what))
            .collect();
        let first = counted.iter().copied().find(|i| {
            let f = &faults[*i];
            let past = self.happened[*i] - f.number;
            past >= 0 && f.times.is_none_or(|t| past < t)
        });
        for i in counted {
            self.happened[i] += 1;
        }
        first.map(|i| i + 1)
    }

    fn at_call(&mut self, d: usize, kind: Kind) -> Option<Named> {
        let number = self.happens(
            |w| matches!(w, What::Device { device, call, .. } if *device == d && *call == kind),
        )?;
        self.struck.insert(number);
        match self.scenario.faults[number - 1].what {
            What::Device { trouble, .. } => Some((trouble, number)),
            _ => None,
        }
    }

    /// The answer that a call has to have.
    fn expected(&mut self, d: usize, call: &Call) -> Result<Answer, String> {
        let Some(kind) = call.kind() else {
            return Ok(Answer::Ok);
        };
        if let Some(fault) = self.at_call(d, kind) {
            return Ok(Answer::Refused(fault));
        }
        match call {
            Call::Submit {
                ticket: Some(ticket),
                ..
            } => {
                let fails = self.at_call(d, Kind::Work);
                let hangs =
                    self.happens(|w| matches!(w, What::Hang { device, .. } if *device == d));
                let kept = hangs.map(|n| match self.scenario.faults[n - 1].what {
                    What::Hang { waits, .. } => (n, waits),
                    _ => (n, None),
                });
                let ticket = *ticket;
                self.queues.entry(d).or_default().push_back(Entry {
                    ticket,
                    fails,
                    kept,
                });
            }
            Call::Wait(ticket) => {
                let queue = self.queues.entry(d).or_default();
                while queue.iter().any(|e| e.ticket == *ticket) {
                    let first = queue.front_mut().expect("it is in the queue");
                    if let Some((number, waits)) = first.kept {
                        first.kept = waits
                            .map(|n| n - 1)
                            .filter(|n| *n > 0)
                            .map(|n| (number, Some(n)));
                        if waits.is_none() {
                            first.kept = Some((number, None));
                        }
                        self.struck.insert(number);
                        return Ok(Answer::Refused((Trouble::Timeout, number)));
                    }
                    self.over.insert((d, first.ticket), first.fails);
                    queue.pop_front();
                }
                return match self.over.remove(&(d, *ticket)) {
                    None => Err("nobody submitted it, or it was waited for already".into()),
                    Some(None) => Ok(Answer::Ok),
                    Some(Some(fault)) => Ok(Answer::Failed(fault)),
                };
            }
            _ => {}
        }
        Ok(Answer::Ok)
    }

    /// Which devices the run goes on without, for the place of its operations.
    fn loses(&mut self, d: usize, call: &Call, answer: &Answer) {
        let (trouble, came_back) = match answer {
            Answer::Refused((t, _)) => (*t, false),
            Answer::Failed((t, _)) => (*t, true),
            _ => return,
        };
        let old = matches!(call, Call::Wait(t) if self.given_up.contains(&(d, *t)));
        let frees = matches!(call, Call::Free(_));
        let ignored = match cfg!(feature = "repaired") {
            // Late work, whether it is back or not, and old memory that is not freed for lack of memory say nothing new.
            true => {
                let nothing_new = came_back || trouble == Trouble::Timeout;
                let old_memory = matches!(call, Call::Free(b) if !self.own.contains(&(d, *b)));
                old && nothing_new || old_memory && trouble == Trouble::OutOfMemory
            }
            // Before the repairs, nothing that went wrong while things were cleared up counted.
            false => old || frees || !self.began,
        };
        if !ignored {
            self.lost.insert(d);
        }
    }

    /// Where an operation has to be, and in which order.
    fn placed(&mut self, d: usize, makes: &str) -> Result<(), String> {
        let place = self
            .scenario
            .operations
            .iter()
            .position(|o| o.makes == makes);
        let i = place.ok_or("the graph has no such operation")?;
        let usable = |x: &&usize| {
            self.allowed.contains(x)
                && !self.quarantined.contains(x)
                && !self.planned_without.contains(x)
        };
        let wanted = self.scenario.operations[i].on.iter().find(usable);
        if wanted != Some(&d) {
            return Err(match wanted {
                Some(w) => format!("the scenario puts {makes} on d{w}"),
                None => format!("the scenario has no device left for {makes}"),
            });
        }
        if self.last.is_some_and(|last| last >= i) {
            return Err(format!("{makes} is out of the scenario's order"));
        }
        self.last = Some(i);
        Ok(())
    }
}

/// Whether every step before this one has begun.
fn before(step: Step, begun: &BTreeSet<Step>) -> bool {
    let mut earlier = Step::ORDER.iter().take_while(|s| **s != step);
    earlier.all(|s| begun.contains(s))
}

pub fn witness(scenario: &Scenario, log: &[Line]) -> Witness {
    let mut reasons = Vec::new();
    let mut count = Count {
        scenario,
        now: 0,
        happened: vec![0; scenario.faults.len()],
        queues: BTreeMap::new(),
        over: BTreeMap::new(),
        struck: BTreeSet::new(),
        given_up: BTreeSet::new(),
        own: BTreeSet::new(),
        allowed: Vec::new(),
        lost: BTreeSet::new(),
        planned_without: BTreeSet::new(),
        began: false,
        last: None,
        quarantined: Vec::new(),
    };
    let mut commands = 0;
    // The end that each command needs before the next one.
    let mut ended = true;
    // The steps of the present task that have begun, and the one before which it was killed.
    let mut steps: BTreeSet<Step> = BTreeSet::new();
    let mut gone = false;
    // The file whose write has to find the disk full.
    let mut full = false;
    let mut from = 0;
    let mut lost = Vec::new();
    for (i, line) in log.iter().enumerate() {
        let mut wrong = |why: String| {
            if reasons.is_empty() {
                // What the executor asked for with a call does not depend on the answer, so the call itself still counts.
                from = i + 1 + usize::from(matches!(line, Line::Called(..)));
            }
            reasons.push(format!("line {}, \"{line}\": {why}", i + 1));
        };
        // A step begins: is it the one that the task is killed before?
        let begins = match line {
            Line::File(what, name, _) => step(what, name).filter(|s| steps.insert(*s)),
            // Only a task that came through all steps comes to the last one.
            Line::Exit(_) if scenario.has_tasks() && before(Step::Exit, &steps) => Some(Step::Exit),
            Line::Killed(step) => Some(*step),
            _ => None,
        };
        if let Some(step) = begins {
            if !before(step, &steps) {
                wrong(format!("{step} begins, and a step before it did not"));
            }
            let fault = count.happens(|w| matches!(w, What::Kill { before } if *before == step));
            count.struck.extend(fault);
            match (fault, line) {
                (Some(_), Line::Killed(_)) | (None, Line::File(..) | Line::Exit(_)) => {}
                (Some(n), _) => wrong(format!("fault {n} kills the task before {step}")),
                (None, _) => wrong(format!("no fault kills the task before {step}")),
            }
            if matches!(step, Step::WriteResult | Step::WriteReport) && fault.is_none() {
                let result = step == Step::WriteResult;
                let fault =
                    count.happens(|w| matches!(w, What::Full { result: r } if *r == result));
                count.struck.extend(fault);
                full = fault.is_some();
            }
        }
        if gone && matches!(line, Line::File(..) | Line::Called(..) | Line::Exit(_)) {
            wrong("the task was killed before".into());
        }
        if full && begins.is_some_and(|s| !matches!(s, Step::WriteResult | Step::WriteReport)) {
            wrong("the disk was to be full for a write, and none was seen".into());
            full = false;
        }
        match line {
            Line::Command(n, command) => {
                if !ended {
                    wrong("the command before it has no end".into());
                }
                let work = scenario.workload.get(commands);
                commands += 1;
                if *n != commands || work.map(|w| &w.command) != Some(command) {
                    wrong(format!("this is not command {commands} of the scenario"));
                }
                count.now = work.map_or(count.now, |w| w.at);
                count.lost.clear();
                count.planned_without.clear();
                count.began = false;
                count.own.clear();
                count.last = None;
                ended = false;
                gone = false;
                steps.clear();
                match command {
                    Command::Run { devices } => count.allowed = devices.clone(),
                    Command::Restore { .. } => count.allowed.clear(),
                    Command::Task { devices, .. } => {
                        // A new process: nothing is left of the one before, only the counts.
                        count.allowed = devices.clone();
                        count.queues.clear();
                        count.over.clear();
                        count.given_up.clear();
                        count.quarantined.clear();
                    }
                }
            }
            Line::Plan => {
                lost.push((i + 1, count.lost.clone()));
                count.planned_without = count.lost.clone();
                count.last = None;
            }
            Line::Called(d, call, answer) => {
                match count.expected(*d, call) {
                    Ok(expected) if expected == *answer => {}
                    Ok(expected) => wrong(format!("the scenario expects: {expected}")),
                    Err(why) => wrong(why),
                }
                if let Call::Submit { makes, .. } = call
                    && let Err(why) = count.placed(*d, makes)
                {
                    wrong(why);
                }
                // A run begins with reservations; everything before them clears up.
                count.began |= matches!(call, Call::Reserve(_));
                if let (Call::Reserve(Some(b)), Answer::Ok) = (call, answer) {
                    count.own.insert((*d, *b));
                }
                count.loses(*d, call, answer);
                if let Call::Abandon(t) = call {
                    count.given_up.insert((*d, *t));
                }
            }
            Line::File(what, _, how) if what == "write" => {
                let was = std::mem::take(&mut full);
                if was != (how == "full") {
                    let expected = if was {
                        "a full disk"
                    } else {
                        "room on the disk"
                    };
                    wrong(format!("the scenario expects {expected}"));
                }
            }
            Line::Event { fault, .. } => {
                if !count.struck.contains(&fault.1) {
                    wrong("no placed fault that struck is named".into());
                }
            }
            Line::Ended(ending, quarantined) => {
                let fault = match ending {
                    Ending::TooManyRecoveries(fault) => Some(fault),
                    Ending::NoDevice(fault) => fault.as_ref(),
                    Ending::Ok | Ending::Other(_) => None,
                };
                if fault.is_some_and(|f| !count.struck.contains(&f.1)) {
                    wrong("no placed fault that struck is named".into());
                }
                count.quarantined = quarantined.clone();
                ended |= !scenario.has_tasks();
            }
            Line::Restored(fault, quarantined) => {
                if fault.is_some_and(|f| !count.struck.contains(&f.1)) {
                    wrong("no placed fault that struck is named".into());
                }
                count.quarantined = quarantined.clone();
                ended = true;
            }
            Line::Killed(_) => {
                ended = true;
                gone = true;
            }
            Line::Exit(code) => {
                ended = true;
                if !steps.contains(&Step::Prepare) {
                    wrong("the task never began".into());
                }
                if !matches!(code, 0 | 1) {
                    // Whether Constellation or this harness broke down, nobody can say. What the task left still counts.
                    let first = reasons.is_empty();
                    reasons.push(format!("line {}: no task ends with {code}", i + 1));
                    if first {
                        let next = log[i..].iter().position(|l| matches!(l, Line::Command(..)));
                        from = next.map_or(log.len(), |n| i + n + 1) + 1;
                    }
                }
            }
            Line::Broken(_) => wrong("the process did not end the way it should".into()),
            _ => {}
        }
    }
    if reasons.is_empty() {
        from = log.len() + 1;
    }
    if !ended || commands != scenario.workload.len() {
        reasons.push(format!(
            "{commands} of {} commands are in the log, the last one {}",
            scenario.workload.len(),
            if ended {
                "with its end"
            } else {
                "without its end"
            }
        ));
    }
    Witness {
        from,
        lost,
        reasons,
        struck: count.struck,
    }
}
