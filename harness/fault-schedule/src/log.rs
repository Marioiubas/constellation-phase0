//! The log of a run: one line for each command, each call to a device with its answer, each use of a file and each end.
//! It is written while things happen, so it survives a process that is killed. The witness and the checks read nothing
//! else.

use crate::scenario::{Command, Kind, Result, Step, Trouble};
use std::fmt;

/// A fault as somebody told it: what kind, and which fault of the scenario (from 1) it says it is. 0 is a fault that
/// nobody placed.
pub type Named = (Trouble, usize);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Call {
    Reserve(Option<u64>),
    CopyIn(u64),
    Submit {
        ticket: Option<u64>,
        makes: String,
        inputs: Vec<u64>,
        output: u64,
    },
    Wait(u64),
    /// With what was read, if it was.
    CopyOut(u64, Vec<u32>),
    Free(u64),
    Abandon(u64),
    Synchronize,
}

impl Call {
    pub fn kind(&self) -> Option<Kind> {
        Some(match self {
            Call::Reserve(_) => Kind::Reserve,
            Call::CopyIn(_) => Kind::CopyIn,
            Call::Submit { .. } => Kind::Submit,
            Call::Wait(_) => Kind::Wait,
            Call::CopyOut(..) => Kind::CopyOut,
            Call::Free(_) => Kind::Free,
            Call::Abandon(_) | Call::Synchronize => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer {
    Ok,
    /// The call itself failed.
    Refused(Named),
    /// The wait found that the calculation is over and had failed.
    Failed(Named),
    /// An error that is no fault of a device, such as a buffer that does not exist.
    Wrong(String),
}

/// How a run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ending {
    Ok,
    TooManyRecoveries(Named),
    NoDevice(Option<Named>),
    Other(String),
}

/// A value of an output, as bits; `None` for a `null` in `result.json`.
pub type Values = Vec<Option<u32>>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Line {
    Command(usize, Command),
    /// The scheduler asks what things cost, for the first time since the last call to a device.
    Plan,
    Called(usize, Call, Answer),
    /// An output of a run that succeeded.
    Output(String, Values),
    /// A line of the report of a run that succeeded.
    Event {
        device: usize,
        fault: Named,
        sticky: bool,
        again: Vec<String>,
    },
    Ended(Ending, Vec<usize>),
    Restored(Option<Named>, Vec<usize>),
    /// A task's use of a file, and how it ended: `ok`, `absent`, `full`, or an error's number.
    File(String, String, String),
    Killed(Step),
    Exit(i32),
    /// What the task said last on its standard error.
    Said(String),
    /// The files that are there when a task is over. Of `result.json` the task that wrote it and its outputs, if it says
    /// ok; of `report.txt` the task that wrote it and whether it tells of a failure.
    FoundResult(usize, Option<Vec<(String, Values)>>),
    FoundReport(usize, bool),
    FoundTemporary(String),
    /// The process did not end in time or ended in a way that no task and no fault explains.
    Broken(String),
}

struct List<'a, T>(&'a [T], &'a str, &'a str);

impl<T: fmt::Display> fmt::Display for List<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_empty() {
            return f.write_str("none");
        }
        for (i, x) in self.0.iter().enumerate() {
            write!(f, "{}{}{x}", if i > 0 { self.1 } else { "" }, self.2)?;
        }
        Ok(())
    }
}

/// `d0+d1`, or `none`.
pub fn devices(list: &[usize]) -> String {
    List(list, "+", "d").to_string()
}

fn named((trouble, number): &Named) -> String {
    format!("{trouble}:{number}")
}

fn values(v: &[Option<u32>]) -> String {
    let words: Vec<String> = v
        .iter()
        .map(|x| x.map_or("null".into(), |x| format!("{x:08x}")))
        .collect();
    List(&words, ",", "").to_string()
}

fn or_none<T: fmt::Display>(prefix: &str, x: &Option<T>) -> String {
    x.as_ref().map_or("none".into(), |x| format!("{prefix}{x}"))
}

impl fmt::Display for Answer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Answer::Ok => f.write_str("ok"),
            Answer::Refused(n) => write!(f, "refused {}", named(n)),
            Answer::Failed(n) => write!(f, "failed {}", named(n)),
            Answer::Wrong(text) => write!(f, "wrong {text}"),
        }
    }
}

impl fmt::Display for Line {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Line::Command(n, Command::Run { devices: d }) => {
                write!(f, "command {n} run {}", devices(d))
            }
            Line::Command(n, Command::Restore { device }) => {
                write!(f, "command {n} restore d{device}")
            }
            Line::Command(n, Command::Task { devices: d, ready }) => {
                let ready = if *ready { "ready" } else { "unready" };
                write!(f, "command {n} task {} {ready}", devices(d))
            }
            Line::Plan => f.write_str("plan"),
            Line::Called(d, call, answer) => {
                write!(f, "call d{d} ")?;
                match call {
                    Call::Reserve(b) => write!(f, "reserve {}", or_none("b", b))?,
                    Call::CopyIn(b) => write!(f, "copy-in b{b}")?,
                    Call::Submit {
                        ticket,
                        makes,
                        inputs,
                        output,
                    } => write!(
                        f,
                        "submit {} {makes} {} b{output}",
                        or_none("t", ticket),
                        List(inputs, "+", "b")
                    )?,
                    Call::Wait(t) => write!(f, "wait t{t}")?,
                    Call::CopyOut(b, bits) => {
                        let bits: Values = bits.iter().copied().map(Some).collect();
                        write!(f, "copy-out b{b} {}", values(&bits))?
                    }
                    Call::Free(b) => write!(f, "free b{b}")?,
                    Call::Abandon(t) => write!(f, "abandon t{t}")?,
                    Call::Synchronize => write!(f, "synchronize")?,
                }
                write!(f, " {answer}")
            }
            Line::Output(name, v) => write!(f, "output {name} {}", values(v)),
            Line::Event {
                device,
                fault,
                sticky,
                again,
            } => {
                let sticky = if *sticky { "quarantined" } else { "excluded" };
                let again = List(again, "&", "");
                write!(f, "event d{device} {} {sticky} {again}", named(fault))
            }
            Line::Ended(ending, q) => {
                let q = devices(q);
                match ending {
                    Ending::Ok => write!(f, "ended {q} ok"),
                    Ending::TooManyRecoveries(n) => {
                        write!(f, "ended {q} too-many-recoveries {}", named(n))
                    }
                    Ending::NoDevice(n) => {
                        write!(
                            f,
                            "ended {q} no-device {}",
                            or_none("", &n.as_ref().map(named))
                        )
                    }
                    Ending::Other(text) => write!(f, "ended {q} other {text}"),
                }
            }
            Line::Restored(fault, q) => {
                let fault = or_none("", &fault.as_ref().map(named));
                write!(f, "restored {} {fault}", devices(q))
            }
            Line::File(what, name, how) => write!(f, "file {what} {name} {how}"),
            Line::Killed(step) => write!(f, "killed {step}"),
            Line::Exit(code) => write!(f, "exit {code}"),
            Line::Said(text) => write!(f, "said {text}"),
            Line::FoundResult(n, None) => write!(f, "found result.json {n} failed"),
            Line::FoundResult(n, Some(outputs)) => {
                let outputs: Vec<String> = outputs
                    .iter()
                    .map(|(name, v)| format!("{name}={}", values(v)))
                    .collect();
                write!(f, "found result.json {n} ok {}", List(&outputs, ";", ""))
            }
            Line::FoundReport(n, failed) => {
                let failed = if *failed { "failed" } else { "ran" };
                write!(f, "found report.txt {n} {failed}")
            }
            Line::FoundTemporary(name) => write!(f, "found {name}"),
            Line::Broken(text) => write!(f, "broken {text}"),
        }
    }
}

fn number<T: std::str::FromStr>(word: &str, prefix: &str) -> Option<T> {
    word.strip_prefix(prefix)?.parse().ok()
}

fn list<T>(word: &str, separator: char, one: impl Fn(&str) -> Option<T>) -> Option<Vec<T>> {
    match word {
        "none" => Some(Vec::new()),
        _ => word.split(separator).map(one).collect(),
    }
}

fn read_named(word: &str) -> Option<Named> {
    let (trouble, number) = word.split_once(':')?;
    let trouble = Trouble::ALL
        .into_iter()
        .find(|t| t.to_string() == trouble)?;
    Some((trouble, number.parse().ok()?))
}

fn read_values(word: &str) -> Option<Values> {
    list(word, ',', |x| match x {
        "null" => Some(None),
        _ => u32::from_str_radix(x, 16).ok().map(Some),
    })
}

/// `none` is `Some(None)`.
fn maybe<T>(word: &str, one: impl Fn(&str) -> Option<T>) -> Option<Option<T>> {
    match word {
        "none" => Some(None),
        _ => one(word).map(Some),
    }
}

impl Line {
    pub fn parse(line: &str) -> Result<Line> {
        Line::read(line).ok_or_else(|| format!("this is no line of a log: {line:?}"))
    }

    fn read(line: &str) -> Option<Line> {
        let words: Vec<&str> = line.split(' ').collect();
        // Everything from this word on, for what others said.
        let rest = |n: usize| words[n..].join(" ");
        let device = |w: &str| number::<usize>(w, "d");
        let all = |w: &str| list(w, '+', device);
        Some(match words[..] {
            ["command", n, "run", d] => {
                Line::Command(n.parse().ok()?, Command::Run { devices: all(d)? })
            }
            ["command", n, "restore", d] => {
                Line::Command(n.parse().ok()?, Command::Restore { device: device(d)? })
            }
            ["command", n, "task", d, ready] => Line::Command(
                n.parse().ok()?,
                Command::Task {
                    devices: all(d)?,
                    ready: match ready {
                        "ready" => true,
                        "unready" => false,
                        _ => return None,
                    },
                },
            ),
            ["plan"] => Line::Plan,
            ["call", d, ref rest @ ..] => {
                let buffer = |w: &str| number::<u64>(w, "b");
                let ticket = |w: &str| number::<u64>(w, "t");
                let (call, used) = match *rest {
                    ["reserve", b, ..] => (Call::Reserve(maybe(b, buffer)?), 2),
                    ["copy-in", b, ..] => (Call::CopyIn(buffer(b)?), 2),
                    ["submit", t, makes, inputs, output, ..] => (
                        Call::Submit {
                            ticket: maybe(t, ticket)?,
                            makes: makes.into(),
                            inputs: list(inputs, '+', buffer)?,
                            output: buffer(output)?,
                        },
                        5,
                    ),
                    ["wait", t, ..] => (Call::Wait(ticket(t)?), 2),
                    ["copy-out", b, bits, ..] => {
                        let bits = read_values(bits)?.into_iter().collect::<Option<_>>()?;
                        (Call::CopyOut(buffer(b)?, bits), 3)
                    }
                    ["free", b, ..] => (Call::Free(buffer(b)?), 2),
                    ["abandon", t, ..] => (Call::Abandon(ticket(t)?), 2),
                    ["synchronize", ..] => (Call::Synchronize, 1),
                    _ => return None,
                };
                let answer = match rest[used..] {
                    ["ok"] => Answer::Ok,
                    ["refused", n] => Answer::Refused(read_named(n)?),
                    ["failed", n] => Answer::Failed(read_named(n)?),
                    ["wrong", ref text @ ..] => Answer::Wrong(text.join(" ")),
                    _ => return None,
                };
                Line::Called(device(d)?, call, answer)
            }
            ["output", name, v] => Line::Output(name.into(), read_values(v)?),
            ["event", d, fault, sticky, again] => Line::Event {
                device: device(d)?,
                fault: read_named(fault)?,
                sticky: match sticky {
                    "quarantined" => true,
                    "excluded" => false,
                    _ => return None,
                },
                again: list(again, '&', |w| Some(w.to_string()))?,
            },
            ["ended", q, "ok"] => Line::Ended(Ending::Ok, all(q)?),
            ["ended", q, "too-many-recoveries", n] => {
                Line::Ended(Ending::TooManyRecoveries(read_named(n)?), all(q)?)
            }
            ["ended", q, "no-device", n] => {
                Line::Ended(Ending::NoDevice(maybe(n, read_named)?), all(q)?)
            }
            ["ended", q, "other", ..] => Line::Ended(Ending::Other(rest(3)), all(q)?),
            ["restored", q, n] => Line::Restored(maybe(n, read_named)?, all(q)?),
            ["file", what, name, how] => Line::File(what.into(), name.into(), how.into()),
            ["killed", step] => Line::Killed(*Step::ORDER.iter().find(|s| s.to_string() == step)?),
            ["exit", code] => Line::Exit(code.parse().ok()?),
            ["said", ..] => Line::Said(rest(1)),
            ["found", "result.json", n, "failed"] => Line::FoundResult(n.parse().ok()?, None),
            ["found", "result.json", n, "ok", outputs] => {
                let one = |w: &str| {
                    let (name, v) = w.split_once('=')?;
                    Some((name.to_string(), read_values(v)?))
                };
                Line::FoundResult(n.parse().ok()?, Some(list(outputs, ';', one)?))
            }
            ["found", "report.txt", n, how] => Line::FoundReport(
                n.parse().ok()?,
                match how {
                    "failed" => true,
                    "ran" => false,
                    _ => return None,
                },
            ),
            ["found", name] => Line::FoundTemporary(name.into()),
            ["broken", ..] => Line::Broken(rest(1)),
            _ => return None,
        })
    }
}

pub fn parse(text: &str) -> Result<Vec<Line>> {
    text.lines().map(Line::parse).collect()
}
