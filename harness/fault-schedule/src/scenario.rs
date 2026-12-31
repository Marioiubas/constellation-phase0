//! A scenario file: a graph, the commands that the host gets, and the faults, each at the call that it names. The format
//! is `chronos-scenario/1` for the models `constellation-exec-*`. A key or a value that is not known is refused.

use serde_json::Value;
use std::collections::BTreeSet;
use std::fmt;

pub type Result<T> = std::result::Result<T, String>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Trouble {
    OutOfMemory,
    DeviceError,
    Timeout,
}

impl Trouble {
    pub const ALL: [Trouble; 3] = [Trouble::OutOfMemory, Trouble::DeviceError, Trouble::Timeout];
}

impl fmt::Display for Trouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Trouble::OutOfMemory => "out-of-memory",
            Trouble::DeviceError => "device-error",
            Trouble::Timeout => "timeout",
        })
    }
}

/// A call to a device that a fault can name. `Work` is no call: the device takes the calculation, and it fails later.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Reserve,
    CopyIn,
    Submit,
    Wait,
    CopyOut,
    Free,
    Work,
}

impl Kind {
    pub const ALL: [Kind; 7] = [
        Kind::Reserve,
        Kind::CopyIn,
        Kind::Submit,
        Kind::Wait,
        Kind::CopyOut,
        Kind::Free,
        Kind::Work,
    ];
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Kind::Reserve => "reserve",
            Kind::CopyIn => "copy-in",
            Kind::Submit => "submit",
            Kind::Wait => "wait",
            Kind::CopyOut => "copy-out",
            Kind::Free => "free",
            Kind::Work => "work",
        })
    }
}

/// What a task does, one after the other; a kill comes before one of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Step {
    ClearResult,
    ClearReport,
    Prepare,
    Run,
    WriteReport,
    RenameReport,
    WriteResult,
    RenameResult,
    Exit,
}

impl Step {
    /// In the order of the pinned commit.
    #[cfg(feature = "repaired")]
    pub const ORDER: &'static [Step] = &[
        Step::ClearResult,
        Step::ClearReport,
        Step::Prepare,
        Step::Run,
        Step::WriteReport,
        Step::RenameReport,
        Step::WriteResult,
        Step::RenameResult,
        Step::Exit,
    ];
    #[cfg(not(feature = "repaired"))]
    pub const ORDER: &'static [Step] = &[
        Step::Prepare,
        Step::Run,
        Step::WriteResult,
        Step::RenameResult,
        Step::WriteReport,
        Step::RenameReport,
        Step::Exit,
    ];
}

impl fmt::Display for Step {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Step::ClearResult => "clear-result",
            Step::ClearReport => "clear-report",
            Step::Prepare => "prepare",
            Step::Run => "run",
            Step::WriteReport => "write-report",
            Step::RenameReport => "rename-report",
            Step::WriteResult => "write-result",
            Step::RenameResult => "rename-result",
            Step::Exit => "exit",
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum What {
    /// The device answers this call with an error, or its calculation fails.
    Device {
        device: usize,
        call: Kind,
        trouble: Trouble,
    },
    /// A calculation does not end, or not before so many waits have run out of time.
    Hang { device: usize, waits: Option<i64> },
    /// The disk is full when a task writes `result.json` (true) or `report.txt` (false).
    Full { result: bool },
    /// The task's process is killed right before this step.
    Kill { before: Step },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fault {
    /// It counts from the first command of this tick or later.
    pub at: i64,
    pub what: What,
    /// The first one that it strikes, from 0.
    pub number: i64,
    /// How many it strikes one after the other; without a number all later ones.
    pub times: Option<i64>,
}

impl Fault {
    pub fn strikes(&self, seen: i64) -> bool {
        seen >= self.number && self.times.is_none_or(|t| seen - self.number < t)
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.what {
            What::Device {
                device,
                call,
                trouble,
            } => write!(f, "{trouble} from d{device} at {call}")?,
            What::Hang { device, waits } => {
                write!(f, "a calculation on d{device} hangs")?;
                match waits {
                    None => write!(f, " for ever, at work")?,
                    Some(n) => write!(f, " for {n} waits, at work")?,
                }
            }
            What::Full { result } => {
                let file = if result { "result.json" } else { "report.txt" };
                write!(f, "the disk is full for {file}, at write")?
            }
            What::Kill { before } => write!(f, "the task is killed before {before}, at task")?,
        }
        write!(f, " number {}", self.number)?;
        match self.times {
            None => write!(f, " and all later ones")?,
            Some(1) => {}
            Some(n) => write!(f, " and the next {}", n - 1)?,
        }
        write!(f, ", counted from tick {}", self.at)
    }
}

#[derive(Debug, Clone)]
pub struct Operation {
    pub makes: String,
    pub from: Vec<String>,
    /// Every device, the preferred one first.
    pub on: Vec<usize>,
    pub infinite: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    Run { devices: Vec<usize> },
    Restore { device: usize },
    Task { devices: Vec<usize>, ready: bool },
}

#[derive(Debug, Clone)]
pub struct Work {
    pub at: i64,
    pub command: Command,
}

#[derive(Debug, Clone)]
pub struct Scenario {
    pub name: String,
    pub devices: usize,
    pub recoveries: u32,
    pub operations: Vec<Operation>,
    pub outputs: Vec<String>,
    pub workload: Vec<Work>,
    pub faults: Vec<Fault>,
}

/// An object whose keys are all known.
struct Keys<'a>(&'a Value, &'a str);

impl<'a> Keys<'a> {
    fn of(value: &'a Value, what: &'a str, known: &[&str]) -> Result<Keys<'a>> {
        let object = value
            .as_object()
            .ok_or_else(|| format!("{what} is not an object"))?;
        match object.keys().find(|k| !known.contains(&k.as_str())) {
            Some(key) => Err(format!("{what} has the unknown key {key}")),
            None => Ok(Keys(value, what)),
        }
    }
    fn get(&self, key: &str) -> Option<&'a Value> {
        self.0.get(key)
    }
    fn int(&self, key: &str) -> Result<Option<i64>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => match v.as_i64().filter(|n| *n >= 0) {
                Some(n) => Ok(Some(n)),
                None => Err(format!("{key} of {} is not a count", self.1)),
            },
        }
    }
    fn needs_int(&self, key: &str) -> Result<i64> {
        self.int(key)?
            .ok_or_else(|| format!("{} has no {key}", self.1))
    }
    fn text(&self, key: &str) -> Result<&'a str> {
        self.get(key)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{key} of {} is not a text", self.1))
    }
    fn flag(&self, key: &str, default: bool) -> Result<bool> {
        match self.get(key) {
            None => Ok(default),
            Some(v) => v
                .as_bool()
                .ok_or_else(|| format!("{key} of {} is not true or false", self.1)),
        }
    }
    fn list(&self, key: &str) -> Result<&'a [Value]> {
        match self.get(key) {
            None => Ok(&[]),
            Some(Value::Array(v)) => Ok(v),
            Some(_) => Err(format!("{key} of {} is not a list", self.1)),
        }
    }
    fn texts(&self, key: &str) -> Result<Vec<String>> {
        self.list(key)?
            .iter()
            .map(|v| v.as_str().map(str::to_string))
            .collect::<Option<_>>()
            .ok_or_else(|| format!("{key} of {} is not a list of texts", self.1))
    }
    fn device(&self, name: &str, devices: usize) -> Result<usize> {
        (0..devices)
            .find(|d| format!("d{d}") == name)
            .ok_or_else(|| format!("{} names the unknown device {name}", self.1))
    }
    fn devices(&self, key: &str, devices: usize) -> Result<Vec<usize>> {
        let mut out = Vec::new();
        for name in self.texts(key)? {
            let device = self.device(&name, devices)?;
            if out.contains(&device) {
                return Err(format!("{key} of {} names {name} twice", self.1));
            }
            out.push(device);
        }
        Ok(out)
    }
}

impl Scenario {
    pub fn parse(text: &str) -> Result<Scenario> {
        let json: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let known = [
            "schema",
            "name",
            "model",
            "scenario",
            "seed",
            "conditions",
            "cluster",
            "horizon",
            "workload",
            "faults",
            "description",
        ];
        let top = Keys::of(&json, "the scenario", &known)?;
        if top.text("schema")? != "chronos-scenario/1" {
            return Err("the schema is not chronos-scenario/1".into());
        }
        if !top.text("model")?.starts_with("constellation-exec-") {
            return Err("the scenario is for another system".into());
        }
        let missing = || "the scenario has no cluster".to_string();
        let known = ["devices", "recoveries", "operations", "outputs"];
        let cluster = Keys::of(
            top.get("cluster").ok_or_else(missing)?,
            "the cluster",
            &known,
        )?;
        let devices = cluster.int("devices")?.unwrap_or(2) as usize;
        if !(2..=3).contains(&devices) {
            return Err(format!("{devices} devices: 2 or 3 are possible"));
        }
        let mut operations: Vec<Operation> = Vec::new();
        let mut names: BTreeSet<String> = BTreeSet::new();
        for entry in cluster.list("operations")? {
            let known = ["makes", "from", "on", "infinite"];
            let entry = Keys::of(entry, "an operation", &known)?;
            let from = entry.texts("from")?;
            if !(1..=2).contains(&from.len()) {
                return Err("an operation of the real op set has 1 or 2 inputs".into());
            }
            names.extend(from.iter().cloned());
            let mut on = entry.devices("on", devices)?;
            on.extend((0..devices).filter(|d| !on.contains(d)).collect::<Vec<_>>());
            let makes = entry.text("makes")?.to_string();
            if !names.insert(makes.clone()) {
                return Err(format!("{makes} is there already when it is made"));
            }
            operations.push(Operation {
                makes,
                from,
                on,
                infinite: entry.flag("infinite", false)?,
            });
        }
        let word = |n: &String| !n.is_empty() && n.chars().all(|c| c.is_ascii_alphanumeric());
        if operations.is_empty() || !names.iter().all(word) {
            return Err("no operation, or a tensor's name is not one word".into());
        }
        let outputs = cluster.texts("outputs")?;
        let made = |o: &String| operations.iter().any(|x| x.makes == *o);
        if outputs.is_empty() || !outputs.iter().all(made) {
            return Err("an output has to be made by an operation, and one is needed".into());
        }
        let workload: Vec<Work> = top
            .list("workload")?
            .iter()
            .map(|entry| work(entry, devices))
            .collect::<Result<_>>()?;
        let tasks = workload
            .iter()
            .filter(|w| matches!(w.command, Command::Task { .. }))
            .count();
        if workload.is_empty() || (tasks != 0 && tasks != workload.len()) {
            return Err("a scenario has tasks, or runs and restores, and at least one".into());
        }
        if workload.windows(2).any(|w| w[0].at > w[1].at) {
            return Err("the commands are not in the order of their ticks".into());
        }
        let faults: Vec<Fault> = top
            .list("faults")?
            .iter()
            .map(|entry| fault(entry, devices))
            .collect::<Result<_>>()?;
        let of_a_task = |f: &Fault| matches!(f.what, What::Full { .. } | What::Kill { .. });
        if tasks == 0 && faults.iter().any(of_a_task) {
            return Err("full and kill strike a task, and the scenario has none".into());
        }
        Ok(Scenario {
            name: top.text("name")?.to_string(),
            devices,
            recoveries: cluster.int("recoveries")?.unwrap_or(2) as u32,
            operations,
            outputs,
            workload,
            faults,
        })
    }

    pub fn has_tasks(&self) -> bool {
        matches!(self.workload[0].command, Command::Task { .. })
    }
}

fn work(entry: &Value, devices: usize) -> Result<Work> {
    let keys = Keys::of(
        entry,
        "a command",
        &["at", "node", "run", "restore", "task"],
    )?;
    let allowed = |k: &Keys| -> Result<Vec<usize>> {
        if k.get("devices").is_none() {
            return Ok((0..devices).collect());
        }
        let mut v = k.devices("devices", devices)?;
        v.sort();
        match v.is_empty() {
            true => Err("a run may use at least one device".into()),
            false => Ok(v),
        }
    };
    let command = match (keys.get("run"), keys.get("restore"), keys.get("task")) {
        (Some(run), None, None) => Command::Run {
            devices: allowed(&Keys::of(run, "a run", &["devices"])?)?,
        },
        (None, Some(restore), None) => {
            let restore = Keys::of(restore, "a restore", &["device"])?;
            Command::Restore {
                device: restore.device(restore.text("device")?, devices)?,
            }
        }
        (None, None, Some(task)) => {
            let task = Keys::of(task, "a task", &["devices", "ready"])?;
            Command::Task {
                devices: allowed(&task)?,
                ready: task.flag("ready", true)?,
            }
        }
        _ => return Err("a command is one of run, restore and task".into()),
    };
    Ok(Work {
        at: keys.needs_int("at")?,
        command,
    })
}

fn fault(entry: &Value, devices: usize) -> Result<Fault> {
    let known = [
        "at", "kind", "device", "call", "number", "times", "stays", "waits", "file", "before",
    ];
    let keys = Keys::of(entry, "a fault", &known)?;
    let kind = keys.text("kind")?;
    let own: &[&str] = match kind {
        "hang" => &["device", "waits"],
        "full" => &["file"],
        "kill" => &["before"],
        _ => &["device", "call"],
    };
    let common = ["at", "kind", "number", "times", "stays"];
    Keys::of(entry, "a fault of this kind", &[&common, own].concat())?;
    let device = || keys.device(keys.text("device")?, devices);
    let what = match kind {
        "hang" => What::Hang {
            device: device()?,
            waits: keys.int("waits")?,
        },
        "full" => What::Full {
            result: match keys.text("file")? {
                "result" => true,
                "report" => false,
                other => return Err(format!("a task writes no {other}")),
            },
        },
        "kill" => {
            let name = keys.text("before")?;
            let step = Step::ORDER.iter().find(|s| s.to_string() == name);
            What::Kill {
                before: *step.ok_or_else(|| format!("a task of this commit has no step {name}"))?,
            }
        }
        _ => {
            let trouble = Trouble::ALL.into_iter().find(|t| t.to_string() == kind);
            let name = keys.text("call")?;
            let call = Kind::ALL.into_iter().find(|k| k.to_string() == name);
            What::Device {
                device: device()?,
                call: call.ok_or_else(|| format!("a device has no call {name}"))?,
                trouble: trouble.ok_or_else(|| format!("there is no fault {kind}"))?,
            }
        }
    };
    if matches!(
        what,
        What::Device {
            call: Kind::Work,
            trouble: Trouble::Timeout,
            ..
        }
    ) {
        return Err("a calculation that does not end in time is a hang".into());
    }
    let times = keys.int("times")?;
    let stays = keys.flag("stays", false)?;
    if times.is_some() && stays
        || times == Some(0)
        || matches!(what, What::Hang { waits: Some(0), .. })
    {
        return Err("a fault strikes at least once, and has times or stays".into());
    }
    Ok(Fault {
        at: keys.needs_int("at")?,
        what,
        number: keys.int("number")?.unwrap_or(0),
        times: if stays {
            None
        } else {
            Some(times.unwrap_or(1))
        },
    })
}
