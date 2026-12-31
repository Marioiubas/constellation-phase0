//! The devices that the executor gets: a recorder around a placer of faults around a device.
//!
//! The recorder writes down what the executor asked and what it was told. It places no fault; it only notes for the prices
//! which devices the run goes on without. The placer counts calls and answers the one that a fault names with an error. The device inside is either scripted here, or
//! Constellation's own CPU device.

use crate::log::{Answer, Call, Line, Named};
use crate::scenario::{Fault, Kind, Scenario, Trouble, What};
use constellation_core::device::CompletionStatus;
use constellation_core::{
    BackendKind, BufferHandle, Completion, CostModel, Device, DeviceId, DeviceInfo, DeviceKind,
    Dims, Error, Graph, GraphBuilder, HostTensors, Location, Op, Prediction, PredictionErrorReport,
    Result, Shape, Submission, Ticket, Topology, reference,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

/// Every tensor has so many numbers.
const LENGTH: u32 = 4;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The scenario's graph for Constellation. Each operation has a factor of its own, by which its calculation and its cost
/// are recognized.
pub struct Work {
    pub graph: Graph,
    pub inputs: HostTensors,
    factors: Vec<f32>,
    names: Vec<String>,
}

impl Work {
    pub fn of(scenario: &Scenario) -> Result<Work> {
        let mut b = GraphBuilder::new();
        let mut ids = BTreeMap::new();
        let made: BTreeSet<&String> = scenario.operations.iter().map(|o| &o.makes).collect();
        for name in scenario.operations.iter().flat_map(|o| &o.from) {
            if !made.contains(name) && !ids.contains_key(name) {
                ids.insert(name.clone(), b.input(name, Shape::vector(LENGTH))?);
            }
        }
        let mut factors = Vec::new();
        for (i, o) in scenario.operations.iter().enumerate() {
            // The inputs are positive and not small, so the largest number times one of them is infinite.
            let factor = match o.infinite {
                true => f32::MAX / (1.0 + i as f32 / 64.0),
                false => 1.0 + (1 + i) as f32 / 64.0,
            };
            factors.push(factor);
            let x = ids[&o.from[0]];
            let t = match o.from.get(1) {
                None => b.scale(x, factor)?,
                Some(y) => b.saxpy(factor, x, ids[y])?,
            };
            b.name(t, &o.makes)?;
            ids.insert(o.makes.clone(), t);
        }
        for name in &scenario.outputs {
            b.output(ids[name])?;
        }
        let graph = b.build()?;
        let values = |t: u32| (0..LENGTH).map(move |i| 2.0 + (t * LENGTH + i) as f32 / 8.0);
        let inputs = graph.inputs.iter().map(|t| (*t, values(t.0).collect()));
        Ok(Work {
            inputs: inputs.collect(),
            graph,
            factors,
            names: scenario
                .operations
                .iter()
                .map(|o| o.makes.clone())
                .collect(),
        })
    }

    fn operation(&self, op: &Op) -> Option<usize> {
        let (Op::Scale { alpha } | Op::Saxpy { alpha }) = op else {
            return None;
        };
        self.factors
            .iter()
            .position(|f| f.to_bits() == alpha.to_bits())
    }

    /// What an undisturbed run returns, by Constellation's reference implementation.
    pub fn right(&self) -> Result<BTreeMap<String, Vec<u32>>> {
        let all = reference::run_graph(&self.graph, &self.inputs)?;
        let outputs = self.graph.outputs.iter();
        Ok(outputs
            .map(|t| (self.graph.tensor(*t).name.clone(), bits(&all[t])))
            .collect())
    }
}

pub fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The errors carry the number of their fault, so that it can be followed through every report.
const MARK: &str = "placed fault ";
const BYTES: u64 = 7_000_000_000;
const SECONDS: u64 = 700_000;

fn error(device: &str, (trouble, number): Named) -> Error {
    let device = device.to_string();
    match trouble {
        Trouble::OutOfMemory => Error::OutOfMemory {
            device,
            requested: BYTES + number as u64,
        },
        Trouble::DeviceError => Error::Device {
            device,
            message: format!("{MARK}{number}."),
        },
        Trouble::Timeout => Error::Timeout {
            device,
            after: Duration::from_secs(SECONDS + number as u64),
        },
    }
}

/// The fault that a text of Constellation tells of. Its number is 0 if nobody placed it.
pub fn named(text: &str) -> Option<Named> {
    let after = |mark: &str, end: &str| {
        let from = text.find(mark)? + mark.len();
        text[from..].split(end).next()?.parse::<u64>().ok()
    };
    let number =
        |n: Option<u64>, base: u64| n.and_then(|n| n.checked_sub(base)).unwrap_or(0) as usize;
    if text.contains("out of memory on ") {
        let n = number(after("requested ", " "), BYTES);
        Some((Trouble::OutOfMemory, n))
    } else if text.contains("timeout on ") {
        Some((Trouble::Timeout, number(after(" after ", "s"), SECONDS)))
    } else if text.contains("device ") && text.contains(": ") {
        Some((Trouble::DeviceError, number(after(MARK, "."), 0)))
    } else {
        None
    }
}

fn named_error(e: &Error) -> Option<Named> {
    let fault = e.is_device_fault() || e.is_resource_exhaustion();
    fault.then(|| named(&e.to_string())).flatten()
}

/// What all devices of a process share: the log, the counts of the faults, and what the scheduler may use.
pub struct World {
    log: File,
    faults: Vec<Fault>,
    seen: Vec<i64>,
    /// Commands from this tick on are counted.
    armed: Vec<bool>,
    /// Where the counts are kept for the next task.
    kept: Option<PathBuf>,
    preferred: Vec<Vec<usize>>,
    usable: BTreeSet<usize>,
    /// Whether a device was called since the scheduler asked last.
    called: bool,
    began: bool,
    /// How many commands have begun.
    commands: usize,
    lines: u64,
}

/// No schedule here comes near so many lines. An executor that asks for ever would fill the disk.
pub const MOST_LINES: u64 = 100_000;

pub type Shared = Arc<Mutex<World>>;

impl World {
    pub fn new(scenario: &Scenario, log: File, kept: Option<PathBuf>) -> Shared {
        let counts = kept.as_ref().and_then(|p| std::fs::read_to_string(p).ok());
        let seen: Vec<i64> = counts
            .iter()
            .flat_map(|t| t.split_whitespace())
            .filter_map(|w| w.parse().ok())
            .collect();
        let n = scenario.faults.len();
        Arc::new(Mutex::new(World {
            log,
            faults: scenario.faults.clone(),
            seen: if seen.len() == n { seen } else { vec![0; n] },
            armed: vec![false; n],
            kept,
            preferred: scenario.operations.iter().map(|o| o.on.clone()).collect(),
            usable: BTreeSet::new(),
            called: true,
            began: false,
            commands: 0,
            lines: 0,
        }))
    }

    pub fn write(&mut self, line: &Line) {
        self.lines += 1;
        if self.lines > MOST_LINES {
            let line = Line::Broken(format!("more than {MOST_LINES} lines"));
            let _ = self.log.write_all(format!("{line}\n").as_bytes());
            std::process::exit(3);
        }
        // One write for a line, so that a kill leaves whole lines.
        let text = format!("{line}\n");
        self.log
            .write_all(text.as_bytes())
            .expect("the log can be written");
    }

    /// A command begins.
    pub fn begin(&mut self, at: i64, usable: impl IntoIterator<Item = usize>) {
        for (on, f) in self.armed.iter_mut().zip(&self.faults) {
            *on |= f.at <= at;
        }
        self.usable = usable.into_iter().collect();
        self.called = true;
        self.began = false;
        self.commands += 1;
    }

    /// Counts something and gives the fault that strikes it: the first one of the file. The others count too.
    fn hit(&mut self, what: impl Fn(&What) -> bool) -> Option<(usize, What)> {
        let mut hit = None;
        for i in 0..self.faults.len() {
            let fault = &self.faults[i];
            if !self.armed[i] || !what(&fault.what) {
                continue;
            }
            if hit.is_none() && fault.strikes(self.seen[i]) {
                hit = Some((i + 1, fault.what));
            }
            self.seen[i] += 1;
        }
        if let Some(path) = &self.kept {
            let text: Vec<String> = self.seen.iter().map(i64::to_string).collect();
            std::fs::write(path, text.join(" ")).expect("the counts can be kept");
        }
        hit
    }

    fn trouble(&mut self, d: usize, kind: Kind) -> Option<Named> {
        let (number, what) = self.hit(
            |w| matches!(w, What::Device { device, call, .. } if (*device, *call) == (d, kind)),
        )?;
        match what {
            What::Device { trouble, .. } => Some((trouble, number)),
            _ => None,
        }
    }
}

/// A calculation that the placer has taken and not passed on.
struct Held {
    ticket: Ticket,
    work: Submission,
    failed: Option<Named>,
    /// The fault, and how many waits it still lets run out of time.
    hang: Option<(usize, Option<i64>)>,
}

#[derive(Default)]
struct Placer {
    tickets: u64,
    held: VecDeque<Held>,
    /// Passed on, with the ticket of the device inside.
    passed: BTreeMap<Ticket, Ticket>,
    over: BTreeMap<Ticket, Completion>,
}

/// Places the faults of one device.
struct Placed {
    id: usize,
    inside: Arc<dyn Device>,
    /// Whether calculations are passed on at once, or only when a wait needs them.
    at_once: bool,
    world: Shared,
    state: Mutex<Placer>,
}

/// What nobody may use: what a call that failed leaves behind.
fn garbage(length: usize) -> Vec<u8> {
    [0xa5, 0xa5, 0xa5, 0x45]
        .iter()
        .copied()
        .cycle()
        .take(length)
        .collect()
}

/// The longest wait for a calculation of the device inside. Nothing here takes a second, so this is no fault of the
/// scenario.
const PATIENCE: Duration = Duration::from_secs(20);

impl Placed {
    fn refuse(&self, kind: Kind) -> Option<Error> {
        let fault = lock(&self.world).trouble(self.id, kind)?;
        Some(error(&self.info().name, fault))
    }

    /// Passes calculations on until `last`, or up to one that hangs.
    fn pass(&self, p: &mut Placer, last: Option<Ticket>) -> Result<()> {
        while p.held.front().is_some_and(|h| h.hang.is_none()) {
            let next = p.held.pop_front().expect("there is a first one");
            let ticket = next.ticket;
            match next.failed {
                None => {
                    let inside = self.inside.submit(next.work)?;
                    p.passed.insert(ticket, inside);
                }
                Some(fault) => {
                    // It fails after everything before it is over, and leaves garbage.
                    while let Some((t, inside)) = p.passed.pop_first() {
                        let c = self.inside.wait(inside, PATIENCE)?;
                        p.over.insert(t, c);
                    }
                    for l in &next.work.launches {
                        let length = 4 * reference::output_len(&l.op, l.dims);
                        // The memory may have been freed meanwhile.
                        let _ = self.inside.write(l.output, 0, &garbage(length));
                    }
                    let status = CompletionStatus::Failed(error(&self.info().name, fault));
                    let c = Completion::new(ticket, next.work.generation, status, None, 0.0);
                    p.over.insert(ticket, c);
                }
            }
            if last == Some(ticket) {
                break;
            }
        }
        Ok(())
    }
}

impl Device for Placed {
    fn info(&self) -> &DeviceInfo {
        self.inside.info()
    }
    fn alloc(&self, bytes: u64) -> Result<BufferHandle> {
        match self.refuse(Kind::Reserve) {
            Some(e) => Err(e),
            None => self.inside.alloc(bytes),
        }
    }
    fn free(&self, buffer: BufferHandle) -> Result<()> {
        match self.refuse(Kind::Free) {
            Some(e) => Err(e),
            None => self.inside.free(buffer),
        }
    }
    fn write(&self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        match self.refuse(Kind::CopyIn) {
            Some(e) => {
                self.inside.write(buffer, offset, &garbage(data.len()))?;
                Err(e)
            }
            None => self.inside.write(buffer, offset, data),
        }
    }
    fn read(&self, buffer: BufferHandle, offset: u64, out: &mut [u8]) -> Result<()> {
        match self.refuse(Kind::CopyOut) {
            Some(e) => {
                out.copy_from_slice(&garbage(out.len()));
                Err(e)
            }
            None => self.inside.read(buffer, offset, out),
        }
    }
    fn submit(&self, work: Submission) -> Result<Ticket> {
        if let Some(e) = self.refuse(Kind::Submit) {
            return Err(e);
        }
        let mut p = lock(&self.state);
        p.tickets += 1;
        let ticket = Ticket(p.tickets);
        let mut world = lock(&self.world);
        let failed = world.trouble(self.id, Kind::Work);
        let hang = world.hit(|w| matches!(w, What::Hang { device, .. } if *device == self.id));
        drop(world);
        p.held.push_back(Held {
            ticket,
            work,
            failed,
            hang: hang.map(|(number, what)| match what {
                What::Hang { waits, .. } => (number, waits),
                _ => (number, None),
            }),
        });
        if self.at_once {
            self.pass(&mut p, None)?;
        }
        Ok(ticket)
    }
    fn wait(&self, ticket: Ticket, timeout: Duration) -> Result<Completion> {
        if let Some(e) = self.refuse(Kind::Wait) {
            return Err(e);
        }
        let mut p = lock(&self.state);
        if p.held.iter().any(|h| h.ticket == ticket) {
            self.pass(&mut p, Some(ticket))?;
        }
        if p.held.iter().any(|h| h.ticket == ticket) {
            // The one in front hangs, and this wait runs out of time.
            let front = p.held.front_mut().expect("it waits behind another one");
            let (number, waits) = front.hang.expect("only a hang stops the queue");
            front.hang = match waits {
                None => Some((number, None)),
                Some(1) => None,
                Some(n) => Some((number, Some(n - 1))),
            };
            if self.at_once {
                self.pass(&mut p, None)?;
            }
            return Err(error(&self.info().name, (Trouble::Timeout, number)));
        }
        if let Some(mut c) = p.over.remove(&ticket) {
            c.ticket = ticket;
            return Ok(c);
        }
        let Some(inside) = p.passed.get(&ticket).copied() else {
            return Err(Error::InvalidArgument(format!(
                "unknown ticket {}",
                ticket.0
            )));
        };
        let mut c = self.inside.wait(inside, timeout)?;
        p.passed.remove(&ticket);
        c.ticket = ticket;
        Ok(c)
    }
    fn synchronize(&self) -> Result<()> {
        self.inside.synchronize()
    }
    fn abandon(&self, ticket: Ticket) {
        // One that is still held is given up on before the device inside knows it.
        if let Some(inside) = lock(&self.state).passed.get(&ticket) {
            self.inside.abandon(*inside);
        }
    }
}

/// Writes down what the executor asked, and what it was told.
struct Recorder {
    id: usize,
    inside: Placed,
    work: Arc<Work>,
    world: Shared,
    given_up: Mutex<BTreeSet<Ticket>>,
    /// The command that took each memory.
    taken: Mutex<BTreeMap<u64, usize>>,
}

impl Recorder {
    fn told<T>(&self, answer: &Result<T>) -> Answer {
        match answer {
            Ok(_) => Answer::Ok,
            Err(e) => match named_error(e) {
                Some(fault) => Answer::Refused(fault),
                None => Answer::Wrong(e.to_string().replace('\n', " ")),
            },
        }
    }

    fn write(&self, call: Call, answer: Answer) {
        let mut world = lock(&self.world);
        world.called = true;
        world.began |= matches!(call, Call::Reserve(_));
        if let (Call::Reserve(Some(b)), Answer::Ok) = (&call, &answer) {
            lock(&self.taken).insert(*b, world.commands);
        }
        let old_memory = match &call {
            Call::Free(b) => lock(&self.taken).get(b) != Some(&world.commands),
            _ => false,
        };
        if self.out_of_the_run(&call, &answer, world.began, old_memory) {
            world.usable.remove(&self.id);
        }
        world.write(&Line::Called(self.id, call, answer));
    }

    /// Whether the run goes on without this device after such an answer. Only the prices that the scheduler gets depend on
    /// it. The witness has a rule of its own, which is compared with what the checks think of each device.
    fn out_of_the_run(&self, call: &Call, answer: &Answer, began: bool, old_memory: bool) -> bool {
        let (trouble, refused) = match answer {
            Answer::Refused((trouble, _)) => (trouble, true),
            Answer::Failed((trouble, _)) => (trouble, false),
            Answer::Ok | Answer::Wrong(_) => return false,
        };
        let given_up = |t: &u64| lock(&self.given_up).contains(&Ticket(*t));
        let old = matches!(call, Call::Wait(t) if given_up(t));
        let free = matches!(call, Call::Free(_));
        if cfg!(feature = "repaired") {
            // What given-up work comes back with is dropped, whatever it is.
            let nothing_new = old && (!refused || *trouble == Trouble::Timeout);
            // Memory of an earlier command that is not freed for lack of memory is tried again.
            !(nothing_new || free && old_memory && *trouble == Trouble::OutOfMemory)
        } else {
            began && !old && !free
        }
    }
}

impl Device for Recorder {
    fn info(&self) -> &DeviceInfo {
        self.inside.info()
    }
    fn alloc(&self, bytes: u64) -> Result<BufferHandle> {
        let r = self.inside.alloc(bytes);
        let buffer = r.as_ref().ok().map(|b| b.0);
        self.write(Call::Reserve(buffer), self.told(&r));
        r
    }
    fn free(&self, buffer: BufferHandle) -> Result<()> {
        let r = self.inside.free(buffer);
        self.write(Call::Free(buffer.0), self.told(&r));
        r
    }
    fn write(&self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        let r = self.inside.write(buffer, offset, data);
        Recorder::write(self, Call::CopyIn(buffer.0), self.told(&r));
        r
    }
    fn read(&self, buffer: BufferHandle, offset: u64, out: &mut [u8]) -> Result<()> {
        let r = self.inside.read(buffer, offset, out);
        let words = out.as_chunks::<4>().0.iter();
        let bits = words.map(|c| u32::from_le_bytes(*c));
        let bits = if r.is_ok() {
            bits.collect()
        } else {
            Vec::new()
        };
        Recorder::write(self, Call::CopyOut(buffer.0, bits), self.told(&r));
        r
    }
    fn submit(&self, work: Submission) -> Result<Ticket> {
        // The executor submits one calculation at a time, of an operation of the graph.
        let (makes, inputs, output) = match &work.launches[..] {
            [l] => (
                self.work
                    .operation(&l.op)
                    .map_or("?", |i| &self.work.names[i]),
                l.inputs.iter().map(|b| b.0).collect(),
                l.output.0,
            ),
            _ => ("?", Vec::new(), 0),
        };
        let makes = makes.to_string();
        let r = self.inside.submit(work);
        let ticket = r.as_ref().ok().map(|t| t.0);
        let call = Call::Submit {
            ticket,
            makes,
            inputs,
            output,
        };
        self.write(call, self.told(&r));
        r
    }
    fn wait(&self, ticket: Ticket, timeout: Duration) -> Result<Completion> {
        let r = self.inside.wait(ticket, timeout);
        let answer = match &r {
            Ok(Completion {
                status: CompletionStatus::Failed(e),
                ..
            }) => match named_error(e) {
                Some(fault) => Answer::Failed(fault),
                None => Answer::Wrong(e.to_string().replace('\n', " ")),
            },
            _ => self.told(&r),
        };
        self.write(Call::Wait(ticket.0), answer);
        r
    }
    fn synchronize(&self) -> Result<()> {
        let r = self.inside.synchronize();
        self.write(Call::Synchronize, self.told(&r));
        r
    }
    fn abandon(&self, ticket: Ticket) {
        self.inside.abandon(ticket);
        lock(&self.given_up).insert(ticket);
        self.write(Call::Abandon(ticket.0), Answer::Ok);
    }
}

/// A device that does what it is told with the reference implementation, and nothing before it has to.
struct Scripted {
    info: DeviceInfo,
    state: Mutex<Memory>,
}

#[derive(Default)]
struct Memory {
    last: u64,
    buffers: BTreeMap<u64, Vec<u8>>,
    over: BTreeMap<Ticket, Completion>,
}

impl Scripted {
    fn new(id: usize) -> Scripted {
        let name = format!("scripted {id}");
        let (backend, kind) = (BackendKind::Cpu, DeviceKind::Virtual);
        let mut info = DeviceInfo::new(backend, kind, name, "scripted", id as u32);
        info.memory_bytes = 1 << 30;
        Scripted {
            info,
            state: Mutex::default(),
        }
    }
}

fn no_buffer(b: BufferHandle) -> Error {
    Error::InvalidArgument(format!("unknown buffer {}", b.0))
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|c| f32::from_le_bytes(*c)).collect()
}

impl Device for Scripted {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }
    fn alloc(&self, bytes: u64) -> Result<BufferHandle> {
        let mut m = lock(&self.state);
        m.last += 1;
        let b = m.last;
        m.buffers
            .insert(b, garbage(bytes.next_multiple_of(4) as usize));
        Ok(BufferHandle(b))
    }
    fn free(&self, b: BufferHandle) -> Result<()> {
        let freed = lock(&self.state).buffers.remove(&b.0);
        freed.map(|_| ()).ok_or_else(|| no_buffer(b))
    }
    fn write(&self, b: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        let mut m = lock(&self.state);
        let buffer = m.buffers.get_mut(&b.0).ok_or_else(|| no_buffer(b))?;
        let place = buffer.get_mut(offset as usize..offset as usize + data.len());
        place.ok_or_else(|| no_buffer(b))?.copy_from_slice(data);
        Ok(())
    }
    fn read(&self, b: BufferHandle, offset: u64, out: &mut [u8]) -> Result<()> {
        let m = lock(&self.state);
        let buffer = m.buffers.get(&b.0).ok_or_else(|| no_buffer(b))?;
        let place = buffer.get(offset as usize..offset as usize + out.len());
        out.copy_from_slice(place.ok_or_else(|| no_buffer(b))?);
        Ok(())
    }
    fn submit(&self, work: Submission) -> Result<Ticket> {
        let mut m = lock(&self.state);
        m.last += 1;
        let ticket = Ticket(m.last);
        let mut status = CompletionStatus::Ok;
        for l in &work.launches {
            let lengths = reference::input_lens(&l.op, l.dims);
            let input = |(b, n): (&BufferHandle, &usize)| {
                let v = floats(m.buffers.get(&b.0)?);
                v.get(..*n).map(<[f32]>::to_vec)
            };
            let inputs: Option<Vec<Vec<f32>>> = l.inputs.iter().zip(&lengths).map(input).collect();
            let mut out = vec![0.0; reference::output_len(&l.op, l.dims)];
            let done = inputs.is_some_and(|v| {
                let v: Vec<&[f32]> = v.iter().map(Vec::as_slice).collect();
                reference::execute(&l.op, l.dims, &v, &mut out).is_ok()
            });
            let bytes: Vec<u8> = out.iter().flat_map(|x| x.to_le_bytes()).collect();
            let place = m
                .buffers
                .get_mut(&l.output.0)
                .and_then(|b| b.get_mut(..bytes.len()));
            match place {
                Some(place) if done => place.copy_from_slice(&bytes),
                _ => status = CompletionStatus::Failed(no_buffer(l.output)),
            }
        }
        let c = Completion::new(ticket, work.generation, status, None, 0.0);
        m.over.insert(ticket, c);
        Ok(ticket)
    }
    fn wait(&self, ticket: Ticket, _: Duration) -> Result<Completion> {
        let c = lock(&self.state).over.remove(&ticket);
        c.ok_or_else(|| Error::InvalidArgument(format!("unknown ticket {}", ticket.0)))
    }
    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    /// The scripted device, which begins a calculation when a wait needs it.
    Late,
    /// Constellation's CPU device, which begins at once and works on a thread of its own.
    Cpu,
    /// The unmodified program `constellation`. Nobody sees what its devices are asked.
    Program,
}

impl Engine {
    pub const ALL: [Engine; 3] = [Engine::Late, Engine::Cpu, Engine::Program];
    pub fn word(self) -> &'static str {
        match self {
            Engine::Late => "late",
            Engine::Cpu => "cpu",
            Engine::Program => "program",
        }
    }
}

/// The devices of these numbers, for one runtime.
pub fn devices(
    numbers: &[usize],
    engine: Engine,
    work: &Arc<Work>,
    world: &Shared,
) -> Vec<Arc<dyn Device>> {
    let one = |id: &usize| -> Arc<dyn Device> {
        let id = *id;
        let inside: Arc<dyn Device> = match engine {
            Engine::Late => Arc::new(Scripted::new(id)),
            _ => {
                let options = constellation_cpu::CpuDeviceOptions::real(1).with_ordinal(id as u32);
                constellation_cpu::CpuDevice::new(options).arc()
            }
        };
        Arc::new(Recorder {
            id,
            inside: Placed {
                id,
                inside,
                at_once: engine == Engine::Cpu,
                world: world.clone(),
                state: Mutex::default(),
            },
            work: work.clone(),
            world: world.clone(),
            given_up: Mutex::default(),
            taken: Mutex::default(),
        })
    };
    numbers.iter().map(one).collect()
}

/// Prices that make the unmodified scheduler put each operation where the scenario says: its first device that may still
/// be used costs next to nothing, and every other one more than all later operations together. So the operations also
/// keep their order.
pub struct Prices {
    pub work: Arc<Work>,
    pub world: Shared,
    /// The number of each device of the runtime.
    pub numbers: Vec<usize>,
}

fn certain(mean: f64) -> Prediction {
    Prediction {
        mean,
        std: 0.0,
        samples: u32::MAX,
    }
}

impl CostModel for Prices {
    fn predict_compute(&self, device: DeviceId, op: &Op, _: Dims) -> Prediction {
        let mut world = lock(&self.world);
        if std::mem::take(&mut world.called) {
            world.write(&Line::Plan);
        }
        let Some(i) = self.work.operation(op) else {
            return certain(1.0);
        };
        let first = world.preferred[i].iter().find(|d| world.usable.contains(d));
        let here = self.numbers.get(device.0 as usize);
        let weight = f64::powi(2.0, (self.work.names.len() - i) as i32);
        certain(if first == here { weight * 1e-9 } else { weight })
    }
    fn predict_transfer(&self, _: &Topology, _: DeviceId, _: DeviceId, _: u64) -> Prediction {
        certain(0.0)
    }
    fn predict_sync(&self, _: DeviceId) -> Prediction {
        certain(0.0)
    }
    fn predict_move(&self, _: &Topology, _: Location, _: Location, _: u64) -> Prediction {
        certain(0.0)
    }
    fn observe_compute(&mut self, _: DeviceId, _: &Op, _: Dims, _: f64) {}
    fn observe_transfer(&mut self, _: DeviceId, _: DeviceId, _: u64, _: f64, _: f64) {}
    fn observe_sync(&mut self, _: DeviceId, _: f64) {}
    fn error_report(&self) -> PredictionErrorReport {
        PredictionErrorReport::default()
    }
}
