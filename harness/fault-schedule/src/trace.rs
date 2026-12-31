//! Watches the uses of files by a process that knows nothing of it, and kills it right before one of them. It is a small
//! `ptrace` tracer for Linux on x86-64, which stops the process at every system call.
//!
//! It knows the system calls that Rust's standard library makes for the functions that a task uses. It does not see a write
//! through `writev`, `pwrite` or a copied descriptor; the witness then misses a write that has to find a full disk.

use crate::log::Line;
use crate::scenario::{Result, Step};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_int, c_long, c_void};
use std::fs::File;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::FileExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("the tracer knows only Linux on x86-64");

unsafe extern "C" {
    fn ptrace(request: c_long, pid: c_int, address: *mut c_void, data: *mut c_void) -> c_long;
    fn waitpid(pid: c_int, status: *mut c_int, options: c_int) -> c_int;
    fn kill(pid: c_int, signal: c_int) -> c_int;
}

const TRACEME: c_long = 0;
const SYSCALL: c_long = 24;
const SETOPTIONS: c_long = 0x4200;
const GET_SYSCALL_INFO: c_long = 0x420e;
/// Marks stops at system calls; follows threads; and the process does not outlive the tracer. Processes that it starts are
/// not followed: Constellation asks the program `hostname` for a name, and what that does is no step of the task.
const OPTIONS: usize = 0x1 | 0x8 | 0x10_0000;
const WALL: c_int = 0x4000_0000;
const SIGKILL: c_int = 9;
const SIGTRAP: c_int = 5;
const SIGSTOP: c_int = 19;

/// The part of `struct ptrace_syscall_info` that is used here.
#[repr(C)]
struct Info {
    op: u8,
    pad: [u8; 3],
    arch: u32,
    ip: u64,
    sp: u64,
    data: [u64; 12],
}

/// The system calls of x86-64 that use a file by its name.
mod number {
    pub const WRITE: u64 = 1;
    pub const OPEN: u64 = 2;
    pub const CLOSE: u64 = 3;
    pub const RENAME: u64 = 82;
    pub const MKDIR: u64 = 83;
    pub const UNLINK: u64 = 87;
    pub const EXIT_GROUP: u64 = 231;
    pub const OPENAT: u64 = 257;
    pub const MKDIRAT: u64 = 258;
    pub const UNLINKAT: u64 = 263;
    pub const RENAMEAT: u64 = 264;
    pub const RENAMEAT2: u64 = 316;
}

/// The files of a task by their absolute paths.
pub struct Watched {
    pub graph: PathBuf,
    pub out: PathBuf,
}

impl Watched {
    /// What a path is called in the log.
    fn name(&self, path: &Path) -> Option<&'static str> {
        if path == self.graph {
            return Some("graph");
        }
        if path == self.out {
            return Some("out");
        }
        match path.strip_prefix(&self.out).ok()?.to_str()? {
            "result.json" => Some("result.json"),
            "report.txt" => Some("report.txt"),
            "result.tmp" => Some("result.tmp"),
            "report.tmp" => Some("report.tmp"),
            _ => None,
        }
    }
}

/// The step that begins with a use of a file.
pub fn step(what: &str, name: &str) -> Option<Step> {
    Some(match (what, name) {
        ("remove", "result.json") => Step::ClearResult,
        ("remove", "report.txt") => Step::ClearReport,
        ("open", "graph") => Step::Prepare,
        ("create", "out") => Step::Run,
        ("open", "report.tmp") => Step::WriteReport,
        ("rename", "report.tmp") => Step::RenameReport,
        ("open", "result.tmp") => Step::WriteResult,
        ("rename", "result.tmp") => Step::RenameResult,
        _ => return None,
    })
}

/// How a traced process ended.
pub enum End {
    Exit(i32),
    Killed(Step),
    Broken(String),
}

fn last_error() -> String {
    std::io::Error::last_os_error().to_string()
}

/// False: the thread is gone. That happens to a stopped one when its process ends or is killed.
///
/// # Safety
///
/// `data` is a number for the request, or the address of at least `address` bytes that it may write to.
unsafe fn request(what: c_long, pid: c_int, address: usize, data: usize) -> Result<bool> {
    const ESRCH: i32 = 3;
    // SAFETY: the caller promises it.
    let r = unsafe { ptrace(what, pid, address as *mut c_void, data as *mut c_void) };
    if r >= 0 {
        return Ok(true);
    }
    let e = std::io::Error::last_os_error();
    match e.raw_os_error() {
        Some(ESRCH) => Ok(false),
        _ => Err(format!("ptrace request {what:#x}: {e}")),
    }
}

/// A path in the memory of the process.
fn path_at(pid: c_int, address: u64) -> Option<PathBuf> {
    let memory = File::open(format!("/proc/{pid}/mem")).ok()?;
    let mut bytes = Vec::new();
    let mut part = [0u8; 256];
    while bytes.len() < 4096 {
        // A read stops at the end of a page that is the last one.
        let n = memory
            .read_at(&mut part, address + bytes.len() as u64)
            .ok()?;
        match part[..n].iter().position(|b| *b == 0) {
            Some(end) => {
                bytes.extend(&part[..end]);
                return Some(PathBuf::from(std::ffi::OsStr::from_bytes(&bytes)));
            }
            None if n == 0 => return None,
            None => bytes.extend(&part[..n]),
        }
    }
    None
}

/// What a thread is doing between the two stops of a system call.
enum Use {
    Named(&'static str, &'static str),
    Write(&'static str),
}

struct Tracer<'a> {
    files: &'a Watched,
    write: &'a mut dyn FnMut(Line),
    doing: BTreeMap<c_int, Use>,
    /// The temporary files that are open.
    open: BTreeMap<u64, &'static str>,
    reached: BTreeSet<Step>,
}

impl Tracer<'_> {
    /// A system call begins. Gives the step that begins with it, the first time.
    fn enter(&mut self, thread: c_int, n: u64, a: &[u64]) -> Option<Step> {
        let (what, address) = match n {
            // A task that ended early, because something failed, does not come to its last step.
            number::EXIT_GROUP => {
                let mut before = Step::ORDER.iter().filter(|s| **s != Step::Exit);
                let whole = before.all(|s| self.reached.contains(s));
                return (whole && self.reached.insert(Step::Exit)).then_some(Step::Exit);
            }
            number::WRITE => {
                if let Some(name) = self.open.get(&a[0]) {
                    self.doing.insert(thread, Use::Write(name));
                }
                return None;
            }
            number::CLOSE => {
                self.open.remove(&a[0]);
                return None;
            }
            number::OPEN => ("open", a[0]),
            number::OPENAT => ("open", a[1]),
            number::UNLINK => ("remove", a[0]),
            number::UNLINKAT => ("remove", a[1]),
            number::MKDIR => ("create", a[0]),
            number::MKDIRAT => ("create", a[1]),
            number::RENAME => ("rename", a[0]),
            number::RENAMEAT | number::RENAMEAT2 => ("rename", a[1]),
            _ => return None,
        };
        let name = self.files.name(&path_at(thread, address)?)?;
        self.doing.insert(thread, Use::Named(what, name));
        step(what, name).filter(|s| self.reached.insert(*s))
    }

    /// It is over, with this result or the negative number of an error.
    fn leave(&mut self, thread: c_int, result: i64) {
        const ENOENT: i64 = -2;
        const EEXIST: i64 = -17;
        const ENOSPC: i64 = -28;
        let how = match result {
            0.. => "ok".into(),
            ENOENT => "absent".into(),
            EEXIST => "there".into(),
            ENOSPC => "full".into(),
            n => format!("error-{}", -n),
        };
        let (what, name) = match self.doing.remove(&thread) {
            None => return,
            Some(Use::Write(name)) => ("write", name),
            Some(Use::Named(what, name)) => {
                if what == "open" && name.ends_with(".tmp") && result >= 0 {
                    self.open.insert(result as u64, name);
                }
                (what, name)
            }
        };
        (self.write)(Line::File(what.into(), name.into(), how));
    }
}

/// Runs a command to its end. `kills` is asked once for each step that begins, and the process is killed before that step
/// if it says so.
pub fn run(
    mut command: Command,
    files: &Watched,
    limit: Duration,
    mut kills: impl FnMut(Step) -> bool,
    write: &mut dyn FnMut(Line),
) -> Result<End> {
    // SAFETY: the closure runs in the new process before its program and calls only ptrace.
    unsafe {
        command.pre_exec(
            || match ptrace(TRACEME, 0, std::ptr::null_mut(), std::ptr::null_mut()) {
                0 => Ok(()),
                _ => Err(std::io::Error::last_os_error()),
            },
        );
    }
    let child = command.spawn().map_err(|e| format!("start: {e}"))?;
    let pid = child.id() as c_int;
    // Kills it if it takes too long. `true` in the lock: it is over, and its number may belong to somebody else.
    let over = Arc::new(Mutex::new((false, false)));
    let watch = over.clone();
    let deadline = Instant::now() + limit;
    let watchdog = std::thread::spawn(move || {
        loop {
            std::thread::sleep(Duration::from_millis(20));
            let mut state = watch.lock().unwrap_or_else(|e| e.into_inner());
            if state.0 {
                return;
            }
            if Instant::now() > deadline {
                state.1 = true;
                // SAFETY: the process has not been waited for to its end, so the number is still its own.
                unsafe { kill(pid, SIGKILL) };
                return;
            }
        }
    });
    let mut tracer = Tracer {
        files,
        write,
        doing: BTreeMap::new(),
        open: BTreeMap::new(),
        reached: BTreeSet::new(),
    };
    let end = follow(pid, &mut tracer, &mut kills);
    let late = {
        let mut state = over.lock().unwrap_or_else(|e| e.into_inner());
        state.0 = true;
        state.1
    };
    if end.is_err() {
        // SAFETY: as above; whatever went wrong, the process does not stay.
        unsafe { kill(pid, SIGKILL) };
    }
    watchdog.join().map_err(|_| "the watchdog failed")?;
    match end? {
        End::Broken(_) if late => Ok(End::Broken(format!("no end within {limit:?}"))),
        end => Ok(end),
    }
}

fn follow(pid: c_int, tracer: &mut Tracer, kills: &mut dyn FnMut(Step) -> bool) -> Result<End> {
    let mut known: BTreeSet<c_int> = BTreeSet::new();
    let mut killed = None;
    loop {
        let mut status: c_int = 0;
        // SAFETY: `status` is a live c_int. This process has no other children while it traces one.
        let thread = unsafe { waitpid(-1, &mut status, WALL) };
        if thread < 0 {
            return Err(format!("waitpid: {}", last_error()));
        }
        let signal = status & 0x7f;
        if signal != 0x7f {
            // It is over: with a status, or by a signal.
            if thread != pid {
                continue;
            }
            return Ok(match (signal, killed) {
                (SIGKILL, Some(step)) => End::Killed(step),
                (0, None) => End::Exit(status >> 8 & 0xff),
                (0, Some(step)) => End::Broken(format!("it ended before it was killed at {step}")),
                (n, _) => End::Broken(format!("it was ended by signal {n}")),
            });
        }
        let stop = status >> 8 & 0xff;
        let mut deliver = 0;
        if known.insert(thread) && thread == pid {
            // The first stop is that of the new program.
            // SAFETY: the data is a number.
            if !unsafe { request(SETOPTIONS, pid, 0, OPTIONS) }? {
                continue;
            }
        } else if stop == SIGTRAP | 0x80 {
            let mut info = Info {
                op: 0,
                pad: [0; 3],
                arch: 0,
                ip: 0,
                sp: 0,
                data: [0; 12],
            };
            let size = std::mem::size_of::<Info>();
            // SAFETY: `info` is alive and has `size` bytes.
            if !unsafe { request(GET_SYSCALL_INFO, thread, size, &raw mut info as usize) }? {
                continue;
            }
            match info.op {
                1 => {
                    let step = tracer.enter(thread, info.data[0], &info.data[1..7]);
                    if let Some(step) = step.filter(|s| killed.is_none() && kills(*s)) {
                        killed = Some(step);
                        // SAFETY: the process is stopped and has not been waited for to its end. The system call that it
                        // stopped at does not begin any more.
                        unsafe { kill(pid, SIGKILL) };
                        continue;
                    }
                }
                2 => tracer.leave(thread, info.data[0] as i64),
                _ => {}
            }
        } else if status >> 16 == 0 && stop != SIGTRAP && stop != SIGSTOP {
            // A signal of its own.
            deliver = stop as usize;
        }
        // SAFETY: the data is a number.
        unsafe { request(SYSCALL, thread, 0, deliver) }?;
    }
}
