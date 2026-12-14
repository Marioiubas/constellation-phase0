//! Fault injection for tests and the CLI (`--inject-fault`): wraps any
//! device and makes it fail or hang after N submissions, so quarantine,
//! generation rejection and fallback are exercised on real backends.

use crate::device::{Completion, CompletionStatus, Device, DeviceInfo, Submission};
use crate::error::{Error, Result};
use crate::types::{BufferHandle, Ticket};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultMode {
    /// The submission's completion reports `Failed(Error::Device)`.
    FailSubmission,
    /// The submission is forwarded (its writes still land — a late result).
    /// The FIRST `wait` on it sleeps for the timeout and reports
    /// `Error::Timeout`; any LATER `wait` returns the real completion, which
    /// carries the old generation and must be rejected as stale. (The
    /// executor drains abandoned tickets before returning, so the runtime's
    /// own guard observes and counts the rejection.)
    Hang,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaultSpec {
    /// Submissions that succeed before the fault triggers (0 = first fails).
    pub after_submissions: u32,
    pub mode: FaultMode,
}

pub struct FaultyDevice {
    inner: Arc<dyn Device>,
    spec: FaultSpec,
    info: DeviceInfo,
    count: AtomicU32,
    failed: Mutex<HashSet<Ticket>>,
    /// Hung tickets whose first `wait` has not happened yet.
    hung: Mutex<Vec<Ticket>>,
    /// Hung tickets already reported as timed out (late results pending).
    timed_out: Mutex<Vec<Ticket>>,
}

impl FaultyDevice {
    pub fn new(inner: Arc<dyn Device>, spec: FaultSpec) -> FaultyDevice {
        let mut info = inner.info().clone();
        info.name = format!("{} [fault-injected]", info.name);
        FaultyDevice {
            inner,
            spec,
            info,
            count: AtomicU32::new(0),
            failed: Mutex::new(HashSet::new()),
            hung: Mutex::new(Vec::new()),
            timed_out: Mutex::new(Vec::new()),
        }
    }

    pub fn wrap(inner: Arc<dyn Device>, spec: FaultSpec) -> Arc<dyn Device> {
        Arc::new(FaultyDevice::new(inner, spec))
    }

    /// Like [`FaultyDevice::wrap`] but keeps the typed handle (for
    /// `release_hung` / `submissions`); coerce a clone to `Arc<dyn Device>`
    /// for the runtime.
    pub fn wrap_typed(inner: Arc<dyn Device>, spec: FaultSpec) -> Arc<FaultyDevice> {
        Arc::new(FaultyDevice::new(inner, spec))
    }

    /// Submissions seen so far.
    pub fn submissions(&self) -> u32 {
        self.count.load(Ordering::SeqCst)
    }

    /// Wait for the real completions of hung submissions that nobody has
    /// collected yet (late results), whether or not they already timed out.
    pub fn release_hung(&self) -> Vec<Completion> {
        let mut tickets: Vec<Ticket> =
            std::mem::take(&mut *self.hung.lock().unwrap_or_else(|e| e.into_inner()));
        tickets.extend(std::mem::take(
            &mut *self.timed_out.lock().unwrap_or_else(|e| e.into_inner()),
        ));
        tickets
            .into_iter()
            .filter_map(|t| self.inner.wait(t, Duration::from_secs(30)).ok())
            .collect()
    }
}

impl Device for FaultyDevice {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }
    fn alloc(&self, bytes: u64) -> Result<BufferHandle> {
        self.inner.alloc(bytes)
    }
    fn free(&self, buf: BufferHandle) -> Result<()> {
        self.inner.free(buf)
    }
    fn write(&self, buf: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        self.inner.write(buf, offset, data)
    }
    fn read(&self, buf: BufferHandle, offset: u64, out: &mut [u8]) -> Result<()> {
        self.inner.read(buf, offset, out)
    }
    fn submit(&self, work: Submission) -> Result<Ticket> {
        let n = self.count.fetch_add(1, Ordering::SeqCst);
        let ticket = self.inner.submit(work)?;
        if n >= self.spec.after_submissions {
            match self.spec.mode {
                FaultMode::FailSubmission => {
                    self.failed
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(ticket);
                }
                FaultMode::Hang => self
                    .hung
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(ticket),
            }
        }
        Ok(ticket)
    }
    fn wait(&self, ticket: Ticket, timeout: Duration) -> Result<Completion> {
        let first_hang = {
            let mut hung = self.hung.lock().unwrap_or_else(|e| e.into_inner());
            match hung.iter().position(|t| *t == ticket) {
                Some(i) => {
                    hung.swap_remove(i);
                    true
                }
                None => false,
            }
        };
        if first_hang {
            self.timed_out
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(ticket);
            std::thread::sleep(timeout);
            return Err(Error::Timeout {
                device: self.info.name.clone(),
                after: timeout,
            });
        }
        let mut c = self.inner.wait(ticket, timeout)?;
        self.timed_out
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|t| *t != ticket);
        if self
            .failed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&ticket)
        {
            c.status = CompletionStatus::Failed(Error::device(&self.info.name, "injected fault"));
        }
        Ok(c)
    }
    fn synchronize(&self) -> Result<()> {
        self.inner.synchronize()
    }
    fn abandon(&self, ticket: Ticket) {
        self.inner.abandon(ticket)
    }
}
