//! Ticket bookkeeping: completion handlers publish into a mutex-guarded
//! map and wake waiters through a condvar, so `wait` can honour a deadline
//! without `waitUntilCompleted`.

use constellation_core::{Completion, Error, Generation, Result, Ticket};
use std::collections::HashMap;
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

struct Entry {
    generation: Generation,
    submitted: Instant,
    done: Option<Completion>,
    abandoned: bool,
}

/// Completed-but-abandoned entries kept for late `wait`s before pruning.
const MAX_ABANDONED_DONE: usize = 256;

#[derive(Default)]
pub(crate) struct Tracker {
    inner: Mutex<Inner>,
    cv: Condvar,
}

#[derive(Default)]
struct Inner {
    next: u64,
    entries: HashMap<u64, Entry>,
}

impl Tracker {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        // A poisoned lock only means another thread panicked while holding
        // it; the map itself stays consistent (single-field updates).
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Reserve a ticket for a submission about to be committed.
    pub(crate) fn begin(&self, generation: Generation) -> Ticket {
        let mut g = self.lock();
        g.next += 1;
        let id = g.next;
        g.entries.insert(
            id,
            Entry {
                generation,
                submitted: Instant::now(),
                done: None,
                abandoned: false,
            },
        );
        Ticket(id)
    }

    /// Drop a reserved ticket whose submission never reached the GPU.
    pub(crate) fn cancel(&self, t: Ticket) {
        self.lock().entries.remove(&t.0);
    }

    /// Called from the Metal completion handler.
    pub(crate) fn complete(
        &self,
        t: Ticket,
        status: constellation_core::CompletionStatus,
        device_time: Option<f64>,
    ) {
        let mut g = self.lock();
        if let Some(e) = g.entries.get_mut(&t.0) {
            let host = e.submitted.elapsed().as_secs_f64();
            e.done = Some(Completion::new(t, e.generation, status, device_time, host));
        }
        prune(&mut g);
        drop(g);
        self.cv.notify_all();
    }

    pub(crate) fn abandon(&self, t: Ticket) {
        let mut g = self.lock();
        if let Some(e) = g.entries.get_mut(&t.0) {
            e.abandoned = true;
        }
        prune(&mut g);
    }

    /// Wait for `t` until `timeout` elapses.
    pub(crate) fn wait(&self, device: &str, t: Ticket, timeout: Duration) -> Result<Completion> {
        let deadline = Instant::now().checked_add(timeout);
        let mut g = self.lock();
        loop {
            match g.entries.get(&t.0) {
                None => {
                    return Err(Error::InvalidArgument(format!(
                        "{device}: unknown ticket {}",
                        t.0
                    )));
                }
                Some(e) if e.done.is_some() => {
                    if let Some(done) = g.entries.remove(&t.0).and_then(|e| e.done) {
                        return Ok(done);
                    }
                }
                Some(_) => {}
            }
            let remaining = match deadline {
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        return Err(Error::Timeout {
                            device: device.to_string(),
                            after: timeout,
                        });
                    }
                    d - now
                }
                None => Duration::from_secs(3600),
            };
            g = self
                .cv
                .wait_timeout(g, remaining)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    /// Block until no submission is in flight, up to `timeout`.
    pub(crate) fn drain(&self, device: &str, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        let mut g = self.lock();
        while g.entries.values().any(|e| e.done.is_none()) {
            let now = Instant::now();
            if now >= deadline {
                return Err(Error::Timeout {
                    device: device.to_string(),
                    after: timeout,
                });
            }
            g = self
                .cv
                .wait_timeout(g, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        Ok(())
    }

    /// Number of submissions not yet completed.
    pub(crate) fn in_flight(&self) -> usize {
        self.lock()
            .entries
            .values()
            .filter(|e| e.done.is_none())
            .count()
    }
}

/// Keep at most [`MAX_ABANDONED_DONE`] completed abandoned entries (the
/// oldest tickets go first); they exist only so a late `wait` can still
/// observe the stale completion.
fn prune(g: &mut Inner) {
    let mut stale: Vec<u64> = g
        .entries
        .iter()
        .filter(|(_, e)| e.abandoned && e.done.is_some())
        .map(|(&k, _)| k)
        .collect();
    if stale.len() > MAX_ABANDONED_DONE {
        stale.sort_unstable();
        for k in &stale[..stale.len() - MAX_ABANDONED_DONE] {
            g.entries.remove(k);
        }
    }
}
