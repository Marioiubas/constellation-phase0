//! Ticket table: completions posted by the device's worker thread and
//! awaited (with a real deadline) by `Device::wait`.
//!
//! `submit` validates a submission, hands it to the worker thread over a
//! channel and returns at once; the worker launches the kernels on the
//! device's compute stream, waits for its end event and posts the
//! `Completion` here. `wait` blocks on a `Condvar` until the completion is
//! posted or the deadline passes (`Error::Timeout`); a timed-out ticket
//! stays registered so a later `wait` still returns its (stale) completion.

use constellation_core::{Completion, Error, Result, Ticket};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Default)]
struct State {
    next: u64,
    /// Submitted, not yet completed.
    pending: BTreeSet<Ticket>,
    /// Completed, not yet collected by `wait`.
    done: BTreeMap<Ticket, Completion>,
    /// Given up on by the executor (bookkeeping only).
    abandoned: BTreeSet<Ticket>,
}

/// Thread-safe ticket registry shared by the device and its worker.
#[derive(Default)]
pub struct TicketTable {
    state: Mutex<State>,
    cv: Condvar,
}

/// Upper bound on completions kept for abandoned tickets that nobody waits
/// for; the oldest are dropped beyond it (the executor only ever re-waits
/// the few most recent abandoned tickets when draining).
const MAX_ABANDONED_DONE: usize = 4096;

impl TicketTable {
    pub fn new() -> TicketTable {
        TicketTable::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Reserve a ticket for a new submission.
    pub fn issue(&self) -> Ticket {
        let mut s = self.lock();
        s.next += 1;
        let t = Ticket(s.next);
        s.pending.insert(t);
        t
    }

    /// Forget a ticket whose submission never reached the worker.
    pub fn cancel(&self, t: Ticket) {
        self.lock().pending.remove(&t);
    }

    /// Post the completion of `t` and wake every waiter.
    pub fn complete(&self, c: Completion) {
        let mut s = self.lock();
        s.pending.remove(&c.ticket);
        if s.done.len() >= MAX_ABANDONED_DONE {
            let oldest = s.done.keys().find(|t| s.abandoned.contains(t)).copied();
            if let Some(t) = oldest {
                s.done.remove(&t);
                s.abandoned.remove(&t);
            }
        }
        s.done.insert(c.ticket, c);
        drop(s);
        self.cv.notify_all();
    }

    pub fn abandon(&self, t: Ticket) {
        self.lock().abandoned.insert(t);
    }

    /// Block until `t` completes or `timeout` passes.
    pub fn wait(&self, t: Ticket, timeout: Duration, device: &str) -> Result<Completion> {
        let deadline = Instant::now().checked_add(timeout);
        let mut s = self.lock();
        loop {
            if let Some(c) = s.done.remove(&t) {
                s.abandoned.remove(&t);
                return Ok(c);
            }
            if !s.pending.contains(&t) {
                return Err(Error::InvalidArgument(format!(
                    "{device}: unknown or already collected ticket {}",
                    t.0
                )));
            }
            let now = Instant::now();
            let remaining = match deadline {
                Some(d) if d > now => d - now,
                Some(_) => {
                    return Err(Error::Timeout {
                        device: device.to_string(),
                        after: timeout,
                    });
                }
                // Overflowing deadline: effectively unbounded.
                None => Duration::from_secs(3600),
            };
            s = self
                .cv
                .wait_timeout(s, remaining)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }

    /// Block until no submission is pending, or `timeout` passes.
    pub fn wait_idle(&self, timeout: Duration, device: &str) -> Result<()> {
        let deadline = Instant::now() + timeout;
        let mut s = self.lock();
        while !s.pending.is_empty() {
            let now = Instant::now();
            if now >= deadline {
                return Err(Error::Timeout {
                    device: device.to_string(),
                    after: timeout,
                });
            }
            s = self
                .cv
                .wait_timeout(s, deadline - now)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use constellation_core::{CompletionStatus, Generation};
    use std::sync::Arc;

    fn done(t: Ticket) -> Completion {
        Completion::new(t, Generation(3), CompletionStatus::Ok, Some(1e-3), 2e-3)
    }

    #[test]
    fn wait_times_out_then_returns_late_completion() {
        let table = Arc::new(TicketTable::new());
        let t = table.issue();
        let err = table.wait(t, Duration::from_millis(20), "dev").unwrap_err();
        assert!(matches!(err, Error::Timeout { .. }));
        table.abandon(t);
        let t2 = table.clone();
        let h = std::thread::spawn(move || t2.complete(done(t)));
        let c = table.wait(t, Duration::from_secs(5), "dev").unwrap();
        h.join().unwrap();
        assert_eq!(c.generation, Generation(3));
        assert!(table.wait(t, Duration::from_millis(1), "dev").is_err());
        table.wait_idle(Duration::from_millis(1), "dev").unwrap();
    }

    #[test]
    fn overflow_drops_the_oldest_abandoned_completion() {
        let table = TicketTable::new();
        let tickets: Vec<Ticket> = (0..=MAX_ABANDONED_DONE).map(|_| table.issue()).collect();
        for &t in &tickets {
            table.abandon(t);
            table.complete(done(t));
        }
        let ms = Duration::from_millis(1);
        assert!(table.wait(tickets[0], ms, "dev").is_err());
        assert!(table.wait(tickets[1], ms, "dev").is_ok());
        assert!(table.wait(tickets[MAX_ABANDONED_DONE], ms, "dev").is_ok());
    }

    #[test]
    fn cancel_and_idle() {
        let table = TicketTable::new();
        let t = table.issue();
        assert!(table.wait_idle(Duration::from_millis(5), "dev").is_err());
        table.cancel(t);
        table.wait_idle(Duration::from_millis(5), "dev").unwrap();
    }
}
