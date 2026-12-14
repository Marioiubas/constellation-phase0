//! Ticket bookkeeping shared by the device front-end and the queue thread
//! (same design as the Vulkan backend's tracker).

use constellation_core::{Completion, Error, Result};
use std::collections::{HashMap, HashSet};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

pub struct Job {
    pub ticket: u64,
    pub work: constellation_core::Submission,
    pub submitted_at: Instant,
}

/// Ticket bookkeeping shared by the device front-end and the worker.
#[derive(Default)]
pub struct Tracker {
    state: Mutex<TrackState>,
    cv: Condvar,
}

#[derive(Default)]
struct TrackState {
    next: u64,
    pending: HashSet<u64>,
    done: HashMap<u64, Completion>,
}

impl Tracker {
    pub fn issue(&self) -> u64 {
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        s.next += 1;
        let t = s.next;
        s.pending.insert(t);
        t
    }

    /// Forget a ticket that never reached the worker (send failed).
    pub fn cancel(&self, t: u64) {
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        s.pending.remove(&t);
        self.cv.notify_all();
    }

    pub fn complete(&self, c: Completion) {
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        s.pending.remove(&c.ticket.0);
        s.done.insert(c.ticket.0, c);
        self.cv.notify_all();
    }

    /// Wait for `t` up to `timeout`; the completion is consumed.
    pub fn wait(&self, device: &str, t: u64, timeout: Duration) -> Result<Completion> {
        // None = no representable deadline (huge timeout): wait in bounded
        // slices forever instead of panicking on Instant overflow.
        let deadline = Instant::now().checked_add(timeout);
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some(c) = s.done.remove(&t) {
                return Ok(c);
            }
            if !s.pending.contains(&t) {
                return Err(Error::InvalidArgument(format!(
                    "{device}: unknown or already-consumed ticket {t}"
                )));
            }
            let slice = match deadline {
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        return Err(Error::Timeout {
                            device: device.to_string(),
                            after: timeout,
                        });
                    }
                    dl - now
                }
                None => Duration::from_secs(3600),
            };
            s = self
                .cv
                .wait_timeout(s, slice)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }

    /// Block until no submission is pending (bounded by `timeout`).
    pub fn drain(&self, device: &str, timeout: Duration) -> Result<()> {
        // None = no representable deadline (huge timeout): wait in bounded
        // slices forever instead of panicking on Instant overflow.
        let deadline = Instant::now().checked_add(timeout);
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        while !s.pending.is_empty() {
            let slice = match deadline {
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        return Err(Error::Timeout {
                            device: device.to_string(),
                            after: timeout,
                        });
                    }
                    dl - now
                }
                None => Duration::from_secs(3600),
            };
            s = self
                .cv
                .wait_timeout(s, slice)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use constellation_core::{CompletionStatus, Generation, Ticket};

    #[test]
    fn tracker_times_out_then_delivers_late_completion() {
        let t = Tracker::default();
        let id = t.issue();
        assert!(matches!(
            t.wait("d", id, Duration::from_millis(5)),
            Err(Error::Timeout { .. })
        ));
        t.complete(Completion::new(
            Ticket(id),
            Generation::ZERO,
            CompletionStatus::Ok,
            None,
            0.0,
        ));
        assert!(t.wait("d", id, Duration::from_millis(5)).unwrap().is_ok());
        // Consumed: a second wait is an argument error, not a hang.
        assert!(matches!(
            t.wait("d", id, Duration::from_millis(5)),
            Err(Error::InvalidArgument(_))
        ));
        assert!(t.drain("d", Duration::from_millis(5)).is_ok());
    }

    #[test]
    fn huge_timeout_does_not_panic() {
        let t = Tracker::default();
        let id = t.issue();
        t.complete(Completion::new(
            Ticket(id),
            Generation::ZERO,
            CompletionStatus::Ok,
            None,
            0.0,
        ));
        assert!(t.wait("d", id, Duration::MAX).unwrap().is_ok());
        assert!(t.drain("d", Duration::MAX).is_ok());
    }
}
