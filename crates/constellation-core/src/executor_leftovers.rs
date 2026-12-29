//! Work that outlives a run: tickets abandoned at quarantine whose late
//! completions had not arrived when the run returned, and the device
//! buffers those tickets may still use. Kept by the [`super::Executor`]
//! across runs and retried at the start of every run and on restore, so a
//! hung device's buffers are freed once its work finally comes back.

use super::run::may_hold_memory;
use crate::device::Device;
use crate::types::{BufferHandle, DeviceId, Ticket};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

#[derive(Default)]
pub(crate) struct Leftovers {
    pub abandoned: Vec<(Arc<dyn Device>, DeviceId, Ticket)>,
    pub deferred: Vec<(Arc<dyn Device>, DeviceId, BufferHandle)>,
}

impl std::fmt::Debug for Leftovers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Leftovers")
            .field("abandoned", &self.abandoned.len())
            .field("deferred", &self.deferred.len())
            .finish()
    }
}

impl Leftovers {
    pub fn is_empty(&self) -> bool {
        self.abandoned.is_empty() && self.deferred.is_empty()
    }

    /// Wait (up to `timeout` each) for the abandoned tickets; a ticket that
    /// completed (or that the backend no longer knows) is dropped; one that
    /// times out or reports a device fault stays outstanding. Then free
    /// the deferred buffers of every device with nothing outstanding; one
    /// whose `free` fails on the device stays deferred, with that device's
    /// later ones. Returns the number of buffers freed.
    pub fn retry(&mut self, timeout: Duration) -> usize {
        let mut outstanding: BTreeSet<DeviceId> = BTreeSet::new();
        let abandoned = std::mem::take(&mut self.abandoned);
        for (dev, d, t) in abandoned {
            if outstanding.contains(&d) {
                // Queue order: a later ticket cannot finish first.
                self.abandoned.push((dev, d, t));
                continue;
            }
            // Still running (or the device is lost): keep its buffers.
            if let Err(e) = dev.wait(t, timeout)
                && may_hold_memory(&e)
            {
                outstanding.insert(d);
                self.abandoned.push((dev, d, t));
            }
        }
        let mut freed = 0;
        let deferred = std::mem::take(&mut self.deferred);
        for (dev, d, b) in deferred {
            if outstanding.contains(&d) {
                self.deferred.push((dev, d, b));
                continue;
            }
            match dev.free(b) {
                Ok(()) => freed += 1,
                Err(e) if may_hold_memory(&e) => {
                    outstanding.insert(d);
                    self.deferred.push((dev, d, b));
                }
                // Unknown buffer: nothing left to free.
                Err(_) => {}
            }
        }
        freed
    }
}
