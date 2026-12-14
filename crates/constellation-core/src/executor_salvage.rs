//! Salvage after a fault and safe release of an attempt's buffers.
//!
//! Termination: every pass of the salvage loop either ends it or adds a
//! device to `faulted` (never read from again) or promotes an already
//! faulted device to sticky (never drained again), so the loop runs at
//! most `2 * devices + 1` times even when a device keeps failing the same
//! call (e.g. a host read that returns `OutOfMemory` every time).

use super::super::run::{Ctx, Stop};
use super::{Attempt, Res, fatal};
use crate::error::Error;
use crate::graph::Graph;
use crate::scheduler::Location;
use crate::types::{DeviceId, TensorId};
use std::collections::BTreeSet;
use std::time::Instant;

fn fault_device(f: &Stop) -> Option<(DeviceId, bool)> {
    match f {
        Stop::Fault { device, sticky, .. } => Some((*device, *sticky)),
        Stop::Fatal(_) => None,
    }
}

/// Record fault `f` in `faults`. A device that faults again (or faults
/// sticky after a non-sticky fault) has its first entry promoted to
/// sticky instead of gaining a second entry, so it is quarantined and
/// given up on. Returns false when `f` is not a fault.
fn note_fault(faults: &mut Vec<Stop>, f: Stop) -> bool {
    let Some((dev, _)) = fault_device(&f) else {
        return false;
    };
    let existing = faults
        .iter_mut()
        .find(|x| fault_device(x).is_some_and(|(d, _)| d == dev));
    match existing {
        Some(Stop::Fault { sticky, .. }) => *sticky = true,
        _ => faults.push(f),
    }
    true
}

impl Attempt<'_> {
    /// After a fault: give up on sticky-faulted devices (abandon their
    /// in-flight tickets, defer their buffers), finish in-flight work on
    /// the others, and download every surviving tensor the residual graph
    /// will need from devices that have NOT faulted. Further faults found
    /// here are merged into `faults`. Returns a fatal error met while
    /// salvaging (buffers are still released safely first).
    pub(crate) fn salvage(
        &mut self,
        ctx: &mut Ctx,
        original: &Graph,
        faults: &mut Vec<Stop>,
    ) -> Option<Error> {
        let mut done: BTreeSet<DeviceId> = BTreeSet::new();
        let mut fatal_err = None;
        let sticky = loop {
            let faulted: BTreeSet<DeviceId> = faults
                .iter()
                .filter_map(fault_device)
                .map(|f| f.0)
                .collect();
            let sticky: BTreeSet<DeviceId> = faults
                .iter()
                .filter_map(fault_device)
                .filter(|f| f.1)
                .map(|f| f.0)
                .collect();
            for &f in &sticky {
                if done.insert(f) {
                    self.give_up(ctx, f);
                }
            }
            // Non-sticky (OOM) devices are still drained: their queued
            // work is valid and must finish before buffers are freed.
            let healthy: Vec<DeviceId> = self
                .inflight
                .keys()
                .copied()
                .filter(|d| !sticky.contains(d))
                .collect();
            let mut new_fault = None;
            for d in healthy {
                if let Err(e) = self.drain_device(ctx, d) {
                    new_fault = Some(e);
                    break;
                }
            }
            if new_fault.is_none() {
                new_fault = self.download_needed(ctx, original, &faulted).err();
            }
            match new_fault {
                Some(Stop::Fatal(e)) => {
                    fatal_err = Some(e);
                    break sticky;
                }
                Some(f) => {
                    note_fault(faults, f);
                }
                None => break sticky,
            }
        };
        for f in self.release(ctx, &sticky) {
            match f {
                Stop::Fatal(e) => {
                    fatal_err.get_or_insert(e);
                }
                f => {
                    note_fault(faults, f);
                }
            }
        }
        fatal_err
    }

    /// Abandon `f`'s in-flight tickets and invalidate its copies.
    fn give_up(&mut self, ctx: &mut Ctx, f: DeviceId) {
        if let Some(q) = self.inflight.remove(&f)
            && let Ok(dev) = ctx.dev(f)
        {
            for p in q {
                dev.abandon(p.ticket);
                ctx.abandoned.push((f, p.ticket));
            }
        }
        self.copies.retain(|(_, d), _| *d != f);
    }

    /// Download what the residual graph needs, reading only from devices
    /// outside `faulted` (a faulted device is never read again in this
    /// attempt, so a repeating read error cannot loop).
    fn download_needed(
        &mut self,
        ctx: &mut Ctx,
        original: &Graph,
        faulted: &BTreeSet<DeviceId>,
    ) -> Res<()> {
        let mut avail: BTreeSet<TensorId> = ctx.host.keys().copied().collect();
        // Only confirmed copies (producer completion checked and Ok).
        let resident: Vec<(TensorId, DeviceId)> = self
            .copies
            .iter()
            .filter(|(k, v)| v.is_none() && !faulted.contains(&k.1))
            .map(|(k, _)| *k)
            .collect();
        for (t, _) in &resident {
            avail.insert(self.orig(*t));
        }
        let (rg, map) = original.residual(&avail).map_err(fatal)?;
        for &rt in &rg.inputs {
            let Some(orig) = map.original_tensor(rt) else {
                continue;
            };
            if ctx.host.contains_key(&orig) {
                continue;
            }
            let Some(&(t, d)) = resident.iter().find(|(t, _)| self.orig(*t) == orig) else {
                continue;
            };
            let t0 = Instant::now();
            let v = self.read_copy(ctx, t, d)?;
            let bytes = self.graph.tensor(t).bytes();
            ctx.record_move(
                orig,
                Location::Device(d),
                Location::Host,
                bytes,
                t0.elapsed().as_secs_f64(),
            );
            ctx.host.insert(orig, v);
        }
        Ok(())
    }

    /// Free healthy devices' buffers; defer the sticky-faulted ones'.
    /// Never frees a buffer an in-flight submission may still use: every
    /// other device's queue is drained first, and a device whose drain
    /// fails or times out has its remaining tickets abandoned and its
    /// buffers deferred (freed by `drain` once the late completions land).
    /// Returns every stop met while draining -- device faults, so the
    /// caller quarantines those devices (and retires their generation),
    /// and `Stop::Fatal` errors, which the caller surfaces as the run
    /// error -- instead of silently dropping any of them.
    pub(crate) fn release(&mut self, ctx: &mut Ctx, sticky: &BTreeSet<DeviceId>) -> Vec<Stop> {
        let mut unsafe_devs: BTreeSet<DeviceId> = sticky.clone();
        let mut met = Vec::new();
        let pending: Vec<DeviceId> = self
            .inflight
            .iter()
            .filter(|(d, q)| !q.is_empty() && !sticky.contains(d))
            .map(|(d, _)| *d)
            .collect();
        for d in pending {
            if let Err(e) = self.drain_device(ctx, d) {
                unsafe_devs.insert(d);
                met.push(e);
            }
        }
        for d in unsafe_devs.clone() {
            if self.inflight.get(&d).is_some_and(|q| !q.is_empty()) {
                self.give_up(ctx, d);
            }
        }
        // Sticky devices already gave up; a device drained cleanly has an
        // empty queue. Any device that still had tickets is in unsafe_devs.
        for ((d, _), b) in self.bufs.drain() {
            if unsafe_devs.contains(&d) {
                ctx.deferred.push((d, b));
            } else if let Ok(dev) = ctx.dev(d) {
                let _ = dev.free(b);
            }
        }
        self.copies.clear();
        self.bound.clear();
        self.fence.clear();
        met
    }
}
