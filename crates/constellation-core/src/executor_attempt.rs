//! One execution attempt: a (possibly residual) graph, its plan and memory
//! plan, run across devices with explicit transfers and slot release
//! fences. A device fault stops the attempt; [`Attempt::salvage`] then
//! collects every still-valid tensor on healthy devices to the host so the
//! outer loop can build the residual graph.

use super::run::{Ctx, Stop, classify};
use crate::cost::Prediction;
use crate::device::{CompletionStatus, Launch, Submission, helpers};
use crate::error::Error;
use crate::graph::Graph;
use crate::memory::{MemoryPlan, SlotId};
use crate::scheduler::{Location, Plan};
use crate::types::{BufferHandle, DeviceId, NodeId, TensorId, Ticket};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::time::Instant;

struct Pending {
    ticket: Ticket,
    node: NodeId,
    predicted: Prediction,
    /// Nothing was queued ahead of it at submit time (host time is then
    /// attributable to this launch alone).
    alone: bool,
}

pub(crate) struct Attempt<'g> {
    pub graph: &'g Graph,
    pub plan: &'g Plan,
    pub mem: &'g MemoryPlan,
    /// Current-graph tensor/node index -> original id.
    pub orig_t: Vec<TensorId>,
    pub orig_n: Vec<NodeId>,
    pub number: u32,
    bufs: HashMap<(DeviceId, SlotId), BufferHandle>,
    bound: HashMap<(DeviceId, SlotId), TensorId>,
    fence: HashMap<(DeviceId, SlotId), Vec<Ticket>>,
    /// Resident copies (current ids): `Some(ticket)` while the producer is
    /// pending, `None` once its completion was checked and Ok (or the copy
    /// was written by the host). Only `None` copies are valid data.
    copies: HashMap<(TensorId, DeviceId), Option<Ticket>>,
    inflight: BTreeMap<DeviceId, VecDeque<Pending>>,
}

type Res<T> = std::result::Result<T, Stop>;

fn fatal(e: Error) -> Stop {
    Stop::Fatal(e)
}

impl<'g> Attempt<'g> {
    pub fn new(
        graph: &'g Graph,
        plan: &'g Plan,
        mem: &'g MemoryPlan,
        orig_t: Vec<TensorId>,
        orig_n: Vec<NodeId>,
        number: u32,
    ) -> Attempt<'g> {
        Attempt {
            graph,
            plan,
            mem,
            orig_t,
            orig_n,
            number,
            bufs: HashMap::new(),
            bound: HashMap::new(),
            fence: HashMap::new(),
            copies: HashMap::new(),
            inflight: BTreeMap::new(),
        }
    }

    fn orig(&self, t: TensorId) -> TensorId {
        self.orig_t[t.0 as usize]
    }

    fn slot(&self, d: DeviceId, t: TensorId) -> Res<SlotId> {
        self.mem
            .slot_of(d, t)
            .ok_or_else(|| fatal(Error::Internal(format!("{t} has no slot on {d}"))))
    }

    fn buf(&self, d: DeviceId, s: SlotId) -> Res<BufferHandle> {
        self.bufs
            .get(&(d, s))
            .copied()
            .ok_or_else(|| fatal(Error::Internal(format!("slot {} on {d} unallocated", s.0))))
    }

    /// Allocate every slot of the memory plan.
    pub fn allocate(&mut self, ctx: &mut Ctx) -> Res<()> {
        for (d, pool) in &self.mem.pools {
            let dev = ctx.dev(*d).map_err(fatal)?;
            for s in &pool.slots {
                let b = dev.alloc(s.bytes.max(4)).map_err(|e| classify(*d, e))?;
                self.bufs.insert((*d, s.id), b);
            }
            let st = ctx.stats.entry(*d).or_default();
            st.peak_bytes = st.peak_bytes.max(pool.peak_bytes);
        }
        Ok(())
    }

    /// Wait (in queue order) until `ticket` on `d` has completed.
    fn wait_until(&mut self, ctx: &mut Ctx, d: DeviceId, ticket: Ticket) -> Res<()> {
        let pos = match self.inflight.get(&d) {
            Some(q) => q.iter().position(|p| p.ticket == ticket),
            None => None,
        };
        let Some(pos) = pos else { return Ok(()) };
        for _ in 0..=pos {
            self.wait_front(ctx, d)?;
        }
        Ok(())
    }

    fn wait_front(&mut self, ctx: &mut Ctx, d: DeviceId) -> Res<()> {
        let Some(p) = self.inflight.get(&d).and_then(|q| q.front()) else {
            return Ok(());
        };
        let (ticket, node, predicted, alone) = (p.ticket, p.node, p.predicted, p.alone);
        let dev = ctx.dev(d).map_err(fatal)?;
        // A timeout leaves the ticket queued so it is abandoned later.
        let c = dev
            .wait(ticket, ctx.cfg.timeout)
            .map_err(|e| classify(d, e))?;
        if let Some(q) = self.inflight.get_mut(&d) {
            q.pop_front();
        }
        let output = self.graph.node(node).output;
        let checked = ctx.guard.check(d, &c);
        if checked.is_err() || matches!(c.status, CompletionStatus::Failed(_)) {
            // This launch and every later one on `d` (which may have read
            // its garbage) never become valid copies.
            self.copies.retain(|(_, dd), v| *dd != d || v.is_none());
        }
        if let Err(e) = checked {
            if matches!(e, Error::StaleGeneration { .. }) {
                ctx.stale_rejected += 1;
            }
            return Err(Stop::Fault {
                device: d,
                error: e,
                sticky: true,
            });
        }
        if let CompletionStatus::Failed(e) = &c.status {
            let sticky = !e.is_resource_exhaustion();
            return Err(Stop::Fault {
                device: d,
                error: e.clone(),
                sticky,
            });
        }
        if self.copies.get(&(output, d)) == Some(&Some(ticket)) {
            self.copies.insert((output, d), None);
        }
        let actual = c.duration();
        let orig = self.orig_n[node.0 as usize];
        let n = self.graph.node(node);
        if c.device_time.is_some() || alone {
            ctx.cost
                .observe_compute(d, &n.op, self.graph.dims(node), actual);
        }
        ctx.record_node(orig, d, c.generation, predicted, actual, self.number);
        Ok(())
    }

    /// Wait for everything in flight on `d`.
    fn drain_device(&mut self, ctx: &mut Ctx, d: DeviceId) -> Res<()> {
        while self.inflight.get(&d).is_some_and(|q| !q.is_empty()) {
            self.wait_front(ctx, d)?;
        }
        Ok(())
    }

    /// Bind `slot` on `d` to tensor `t`. A host `write` follows when
    /// `host_write`, so the slot's release fence must be waited on first.
    fn rebind(
        &mut self,
        ctx: &mut Ctx,
        d: DeviceId,
        s: SlotId,
        t: TensorId,
        host_write: bool,
    ) -> Res<()> {
        if host_write {
            let fence = self.fence.get(&(d, s)).cloned().unwrap_or_default();
            if let Some(&last) = fence.iter().max() {
                self.wait_until(ctx, d, last)?;
            }
        }
        if let Some(old) = self.bound.insert((d, s), t)
            && old != t
        {
            self.copies.remove(&(old, d));
            self.fence.remove(&(d, s));
        }
        Ok(())
    }

    /// Read a resident copy of `t` from `d` into host memory.
    fn read_copy(&mut self, ctx: &mut Ctx, t: TensorId, d: DeviceId) -> Res<Vec<f32>> {
        if let Some(Some(tk)) = self.copies.get(&(t, d)).copied() {
            self.wait_until(ctx, d, tk)?;
        }
        if self.copies.get(&(t, d)) != Some(&None) {
            return Err(fatal(Error::Internal(format!(
                "{t} on {d} has no confirmed copy"
            ))));
        }
        let s = self.slot(d, t)?;
        let b = self.buf(d, s)?;
        let mut v = vec![0.0f32; self.graph.tensor(t).shape.numel() as usize];
        ctx.dev(d)
            .map_err(fatal)?
            .read(b, 0, helpers::f32_bytes_mut(&mut v))
            .map_err(|e| classify(d, e))?;
        Ok(v)
    }

    /// Make tensor `t` resident on `d` (explicit, priced move).
    fn ensure_on(&mut self, ctx: &mut Ctx, t: TensorId, d: DeviceId) -> Res<()> {
        if self.copies.contains_key(&(t, d)) {
            return Ok(());
        }
        let orig = self.orig(t);
        let bytes = self.graph.tensor(t).bytes();
        let t0 = Instant::now();
        let (from, data) = if let Some(v) = ctx.host.get(&orig) {
            (Location::Host, v.clone())
        } else {
            let src = self
                .copies
                .keys()
                .find(|(x, _)| *x == t)
                .map(|(_, s)| *s)
                .ok_or_else(|| fatal(Error::Internal(format!("{t} is resident nowhere"))))?;
            let v = self.read_copy(ctx, t, src)?;
            ctx.host.insert(orig, v.clone());
            (Location::Device(src), v)
        };
        let s = self.slot(d, t)?;
        self.rebind(ctx, d, s, t, true)?;
        let b = self.buf(d, s)?;
        let t_write = Instant::now();
        ctx.dev(d)
            .map_err(fatal)?
            .write(b, 0, helpers::f32_bytes(&data))
            .map_err(|e| classify(d, e))?;
        // Host-sourced moves are timed from the write only.
        let start = if from == Location::Host { t_write } else { t0 };
        ctx.record_move(
            orig,
            from,
            Location::Device(d),
            bytes,
            start.elapsed().as_secs_f64(),
        );
        self.copies.insert((t, d), None);
        Ok(())
    }

    /// Dispatch node `n` on its planned device.
    fn dispatch(&mut self, ctx: &mut Ctx, n: NodeId) -> Res<()> {
        let d = self.plan.device_of(n);
        let node = self.graph.node(n);
        let mut inputs = Vec::with_capacity(node.inputs.len());
        for &t in &node.inputs {
            self.ensure_on(ctx, t, d)?;
        }
        for &t in &node.inputs {
            let s = self.slot(d, t)?;
            inputs.push((s, self.buf(d, s)?));
        }
        // Same-queue launches are ordered, so rebinding the output slot
        // needs no host-side wait (fence members are earlier on this queue).
        let os = self.slot(d, node.output)?;
        self.rebind(ctx, d, os, node.output, false)?;
        let output = self.buf(d, os)?;
        let generation = ctx.guard.current(d);
        let launch = Launch {
            op: node.op,
            dims: self.graph.dims(n),
            inputs: inputs.iter().map(|(_, b)| *b).collect(),
            output,
        };
        let dev = ctx.dev(d).map_err(fatal)?;
        let ticket = dev
            .submit(Submission {
                generation,
                launches: vec![launch],
            })
            .map_err(|e| classify(d, e))?;
        let predicted = self.plan.placements[n.0 as usize].predicted;
        let q = self.inflight.entry(d).or_default();
        let alone = q.is_empty();
        q.push_back(Pending {
            ticket,
            node: n,
            predicted,
            alone,
        });
        for (s, _) in inputs {
            self.fence.entry((d, s)).or_default().push(ticket);
        }
        self.fence.entry((d, os)).or_default().push(ticket);
        self.copies.insert((node.output, d), Some(ticket));
        let st = ctx.stats.entry(d).or_default();
        st.predicted_busy += predicted.mean;
        Ok(())
    }

    /// Run the attempt to completion: every node, then output downloads.
    pub fn run(&mut self, ctx: &mut Ctx) -> Res<()> {
        self.allocate(ctx)?;
        for &n in &self.plan.dispatch_order {
            self.dispatch(ctx, n)?;
        }
        let devs: Vec<DeviceId> = self.inflight.keys().copied().collect();
        for d in devs {
            self.drain_device(ctx, d)?;
        }
        for &t in &self.graph.outputs {
            let orig = self.orig(t);
            if ctx.host.contains_key(&orig) {
                continue;
            }
            let src = self
                .copies
                .keys()
                .find(|(x, _)| *x == t)
                .map(|(_, s)| *s)
                .ok_or_else(|| fatal(Error::Internal(format!("output {t} not computed"))))?;
            // After the drain above every surviving copy is confirmed.
            let t0 = Instant::now();
            let v = self.read_copy(ctx, t, src)?;
            let bytes = self.graph.tensor(t).bytes();
            ctx.record_move(
                orig,
                Location::Device(src),
                Location::Host,
                bytes,
                t0.elapsed().as_secs_f64(),
            );
            ctx.host.insert(orig, v);
        }
        Ok(())
    }

    /// After a fault: give up on `faulted` devices (abandon their in-flight
    /// tickets, defer their buffers when sticky), finish in-flight work on
    /// the others, and download every surviving tensor the residual graph
    /// will need. Further faults found here are appended to `faults`.
    /// Returns a fatal error met while salvaging (buffers are still
    /// released safely first).
    pub fn salvage(
        &mut self,
        ctx: &mut Ctx,
        original: &Graph,
        faults: &mut Vec<Stop>,
    ) -> Option<Error> {
        let mut sticky: BTreeSet<DeviceId> = BTreeSet::new();
        let mut done: BTreeSet<DeviceId> = BTreeSet::new();
        let mut fatal_err = None;
        loop {
            for f in faults.iter() {
                if let Stop::Fault {
                    device, sticky: s, ..
                } = f
                    && *s
                {
                    sticky.insert(*device);
                }
            }
            for &f in &sticky {
                if done.insert(f) {
                    self.give_up(ctx, f);
                }
            }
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
                new_fault = self.download_needed(ctx, original, &sticky).err();
            }
            match new_fault {
                Some(f @ Stop::Fault { .. }) => faults.push(f),
                Some(Stop::Fatal(e)) => {
                    fatal_err = Some(e);
                    break;
                }
                None => break,
            }
        }
        self.release(ctx, &sticky);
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

    fn download_needed(
        &mut self,
        ctx: &mut Ctx,
        original: &Graph,
        sticky: &BTreeSet<DeviceId>,
    ) -> Res<()> {
        let mut avail: BTreeSet<TensorId> = ctx.host.keys().copied().collect();
        // Only confirmed copies (producer completion checked and Ok).
        let resident: Vec<(TensorId, DeviceId)> = self
            .copies
            .iter()
            .filter(|(k, v)| v.is_none() && !sticky.contains(&k.1))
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
    pub fn release(&mut self, ctx: &mut Ctx, sticky: &BTreeSet<DeviceId>) {
        let mut unsafe_devs: BTreeSet<DeviceId> = sticky.clone();
        let pending: Vec<DeviceId> = self
            .inflight
            .iter()
            .filter(|(d, q)| !q.is_empty() && !sticky.contains(d))
            .map(|(d, _)| *d)
            .collect();
        for d in pending {
            if self.drain_device(ctx, d).is_err() {
                unsafe_devs.insert(d);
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
    }
}
