//! Calibration microbenchmarks (see `calibrate` docs).

use super::{CalibrationOptions, DeviceCalibration, OpCalibration};
use crate::clock_state::{self, ClockState};
use crate::cost::{CostModel, LinearFit};
use crate::device::{CompletionStatus, Device, Launch, Submission, helpers};
use crate::error::{Error, Result};
use crate::op::{Dims, Op, OpKind};
use crate::reference;
use crate::registry::DeviceSlot;
use crate::topology::{LinkEstimate, Location, Topology};
use crate::types::{BufferHandle, DeviceId, Generation, Seconds};
use std::time::{Duration, Instant};

/// Row width used to calibrate `SoftmaxRows`.
const SOFTMAX_COLS: u32 = 256;

/// Per-launch deadline during calibration (generous: first launches may
/// compile kernels).
const WAIT: Duration = Duration::from_secs(120);

fn op_of(k: OpKind) -> Op {
    match k {
        OpKind::Fill => Op::Fill { value: 1.0 },
        OpKind::Copy => Op::Copy,
        OpKind::Add => Op::Add,
        OpKind::Mul => Op::Mul,
        OpKind::Scale => Op::Scale { alpha: 0.5 },
        OpKind::Saxpy => Op::Saxpy { alpha: 0.5 },
        OpKind::Relu => Op::Relu,
        OpKind::Matmul => Op::Matmul,
        OpKind::ReduceSum => Op::ReduceSum,
        OpKind::SoftmaxRows => Op::SoftmaxRows,
    }
}

fn dims_for(k: OpKind, opts: &CalibrationOptions) -> Vec<Dims> {
    match k {
        OpKind::Matmul => opts
            .matrix_sizes
            .iter()
            .map(|&s| Dims { m: s, n: s, k: s })
            .collect(),
        // Row softmax over the ELEMENT grid with 256-wide rows (the common
        // shape), not square matrices: squares capped at matrix_sizes left
        // 1M-element softmax extrapolated from <=262K and over-predicted
        // by 18-43% on the M4 CPU.
        OpKind::SoftmaxRows => opts
            .sizes
            .iter()
            .map(|&n| {
                let cols = n.clamp(1, SOFTMAX_COLS);
                Dims {
                    m: (n / cols).max(1),
                    n: cols,
                    k: 1,
                }
            })
            .collect(),
        _ => opts.sizes.iter().map(|&n| Dims { m: 1, n, k: 1 }).collect(),
    }
}

/// Buffers for one (op, dims) benchmark. [`Bufs::close`] frees them and
/// reports a device that fails while doing so; after another error they are
/// freed on drop -- unless a submission using them was abandoned (wait timed
/// out or failed), in which case they are leaked on purpose: the device may
/// still be using them.
struct Bufs<'a> {
    dev: &'a dyn Device,
    list: Vec<BufferHandle>,
    in_use: bool,
}

impl Drop for Bufs<'_> {
    fn drop(&mut self) {
        if self.in_use {
            self.list.clear();
            return;
        }
        for b in self.list.drain(..) {
            let _ = self.dev.free(b);
        }
    }
}

impl<'a> Bufs<'a> {
    fn new(dev: &'a dyn Device) -> Bufs<'a> {
        Bufs {
            dev,
            list: Vec::new(),
            in_use: false,
        }
    }

    /// Free the buffers after a benchmark that went well. A device fault met
    /// here fails the calibration, so the device is quarantined; what is
    /// left is leaked, since calibration keeps no list to retry from.
    fn close(mut self) -> Result<()> {
        while let Some(b) = self.list.pop() {
            if let Err(e) = self.dev.free(b)
                && e.is_device_fault()
            {
                self.in_use = true;
                return Err(e);
            }
        }
        Ok(())
    }

    fn alloc_f32(&mut self, len: usize, seed: u64) -> Result<BufferHandle> {
        let b = self.dev.alloc((len.max(1) * 4) as u64)?;
        self.list.push(b);
        let data = reference::test_data(len, seed);
        self.dev.write(b, 0, helpers::f32_bytes(&data))?;
        Ok(b)
    }
}

/// Submit one launch and wait; returns its duration (device time when
/// available, else host round trip as reported by the backend). On a wait
/// error the ticket is abandoned and `bufs` is marked in use (never freed).
fn run_once(bufs: &mut Bufs<'_>, launch: &Launch) -> Result<Seconds> {
    let dev = bufs.dev;
    let t = dev.submit(Submission {
        generation: Generation::ZERO,
        launches: vec![launch.clone()],
    })?;
    let c = match dev.wait(t, WAIT) {
        Ok(c) => c,
        Err(e) => {
            dev.abandon(t);
            bufs.in_use = true;
            return Err(e);
        }
    };
    match c.status {
        CompletionStatus::Ok => Ok(c.duration()),
        CompletionStatus::Failed(e) => Err(e),
    }
}

/// Edge of the square matmul used to load a device in [`heat`].
const HEAT_N: u32 = 512;

/// Returns (launches, summed launch time in seconds).
pub(crate) fn heat(dev: &dyn Device, dur: Duration) -> Result<(u32, Seconds)> {
    if dur.is_zero() || !dev.supports(OpKind::Matmul) {
        return Ok((0, 0.0));
    }
    let op = Op::Matmul;
    let d = Dims {
        m: HEAT_N,
        n: HEAT_N,
        k: HEAT_N,
    };
    let mut bufs = Bufs::new(dev);
    let mut inputs = Vec::new();
    for (i, len) in reference::input_lens(&op, d).into_iter().enumerate() {
        inputs.push(bufs.alloc_f32(len, 3 + i as u64)?);
    }
    let output = bufs.alloc_f32(reference::output_len(&op, d), 5)?;
    let launch = Launch {
        op,
        dims: d,
        inputs,
        output,
    };
    let t0 = Instant::now();
    let mut n = 0u32;
    let mut busy = 0.0;
    while n == 0 || t0.elapsed() < dur {
        busy += run_once(&mut bufs, &launch)?;
        n += 1;
    }
    bufs.close()?;
    Ok((n, busy))
}

/// [`run_once`], accounting the launch as busy time in `cost` and
/// returning the clock state the device was in when it started.
fn run_noted(
    bufs: &mut Bufs<'_>,
    launch: &Launch,
    cost: &mut dyn CostModel,
    id: DeviceId,
) -> Result<(Seconds, Option<ClockState>)> {
    let t = run_once(bufs, launch)?;
    let end = clock_state::now();
    let hp = cost.heat_params_of(id);
    let st = cost.device_heat(id, end - t).map(|h| h.state(&hp));
    cost.note_busy(id, t, end);
    Ok((t, st))
}

fn observe(
    cost: &mut dyn CostModel,
    id: DeviceId,
    op: &Op,
    d: Dims,
    st: Option<ClockState>,
    t: Seconds,
) {
    match st {
        Some(st) => cost.observe_compute_in(id, op, d, st, t),
        None => cost.observe_compute(id, op, d, t),
    }
}

fn calibrate_op(
    slot: &DeviceSlot,
    cost: &mut dyn CostModel,
    k: OpKind,
    opts: &CalibrationOptions,
) -> Result<OpCalibration> {
    let dev = slot.device.as_ref();
    let op = op_of(k);
    let repeats = opts.repeats.max(1) as usize;
    let mut held_out: Vec<(Dims, Seconds, Option<ClockState>)> = Vec::new();
    let mut samples = 0u32;
    let mut largest_mean = 0.0;
    for d in dims_for(k, opts) {
        let mut bufs = Bufs::new(dev);
        let mut inputs = Vec::new();
        for (i, len) in reference::input_lens(&op, d).into_iter().enumerate() {
            inputs.push(bufs.alloc_f32(len, 7 + i as u64)?);
        }
        let output = bufs.alloc_f32(reference::output_len(&op, d), 99)?;
        let launch = Launch {
            op,
            dims: d,
            inputs,
            output,
        };
        // Warm-up (kernel compile, page-in); its busy time still counts.
        run_noted(&mut bufs, &launch, cost, slot.id)?;
        if opts.heat_ms > 0 {
            let (_, busy) = heat(dev, Duration::from_millis(u64::from(opts.heat_ms)))?;
            cost.note_busy(slot.id, busy, clock_state::now());
        }
        let gap = Duration::from_millis(u64::from(opts.cold_gap_ms));
        let mut times = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            if !gap.is_zero() {
                std::thread::sleep(gap);
            }
            times.push(run_noted(&mut bufs, &launch, cost, slot.id)?);
        }
        bufs.close()?;
        largest_mean = times.iter().map(|x| x.0).sum::<f64>() / times.len() as f64;
        // Last repetition is held out when there is more than one.
        let hold = if times.len() > 1 { times.pop() } else { None };
        for (t, st) in times {
            observe(cost, slot.id, &op, d, st, t);
            samples += 1;
        }
        held_out.extend(hold.map(|(t, st)| (d, t, st)));
    }
    let mut ape = 0.0;
    let mut n = 0usize;
    for &(d, actual, st) in &held_out {
        if actual > 0.0 {
            let pred = match st {
                Some(st) => cost.predict_compute_in(slot.id, &op, d, st).mean,
                None => cost.predict_compute(slot.id, &op, d).mean,
            };
            ape += ((pred - actual) / actual).abs();
            n += 1;
        }
    }
    for (d, actual, st) in held_out {
        observe(cost, slot.id, &op, d, st, actual);
        samples += 1;
    }
    Ok(OpCalibration {
        op: k,
        samples,
        largest_mean,
        holdout_mape: if n > 0 { ape / n as f64 } else { 0.0 },
    })
}

fn fitted_link(fit: &LinearFit, prior: LinkEstimate, largest: (u64, Seconds)) -> LinkEstimate {
    let (latency, bandwidth) = match fit.solve() {
        Some((a, b, _)) if b > 0.0 => (a, 1.0 / b),
        _ if largest.1 > 0.0 => (0.0, largest.0 as f64 / largest.1),
        _ => (prior.latency, prior.bandwidth),
    };
    LinkEstimate {
        kind: prior.kind,
        bandwidth,
        latency,
        measured: true,
    }
}

/// Measure h2d (`write`) and d2h (`read`) over the transfer sizes.
fn calibrate_links(
    slot: &DeviceSlot,
    topo: &mut Topology,
    cost: &mut dyn CostModel,
    opts: &CalibrationOptions,
) -> Result<(LinkEstimate, LinkEstimate)> {
    let dev = slot.device.as_ref();
    let here = Location::Device(slot.id);
    let max = opts
        .transfer_sizes
        .iter()
        .copied()
        .max()
        .unwrap_or(4096)
        .max(4);
    let mut bufs = Bufs::new(dev);
    let buf = dev.alloc(max)?;
    bufs.list.push(buf);
    let host = vec![0u8; max as usize];
    let mut back = vec![0u8; max as usize];
    let (mut up, mut down) = (LinearFit::default(), LinearFit::default());
    let (mut up_l, mut down_l) = ((0u64, 0.0), (0u64, 0.0));
    let reps = opts.repeats.max(1);
    for &bytes in &opts.transfer_sizes {
        let n = bytes.min(max) as usize;
        // Warm-up both directions.
        dev.write(buf, 0, &host[..n])?;
        dev.read(buf, 0, &mut back[..n])?;
        for _ in 0..reps {
            let pred = cost.predict_move(topo, Location::Host, here, n as u64).mean;
            let t0 = Instant::now();
            dev.write(buf, 0, &host[..n])?;
            let w = t0.elapsed().as_secs_f64();
            cost.observe_move(Location::Host, here, n as u64, pred, w);
            up.add_rel(n as f64, w);
            let pred = cost.predict_move(topo, here, Location::Host, n as u64).mean;
            let t0 = Instant::now();
            dev.read(buf, 0, &mut back[..n])?;
            let r = t0.elapsed().as_secs_f64();
            cost.observe_move(here, Location::Host, n as u64, pred, r);
            down.add_rel(n as f64, r);
            if n as u64 >= up_l.0 {
                up_l = (n as u64, w);
                down_l = (n as u64, r);
            }
        }
    }
    bufs.close()?;
    let td = topo
        .device_mut(slot.id)
        .ok_or_else(|| Error::InvalidArgument(format!("{} not in topology", slot.id)))?;
    td.h2d = fitted_link(&up, td.h2d, up_l);
    td.d2h = fitted_link(&down, td.d2h, down_l);
    Ok((td.h2d, td.d2h))
}

/// Per-submission round trip of a minimal launch (fill of one element).
fn calibrate_sync(slot: &DeviceSlot, cost: &mut dyn CostModel, reps: u32) -> Result<Seconds> {
    let dev = slot.device.as_ref();
    if !dev.supports(OpKind::Fill) {
        return Ok(0.0);
    }
    let mut bufs = Bufs::new(dev);
    let out = bufs.alloc_f32(1, 1)?;
    let launch = Launch {
        op: Op::Fill { value: 0.0 },
        dims: Dims { m: 1, n: 1, k: 1 },
        inputs: Vec::new(),
        output: out,
    };
    run_noted(&mut bufs, &launch, cost, slot.id)?;
    let reps = reps.max(3);
    let mut total = 0.0;
    for _ in 0..reps {
        let t0 = Instant::now();
        run_noted(&mut bufs, &launch, cost, slot.id)?;
        let t = t0.elapsed().as_secs_f64();
        cost.observe_sync(slot.id, t);
        total += t;
    }
    bufs.close()?;
    Ok(total / reps as f64)
}

pub(crate) fn calibrate_device(
    slot: &DeviceSlot,
    topo: &mut Topology,
    cost: &mut dyn CostModel,
    opts: &CalibrationOptions,
) -> Result<DeviceCalibration> {
    let mut ops = Vec::new();
    for k in OpKind::ALL {
        if !slot.device.supports(k) || (!opts.ops.is_empty() && !opts.ops.contains(&k)) {
            continue;
        }
        ops.push(calibrate_op(slot, cost, k, opts)?);
    }
    let (h2d, d2h) = calibrate_links(slot, topo, cost, opts)?;
    let sync = calibrate_sync(slot, cost, opts.repeats)?;
    Ok(DeviceCalibration {
        device: slot.id,
        ops,
        h2d,
        d2h,
        sync,
    })
}
