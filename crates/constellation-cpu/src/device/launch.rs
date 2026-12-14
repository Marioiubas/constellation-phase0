//! Execution of one submission's launches on the CPU queue thread
//! (split from `device.rs`).

use super::{Buf, Shared, lock};
use crate::kernels;
use constellation_core::reference::{input_lens, output_len};
use constellation_core::{BufferHandle, Error, Launch, Result, Submission};
use std::sync::Arc;
use std::time::Instant;

pub(super) fn run(sh: &Shared, work: &Submission) -> Result<()> {
    if !sh.latency.is_zero() {
        std::thread::sleep(sh.latency);
    }
    for l in &work.launches {
        let t = Instant::now();
        run_launch(sh, l)?;
        if sh.slowdown > 1.0 {
            let pad = t.elapsed().mul_f64(sh.slowdown - 1.0);
            std::thread::sleep(pad);
        }
    }
    Ok(())
}

fn run_launch(sh: &Shared, l: &Launch) -> Result<()> {
    let lens = input_lens(&l.op, l.dims);
    if l.inputs.len() < lens.len() {
        return Err(Error::InvalidArgument(format!(
            "{}: {} input buffers, expected {}",
            l.kind().name(),
            l.inputs.len(),
            lens.len()
        )));
    }
    let out_len = output_len(&l.op, l.dims);
    // Snapshot the Arcs; the table lock is not held while computing.
    let (ins, out): (Vec<Buf>, Buf) = {
        let t = lock(&sh.bufs);
        let get = |h: BufferHandle| {
            t.map
                .get(&h.0)
                .map(|(b, _)| Arc::clone(b))
                .ok_or_else(|| Error::InvalidArgument(format!("unknown buffer {}", h.0)))
        };
        let ins = l.inputs[..lens.len()]
            .iter()
            .map(|&h| get(h))
            .collect::<Result<Vec<_>>>()?;
        (ins, get(l.output)?)
    };
    let aliased = ins.iter().any(|b| Arc::ptr_eq(b, &out));
    // One read guard per distinct buffer (never two guards on one lock).
    let mut guards: Vec<(Buf, std::sync::RwLockReadGuard<'_, Vec<f32>>)> = Vec::new();
    let input_bufs: Vec<&Buf> = ins.iter().collect();
    let mut idx = Vec::with_capacity(ins.len());
    for b in &input_bufs {
        match guards.iter().position(|(g, _)| Arc::ptr_eq(g, b)) {
            Some(p) => idx.push(p),
            None => {
                let g = b.read().unwrap_or_else(|e| e.into_inner());
                guards.push((Arc::clone(b), g));
                idx.push(guards.len() - 1);
            }
        }
    }
    let mut slices: Vec<&[f32]> = Vec::with_capacity(ins.len());
    for (i, &n) in lens.iter().enumerate() {
        let v: &Vec<f32> = &guards[idx[i]].1;
        if v.len() < n {
            return Err(Error::InvalidArgument(format!(
                "{}: input {i} holds {} elements, needs {n}",
                l.kind().name(),
                v.len()
            )));
        }
        slices.push(&v[..n]);
    }
    if aliased {
        // In-place launch: compute into scratch, release reads, then copy.
        // The output is one of the guarded inputs: check its size BEFORE
        // allocating scratch, so caller-chosen dims can never request a
        // huge allocation (an allocation failure aborts the process).
        let have = guards
            .iter()
            .find(|(g, _)| Arc::ptr_eq(g, &out))
            .map_or(0, |(_, v)| v.len());
        if have < out_len {
            return Err(Error::InvalidArgument(format!(
                "{}: output holds {have} elements, needs {out_len}",
                l.kind().name()
            )));
        }
        let mut tmp: Vec<f32> = Vec::new();
        tmp.try_reserve_exact(out_len)
            .map_err(|_| Error::OutOfMemory {
                device: "cpu".into(),
                requested: out_len as u64 * 4,
            })?;
        tmp.resize(out_len, 0.0);
        kernels::execute(&l.op, l.dims, &slices, &mut tmp, sh.threads)?;
        drop(slices);
        drop(guards);
        let mut o = out.write().unwrap_or_else(|e| e.into_inner());
        if o.len() < out_len {
            return Err(Error::InvalidArgument("output buffer too small".into()));
        }
        o[..out_len].copy_from_slice(&tmp);
        return Ok(());
    }
    let mut o = out.write().unwrap_or_else(|e| e.into_inner());
    if o.len() < out_len {
        return Err(Error::InvalidArgument(format!(
            "{}: output holds {} elements, needs {out_len}",
            l.kind().name(),
            o.len()
        )));
    }
    kernels::execute(&l.op, l.dims, &slices, &mut o[..out_len], sh.threads)
}
