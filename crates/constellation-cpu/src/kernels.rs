//! Multi-threaded CPU kernels for the portable op set.
//!
//! Semantics are exactly those of `constellation_core::reference` (the
//! oracle). Determinism policy:
//!
//! * Elementwise ops, `matmul` and `softmax_rows` compute every output
//!   element with the same operation order as the reference (matmul sums
//!   over `k` in index order; softmax calls `reference::softmax_row`), so
//!   results are bit-identical to the reference for any thread count.
//!   Threads only partition *independent* outputs (rows / ranges).
//! * `reduce_sum` splits the input into fixed blocks of [`REDUCE_BLOCK`]
//!   elements (independent of the thread count), sums each block in `f64`
//!   in index order, then sums the block partials in block order. The
//!   result is therefore bit-identical for every thread count (reproducible
//!   runs), and within `reference::tolerance` of the oracle.
//!
//! Threads are scoped (`std::thread::scope`) per launch; small launches run
//! on the calling thread to avoid spawn overhead.

use constellation_core::op::{Dims, Op};
use constellation_core::reference::{input_lens, output_len, softmax_row};
use constellation_core::{Error, Result};

/// Fixed reduction block (elements). Changing it changes reduce_sum bits.
pub const REDUCE_BLOCK: usize = 1 << 15;

/// Minimum elements per thread for elementwise ops before splitting.
const MIN_ELEMS_PER_THREAD: usize = 1 << 15;
/// Minimum multiply-adds per thread for matmul/softmax before splitting.
const MIN_WORK_PER_THREAD: usize = 1 << 16;

/// Run `op` with up to `threads` worker threads (0 or 1 = single thread).
/// Validates slice lengths like the reference does.
pub fn execute(op: &Op, d: Dims, inputs: &[&[f32]], out: &mut [f32], threads: usize) -> Result<()> {
    check_lengths(op, d, inputs, out)?;
    // Empty output (e.g. matmul/softmax with n == 0): nothing to compute,
    // exactly like the reference (and avoids chunks_mut(0) panicking).
    // ReduceSum always has a 1-element output, so it is never skipped.
    if out.is_empty() {
        return Ok(());
    }
    let t = threads.max(1);
    match *op {
        Op::Fill { value } => par_rows(out, 1, t, MIN_ELEMS_PER_THREAD, |_, o| o.fill(value)),
        Op::Copy => par_rows(out, 1, t, MIN_ELEMS_PER_THREAD, |s, o| {
            o.copy_from_slice(&inputs[0][s..s + o.len()])
        }),
        Op::Add => zip2(inputs, out, t, |a, b| a + b),
        Op::Mul => zip2(inputs, out, t, |a, b| a * b),
        Op::Scale { alpha } => map1(inputs[0], out, t, move |a| alpha * a),
        Op::Saxpy { alpha } => zip2(inputs, out, t, move |x, y| alpha * x + y),
        Op::Relu => map1(inputs[0], out, t, |a| if a > 0.0 { a } else { 0.0 }),
        Op::Matmul => matmul(inputs[0], inputs[1], out, d, t),
        Op::ReduceSum => out[0] = reduce_sum(inputs[0], t),
        Op::SoftmaxRows => softmax_rows(inputs[0], out, d, t),
    }
    Ok(())
}

fn check_lengths(op: &Op, d: Dims, inputs: &[&[f32]], out: &[f32]) -> Result<()> {
    let want = input_lens(op, d);
    if inputs.len() != want.len() || inputs.iter().zip(&want).any(|(a, &w)| a.len() != w) {
        return Err(Error::InvalidArgument(format!(
            "{}: input lengths {:?}, expected {:?}",
            op.kind().name(),
            inputs.iter().map(|a| a.len()).collect::<Vec<_>>(),
            want
        )));
    }
    if out.len() != output_len(op, d) {
        return Err(Error::InvalidArgument(format!(
            "{}: output length {}, expected {}",
            op.kind().name(),
            out.len(),
            output_len(op, d)
        )));
    }
    Ok(())
}

/// Split `out` (viewed as rows of `row_len` items) into at most `threads`
/// contiguous row ranges and call `f(first_item_index, chunk)` on each,
/// in parallel. Runs inline when the work is below `min_items_per_thread`.
pub(crate) fn par_rows<T, F>(
    out: &mut [T],
    row_len: usize,
    threads: usize,
    min_items_per_thread: usize,
    f: F,
) where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    par_rows_split(out, row_len, threads, min_items_per_thread, work_split(), f)
}

fn par_rows_split<T, F>(
    out: &mut [T],
    row_len: usize,
    threads: usize,
    min_items_per_thread: usize,
    split: WorkSplit,
    f: F,
) where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    let row_len = row_len.max(1);
    let rows = out.len() / row_len;
    let by_work = out.len() / min_items_per_thread.max(1);
    let workers = threads.min(rows).min(by_work.max(1)).max(1);
    if workers <= 1 {
        f(0, out);
        return;
    }
    if split == WorkSplit::Dynamic {
        // More chunks than workers; each worker pulls the next one, so
        // faster cores take more of the work.
        let n_chunks = (workers * 4).min(rows);
        let rows_per = rows.div_ceil(n_chunks);
        let chunk = rows_per * row_len;
        let queue = std::sync::Mutex::new(out.chunks_mut(chunk).enumerate().collect::<Vec<_>>());
        let pull = || loop {
            let next = queue.lock().unwrap_or_else(|e| e.into_inner()).pop();
            match next {
                Some((i, c)) => f(i * chunk, c),
                None => return,
            }
        };
        std::thread::scope(|s| {
            for _ in 1..workers {
                s.spawn(|| {
                    qos();
                    pull()
                });
            }
            qos();
            pull();
        });
        return;
    }
    let rows_per = rows.div_ceil(workers);
    let chunk = rows_per * row_len;
    std::thread::scope(|s| {
        let f = &f;
        let mut chunks = out.chunks_mut(chunk).enumerate();
        let first = chunks.next();
        for (i, c) in chunks {
            s.spawn(move || {
                qos();
                f(i * chunk, c)
            });
        }
        if let Some((_, c)) = first {
            f(0, c);
        }
    });
}

/// How a parallel kernel divides its rows among worker threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkSplit {
    /// One contiguous chunk per worker: the launch ends with its slowest
    /// worker (on hybrid CPUs, an efficiency core or a descheduled thread).
    Static,
    /// Four chunks per worker, pulled from a shared queue: faster cores
    /// take more of the work.
    Dynamic,
}

static SPLIT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(1);
static QOS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Process-wide work split for CPU kernels (default [`WorkSplit::Dynamic`]).
pub fn set_work_split(s: WorkSplit) {
    SPLIT.store(
        match s {
            WorkSplit::Static => 0,
            WorkSplit::Dynamic => 1,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
}

pub fn work_split() -> WorkSplit {
    match SPLIT.load(std::sync::atomic::Ordering::Relaxed) {
        0 => WorkSplit::Static,
        _ => WorkSplit::Dynamic,
    }
}

/// Process-wide: run kernel worker threads at user-interactive QoS on
/// macOS (no effect elsewhere). Default off.
pub fn set_high_qos(on: bool) {
    QOS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn qos() {
    #[cfg(target_os = "macos")]
    {
        use libc::qos_class_t::{QOS_CLASS_DEFAULT, QOS_CLASS_USER_INTERACTIVE};
        let class = if QOS.load(std::sync::atomic::Ordering::Relaxed) {
            QOS_CLASS_USER_INTERACTIVE
        } else {
            QOS_CLASS_DEFAULT
        };
        // SAFETY: plain FFI call that only changes the current thread's QoS.
        unsafe {
            libc::pthread_set_qos_class_self_np(class, 0);
        }
    }
}

fn map1(a: &[f32], out: &mut [f32], t: usize, f: impl Fn(f32) -> f32 + Sync) {
    par_rows(out, 1, t, MIN_ELEMS_PER_THREAD, |s, o| {
        for (o, &x) in o.iter_mut().zip(&a[s..]) {
            *o = f(x);
        }
    });
}

fn zip2(inputs: &[&[f32]], out: &mut [f32], t: usize, f: impl Fn(f32, f32) -> f32 + Sync) {
    let (a, b) = (inputs[0], inputs[1]);
    par_rows(out, 1, t, MIN_ELEMS_PER_THREAD, |s, o| {
        for ((o, &x), &y) in o.iter_mut().zip(&a[s..]).zip(&b[s..]) {
            *o = f(x, y);
        }
    });
}

/// `out[m,n] = a[m,k] * b[k,n]`, parallel over output rows. Each element
/// accumulates `a[i,p]*b[p,j]` for p = 0..k in order starting from 0.0,
/// exactly like the reference (bit-identical; Rust does not contract FMA).
fn matmul(a: &[f32], b: &[f32], out: &mut [f32], d: Dims, t: usize) {
    let (k, n) = (d.k as usize, d.n as usize);
    let min_items = (MIN_WORK_PER_THREAD / k.max(1)).max(1);
    par_rows(out, n, t, min_items, |s, o| {
        let row0 = s / n.max(1);
        for (r, orow) in o.chunks_mut(n).enumerate() {
            let i = row0 + r;
            orow.fill(0.0);
            let arow = &a[i * k..(i + 1) * k];
            for (p, &aip) in arow.iter().enumerate() {
                let brow = &b[p * n..(p + 1) * n];
                for (o, &bv) in orow.iter_mut().zip(brow) {
                    *o += aip * bv;
                }
            }
        }
    });
}

/// Deterministic blocked `f64` sum (see module doc).
fn reduce_sum(x: &[f32], t: usize) -> f32 {
    let blocks = x.len().div_ceil(REDUCE_BLOCK);
    let mut partials = vec![0.0f64; blocks];
    // One "item" here is a whole block, so any non-trivial count splits.
    let min_blocks = (MIN_ELEMS_PER_THREAD / REDUCE_BLOCK).max(1);
    par_rows(&mut partials, 1, t, min_blocks, |s, ps| {
        for (bi, p) in ps.iter_mut().enumerate() {
            let start = (s + bi) * REDUCE_BLOCK;
            let end = (start + REDUCE_BLOCK).min(x.len());
            *p = x[start..end].iter().map(|&v| v as f64).sum::<f64>();
        }
    });
    partials.iter().sum::<f64>() as f32
}

/// Row-wise max-subtracted softmax, same operation order as the reference.
fn softmax_rows(a: &[f32], out: &mut [f32], d: Dims, t: usize) {
    let n = d.n as usize;
    par_rows(out, n, t, MIN_WORK_PER_THREAD / 8, |s, o| {
        for (orow, row) in o.chunks_mut(n).zip(a[s..].chunks(n)) {
            softmax_row(row, orow);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPLITS: [WorkSplit; 2] = [WorkSplit::Static, WorkSplit::Dynamic];

    #[test]
    fn par_rows_covers_every_item_once() {
        for split in SPLITS {
            for len in [0usize, 1, 7, 100, 1 << 17] {
                for t in [1usize, 2, 3, 8, 10] {
                    let mut v = vec![0u32; len];
                    par_rows_split(&mut v, 1, t, 4, split, |s, c| {
                        for (i, x) in c.iter_mut().enumerate() {
                            *x += (s + i) as u32 + 1;
                        }
                    });
                    assert!(
                        v.iter().enumerate().all(|(i, &x)| x == i as u32 + 1),
                        "{split:?} len {len} threads {t}"
                    );
                }
            }
        }
    }

    #[test]
    fn par_rows_keeps_rows_whole() {
        for split in SPLITS {
            for rows in [1usize, 3, 50, 97] {
                let n = 13;
                let mut v = vec![usize::MAX; n * rows];
                par_rows_split(&mut v, n, 7, 1, split, |s, c| {
                    assert_eq!(s % n, 0);
                    assert_eq!(c.len() % n, 0);
                    for (i, x) in c.iter_mut().enumerate() {
                        *x = s + i;
                    }
                });
                assert!(
                    v.iter().enumerate().all(|(i, &x)| x == i),
                    "{split:?} rows {rows}"
                );
            }
        }
    }

    #[test]
    fn length_mismatch_is_invalid_argument() {
        let d = Dims { m: 1, n: 4, k: 1 };
        let mut out = vec![0.0; 3];
        let e = execute(&Op::Relu, d, &[&[1.0; 4]], &mut out, 2).unwrap_err();
        assert!(matches!(e, Error::InvalidArgument(_)));
        let mut out = vec![0.0; 4];
        let e = execute(&Op::Add, d, &[&[1.0; 4]], &mut out, 2).unwrap_err();
        assert!(matches!(e, Error::InvalidArgument(_)));
    }

    #[test]
    fn zero_width_matches_reference() {
        use constellation_core::reference;
        let cases: [(Op, Dims); 3] = [
            (Op::Matmul, Dims { m: 3, n: 0, k: 2 }),
            (Op::SoftmaxRows, Dims { m: 3, n: 0, k: 1 }),
            (Op::ReduceSum, Dims { m: 1, n: 0, k: 1 }),
        ];
        for (op, d) in cases {
            let lens = input_lens(&op, d);
            let ins: Vec<Vec<f32>> = lens.iter().map(|&l| vec![1.0; l]).collect();
            let refs: Vec<&[f32]> = ins.iter().map(|v| v.as_slice()).collect();
            let out_len = if matches!(op, Op::ReduceSum) { 1 } else { 0 };
            let mut want = vec![7.0f32; out_len];
            reference::execute(&op, d, &refs, &mut want).unwrap();
            let mut got = vec![7.0f32; out_len];
            execute(&op, d, &refs, &mut got, 4).unwrap();
            assert_eq!(got, want, "{op:?} {d:?}");
        }
    }
}
