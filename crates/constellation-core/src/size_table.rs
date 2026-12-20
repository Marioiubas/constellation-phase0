//! Per-size measured-time table for one (device, op): the piecewise model
//! the cost estimator prefers over a single global line.
//!
//! Real kernels are not linear in work across a 1000x size range: small
//! sizes sit on a launch floor and mid sizes cross cache-capacity
//! transitions. One line per op cannot represent both, which left a
//! systematic 10-30% CPU under-prediction at 1M elements on M4.
//!
//! Samples are bucketed on a log grid (`BUCKETS_PER_OCTAVE` per doubling of
//! the work feature). Each bucket keeps its most recent `KEEP` durations;
//! the bucket value is their 20%-trimmed mean (robust to the outlier spikes
//! seen on GPU timings, and the expected duration when the distribution is
//! bimodal, as idle-CPU timings on M4 are: ~2 ms or ~8 ms for one 512^3
//! matmul; a median there follows whichever mode has the majority). The
//! relative spread is the larger of the log-space MAD and the trimmed
//! samples' coefficient of variation. Prediction:
//! * inside the measured range: linear interpolation in work between the
//!   neighbouring buckets' values;
//! * above it: linear continuation from the largest bucket with the slope
//!   supplied by the caller (the global fit), else proportional scaling;
//! * below it: the smallest bucket's value (launch floor; time does not
//!   shrink below the per-launch cost).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};

/// Grid resolution: 4 buckets per doubling (~19% wide).
pub const BUCKETS_PER_OCTAVE: f64 = 4.0;
/// Most recent samples kept per bucket.
pub const KEEP: usize = 32;
/// Fraction of a bucket's samples dropped at EACH end before averaging.
pub const TRIM: f64 = 0.2;
/// Cap on distinct buckets per table (a new size beyond it is ignored).
pub const MAX_BUCKETS: usize = 128;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Bucket {
    /// Sum of ln(x) and count, for the bucket's representative size.
    sum_lnx: f64,
    n: u32,
    /// Most recent ln(duration) samples.
    lny: VecDeque<f64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SizeTable {
    buckets: BTreeMap<i32, Bucket>,
}

/// One table point: (ln size, ln bucket duration, relative spread).
#[derive(Debug, Clone, Copy)]
struct Point {
    lnx: f64,
    lny: f64,
    rel_sd: f64,
}

fn key(x: f64) -> i32 {
    (x.max(1.0).log2() * BUCKETS_PER_OCTAVE).round() as i32
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

impl Bucket {
    fn point(&self) -> Option<Point> {
        if self.n == 0 || self.lny.is_empty() {
            return None;
        }
        let mut v: Vec<f64> = self.lny.iter().copied().collect();
        let med = median(&mut v);
        let mut dev: Vec<f64> = v.iter().map(|y| (y - med).abs()).collect();
        // 1.4826 * MAD estimates the std of ln(y) ~ relative std of y.
        let mad_sd = 1.4826 * median(&mut dev);
        // `v` is sorted by `median`. Trim TRIM of the samples at each end.
        let cut = (v.len() as f64 * TRIM).floor() as usize;
        let kept: Vec<f64> = v[cut..v.len() - cut].iter().map(|l| l.exp()).collect();
        let mean = kept.iter().sum::<f64>() / kept.len() as f64;
        let var = kept.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / kept.len() as f64;
        Some(Point {
            lnx: self.sum_lnx / f64::from(self.n),
            lny: mean.ln(),
            rel_sd: mad_sd.max(var.sqrt() / mean),
        })
    }
}

impl SizeTable {
    /// Record a duration `y` (seconds) at work feature `x`. Non-positive or
    /// non-finite values are ignored.
    pub fn add(&mut self, x: f64, y: f64) {
        if !(x.is_finite() && y.is_finite() && x > 0.0 && y > 0.0) {
            return;
        }
        let k = key(x);
        if !self.buckets.contains_key(&k) && self.buckets.len() >= MAX_BUCKETS {
            return;
        }
        let b = self.buckets.entry(k).or_default();
        b.sum_lnx += x.ln();
        b.n = b.n.saturating_add(1);
        b.lny.push_back(y.ln());
        while b.lny.len() > KEEP {
            b.lny.pop_front();
        }
    }

    /// Number of distinct size buckets.
    pub fn len(&self) -> usize {
        self.buckets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buckets.is_empty()
    }

    fn points(&self) -> Vec<Point> {
        let mut p: Vec<Point> = self.buckets.values().filter_map(Bucket::point).collect();
        p.sort_by(|a, b| a.lnx.total_cmp(&b.lnx));
        p
    }

    /// Whether `x` lies inside the measured range (its own bucket, or
    /// between the smallest and largest measured buckets).
    pub fn covers(&self, x: f64) -> bool {
        if !(x.is_finite() && x > 0.0) {
            return false;
        }
        if self.buckets.contains_key(&key(x)) {
            return true;
        }
        let pts = self.points();
        match (pts.first(), pts.last()) {
            (Some(a), Some(b)) => a.lnx <= x.ln() && x.ln() <= b.lnx,
            _ => false,
        }
    }

    /// Predicted (mean seconds, relative spread) at work `x`, or None when
    /// the table cannot answer (empty, or a single bucket that `x` is not
    /// in). `slope` (seconds per work unit) extends above the range.
    pub fn predict(&self, x: f64, slope: Option<f64>) -> Option<(f64, f64)> {
        if !(x.is_finite() && x > 0.0) {
            return None;
        }
        let pts = self.points();
        let first = *pts.first()?;
        let last = *pts.last()?;
        let lx = x.ln();
        if pts.len() == 1 {
            return (self.buckets.contains_key(&key(x))).then(|| (first.lny.exp(), first.rel_sd));
        }
        if lx <= first.lnx {
            return Some((first.lny.exp(), first.rel_sd));
        }
        if lx >= last.lnx {
            let (xl, yl) = (last.lnx.exp(), last.lny.exp());
            let mean = match slope {
                Some(b) if b.is_finite() && b >= 0.0 => yl + b * (x - xl),
                _ => yl * x / xl,
            };
            return Some((mean, last.rel_sd));
        }
        let i = pts.partition_point(|p| p.lnx <= lx).saturating_sub(1);
        let (a, b) = (pts[i], pts[(i + 1).min(pts.len() - 1)]);
        // Linear in work between the two neighbouring medians: locally,
        // time is close to affine in work. (Log-log interpolation was tried
        // and measured worse on M4: it carries small-size inefficiency into
        // large gaps, e.g. CPU matmul +62..+90% vs -18..+16% linear.)
        let (xa, xb) = (a.lnx.exp(), b.lnx.exp());
        let (ya, yb) = (a.lny.exp(), b.lny.exp());
        let t = if xb > xa { (x - xa) / (xb - xa) } else { 0.0 };
        let mean = ya + t * (yb - ya);
        Some((mean, a.rel_sd.max(b.rel_sd)))
    }
}
