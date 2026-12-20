//! Device clock state: whether a device has recently been busy long enough
//! to be running at sustained clocks.
//!
//! Measured on M4 (`results_runtime/metal_clock_probe_m4.jsonl`): a 1M-element
//! `add` takes ~0.55 ms on an idle GPU and ~0.118 ms after ~50 ms of sustained
//! load (4.7x). The fast state survives ~10 ms of idle, is mostly gone after
//! 100 ms (the first launch is back at ~0.48 ms) and fully gone by 500 ms. A
//! burst of 40 back-to-back short launches (~22 ms busy) does not reach it;
//! 300 ms of the same launches does. The CPU moves the other way under
//! sustained load (~15-20% slower).
//!
//! [`Heat`] is a leaky integrator over device busy time that reproduces those
//! observations: `h` rises 1:1 with busy seconds (capped at
//! [`HeatParams::cap`]) and leaks at [`HeatParams::leak`] seconds per idle
//! second. A device is [`ClockState::Warm`] while `h >= threshold`.
//!
//! With the default parameters (cap 50 ms, threshold 40 ms, leak 0.2):
//! * cold -> warm after 40 ms of continuous busy;
//! * a short-kernel stream stays cold below ~17% duty cycle (leak/(1+leak));
//! * after saturation, warm for 50 ms of idle, then cold.
//!
//! The parameters are fitted to ONE probe of ONE kernel on ONE machine. They
//! are a hypothesis about the governor, not a reading of it (no OS clock is
//! read), and the same parameters are applied to every device.

use crate::types::Seconds;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use std::time::Instant;

/// Coarse clock state a prediction is conditioned on.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
pub enum ClockState {
    /// Idle long enough that the device is back at its resting clocks.
    #[default]
    Cold,
    /// Recently under sustained load.
    Warm,
}

impl ClockState {
    pub const ALL: [ClockState; 2] = [ClockState::Cold, ClockState::Warm];

    pub fn name(self) -> &'static str {
        match self {
            ClockState::Cold => "cold",
            ClockState::Warm => "warm",
        }
    }
}

/// Integrator parameters (seconds).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeatParams {
    /// Upper bound on accumulated heat.
    pub cap: Seconds,
    /// Warm while heat >= threshold.
    pub threshold: Seconds,
    /// Heat lost per second of idle.
    pub leak: f64,
}

impl Default for HeatParams {
    fn default() -> HeatParams {
        HeatParams {
            cap: 0.050,
            threshold: 0.040,
            leak: 0.2,
        }
    }
}

/// Heat of one device at time `at` (seconds on a caller-chosen clock).
/// The default is a device never seen busy (`at = -inf`), so a first busy
/// interval counts in full whatever the clock's origin.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Heat {
    pub h: Seconds,
    pub at: Seconds,
}

impl Default for Heat {
    fn default() -> Heat {
        Heat {
            h: 0.0,
            at: f64::NEG_INFINITY,
        }
    }
}

impl Heat {
    /// Heat after idling until `t` (no change if `t <= at`).
    pub fn idle_until(self, t: Seconds, p: &HeatParams) -> Heat {
        if t <= self.at {
            return self;
        }
        if self.h <= 0.0 {
            return Heat { h: 0.0, at: t };
        }
        Heat {
            h: (self.h - p.leak * (t - self.at)).max(0.0),
            at: t,
        }
    }

    /// Heat after the device was busy for `busy` seconds ending at `end`:
    /// idle until the busy interval starts, then accumulate.
    pub fn busy(self, busy: Seconds, end: Seconds, p: &HeatParams) -> Heat {
        let busy = busy.max(0.0);
        let start = end - busy;
        let before = self.idle_until(start, p);
        // An interval overlapping the last one only adds its new part.
        let fresh = (end - before.at.max(start)).clamp(0.0, busy);
        Heat {
            h: (before.h + fresh).min(p.cap),
            at: end.max(before.at),
        }
    }

    pub fn state(&self, p: &HeatParams) -> ClockState {
        if self.h >= p.threshold {
            ClockState::Warm
        } else {
            ClockState::Cold
        }
    }

    /// State at time `t` (after idling from `at`).
    pub fn state_at(self, t: Seconds, p: &HeatParams) -> ClockState {
        self.idle_until(t, p).state(p)
    }
}

/// Monotonic seconds since the first call in this process: the shared
/// clock for busy intervals noted by the executor, calibration and heat.
pub fn now() -> Seconds {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_secs_f64()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: f64 = 1e-3;

    fn p() -> HeatParams {
        HeatParams::default()
    }

    /// `n` launches of `busy` each, separated by `gap` idle, from `h0`.
    fn stream(h0: Heat, n: u32, busy: f64, gap: f64) -> Heat {
        let mut h = h0;
        let mut t = if h0.at.is_finite() { h0.at } else { 0.0 };
        for _ in 0..n {
            t += gap + busy;
            h = h.busy(busy, t, &p());
        }
        h
    }

    #[test]
    fn probe_scenarios_are_reproduced() {
        let cold = Heat::default();
        // 40 back-to-back 0.55 ms launches (+0.1 ms host gap): stays cold.
        assert_eq!(
            stream(cold, 40, 0.55 * MS, 0.1 * MS).state(&p()),
            ClockState::Cold
        );
        // 300 ms of the same launches: warm.
        assert_eq!(
            stream(cold, 460, 0.55 * MS, 0.1 * MS).state(&p()),
            ClockState::Warm
        );
        // Launches 5 ms apart never warm up.
        assert_eq!(
            stream(cold, 400, 0.55 * MS, 5.0 * MS).state(&p()),
            ClockState::Cold
        );
        // 50 ms of continuous load: warm.
        let hot = cold.busy(50.0 * MS, 50.0 * MS, &p());
        assert_eq!(hot.state(&p()), ClockState::Warm);
        // ...survives 10 ms idle, gone after 100 ms and 500 ms.
        let end = hot.at;
        assert_eq!(hot.state_at(end + 10.0 * MS, &p()), ClockState::Warm);
        assert_eq!(hot.state_at(end + 100.0 * MS, &p()), ClockState::Cold);
        assert_eq!(hot.state_at(end + 500.0 * MS, &p()), ClockState::Cold);
    }

    #[test]
    fn heat_is_capped_and_never_negative() {
        let h = Heat::default().busy(10.0, 10.0, &p());
        assert!((h.h - p().cap).abs() < 1e-12);
        let h = h.idle_until(1e6, &p());
        assert_eq!(h.h, 0.0);
        // Time going backwards is ignored.
        assert_eq!(h.idle_until(0.0, &p()), h);
    }

    #[test]
    fn overlapping_busy_intervals_count_once() {
        let a = Heat::default().busy(0.020, 0.020, &p());
        // Same interval reported again (e.g. pipelined completions).
        let b = a.busy(0.020, 0.020, &p());
        assert!((b.h - a.h).abs() < 1e-12);
        // Half-overlapping: only the new 10 ms count.
        let c = a.busy(0.020, 0.030, &p());
        assert!((c.h - 0.030).abs() < 1e-12);
    }

    #[test]
    fn first_busy_interval_counts_in_full_near_the_clock_origin() {
        // Busy for 50 ms ending 1 ms after the clock origin.
        let h = Heat::default().busy(0.050, 0.001, &p());
        assert!((h.h - 0.050).abs() < 1e-12, "{h:?}");
        assert_eq!(h.state(&p()), ClockState::Warm);
    }

    #[test]
    fn now_is_monotonic() {
        let a = now();
        let b = now();
        assert!(b >= a);
    }
}
