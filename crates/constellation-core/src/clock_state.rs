//! Device clock state: whether a device has recently been busy long enough
//! to be running at sustained clocks, and whether it has idled since.
//!
//! Measured on M4 (`results_runtime/metal_clock_probe_m4.jsonl`,
//! `results_runtime/duty_probe_m4.jsonl`; 1M-element `add` after controlled
//! 512^3 matmul load):
//! * GPU: ~0.50 ms idle vs ~0.12 ms after sustained load. Reliably fast only
//!   after ~300-500 ms of CONTINUOUS load (25-200 ms bursts: either state);
//!   fast after 5-100 ms of idle, mixed at 200 ms, slow from 500 ms. A
//!   100 ms-on / 50 ms-off duty cycle (67%) stays slow: the governor follows
//!   burst length, not average utilisation. (A heavier 1024^3 load reached the
//!   fast state within 50 ms in the first probe: load intensity matters too,
//!   and busy time alone cannot express it.)
//! * CPU: ~1.0 ms after 3 s idle, ~0.12-0.18 ms right after >=50 ms of load,
//!   ~0.30 ms after 5-100 ms idle (a middle level), 0.6-1.2 ms from 200 ms.
//!
//! [`Heat`] is a leaky integrator over busy time: `h` rises 1:1 with busy
//! seconds (capped at [`HeatParams::cap`]) and leaks at [`HeatParams::leak`]
//! per idle second. With `h >= threshold` the device is [`ClockState::Warm`]
//! if it was busy within [`HeatParams::settle`], else [`ClockState::Cooling`];
//! below the threshold it is [`ClockState::Cold`]. Parameters per device kind
//! ([`HeatParams::for_kind`]) are fitted by hand to the probes above: a
//! hypothesis about the governor on ONE machine, not a reading of it (no OS
//! clock is read). [`HeatParams::v1`] is the pass-4 single-probe fit.

use crate::types::{DeviceKind, Seconds};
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
    /// Recently under sustained load, but idle for at least `settle`.
    Cooling,
    /// Under sustained load and busy within `settle`.
    Warm,
}

impl ClockState {
    pub const ALL: [ClockState; 3] = [ClockState::Cold, ClockState::Cooling, ClockState::Warm];

    pub fn name(self) -> &'static str {
        match self {
            ClockState::Cold => "cold",
            ClockState::Cooling => "cooling",
            ClockState::Warm => "warm",
        }
    }

    /// Next state to borrow a prediction from when this one has no data.
    pub fn fallback(self) -> Option<ClockState> {
        match self {
            ClockState::Cooling => Some(ClockState::Warm),
            _ => None,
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
    /// Idle time after which a heated device counts as `Cooling` (infinite:
    /// never).
    #[serde(default = "inf")]
    pub settle: Seconds,
}

fn inf() -> Seconds {
    f64::INFINITY
}

impl Default for HeatParams {
    fn default() -> HeatParams {
        HeatParams::v1()
    }
}

impl HeatParams {
    /// Pass-4 fit to the first Metal probe (cap 50 ms, threshold 40 ms, leak
    /// 0.2, no Cooling state), for every device.
    pub fn v1() -> HeatParams {
        HeatParams {
            cap: 0.050,
            threshold: 0.040,
            leak: 0.2,
            settle: f64::INFINITY,
        }
    }

    /// GPU fit to the duty probe: warm after ~300 ms of continuous load;
    /// after a saturating burst warm through ~200 ms of idle (cap 700 ms,
    /// leak 2/s); 100 ms-on/50 ms-off never accumulates.
    pub fn gpu() -> HeatParams {
        HeatParams {
            cap: 0.700,
            threshold: 0.300,
            leak: 2.0,
            settle: 0.003,
        }
    }

    /// CPU fit to the duty probe: warm after ~40 ms of load; cooling after
    /// 3 ms idle; cold after ~130 ms idle from saturation.
    pub fn cpu() -> HeatParams {
        HeatParams {
            cap: 0.060,
            threshold: 0.040,
            leak: 0.15,
            settle: 0.003,
        }
    }

    pub fn for_kind(kind: DeviceKind) -> HeatParams {
        match kind {
            DeviceKind::Cpu | DeviceKind::Virtual => HeatParams::cpu(),
            _ => HeatParams::gpu(),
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
    /// End of the last busy interval (`-inf`: never busy).
    #[serde(default = "neg_inf")]
    pub last_busy: Seconds,
}

fn neg_inf() -> Seconds {
    f64::NEG_INFINITY
}

impl Default for Heat {
    fn default() -> Heat {
        Heat {
            h: 0.0,
            at: f64::NEG_INFINITY,
            last_busy: f64::NEG_INFINITY,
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
            return Heat {
                h: 0.0,
                at: t,
                ..self
            };
        }
        Heat {
            h: (self.h - p.leak * (t - self.at)).max(0.0),
            at: t,
            ..self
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
            last_busy: end.max(before.last_busy),
        }
    }

    /// State as of `at`.
    pub fn state(&self, p: &HeatParams) -> ClockState {
        if self.h < p.threshold {
            ClockState::Cold
        } else if self.at - self.last_busy >= p.settle {
            ClockState::Cooling
        } else {
            ClockState::Warm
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

    /// Repeat (idle `i`, busy `b`) `n` times from cold; state right after
    /// the last busy interval and after a further short pause.
    fn duty(p: &HeatParams, i: f64, b: f64, n: u32) -> (ClockState, Heat) {
        let mut h = Heat::default();
        let mut t = 0.0;
        for _ in 0..n {
            t += i + b;
            h = h.busy(b, t, p);
        }
        (h.state_at(t + 0.001, p), h)
    }

    #[test]
    fn gpu_params_reproduce_the_duty_probe() {
        let g = HeatParams::gpu();
        let warm = ClockState::Warm;
        // Ramp from cold: 200 ms is not enough, 500 ms is.
        assert_ne!(duty(&g, 3.0, 0.200, 1).0, warm);
        assert_eq!(duty(&g, 3.0, 0.500, 1).0, warm);
        // Duty cycles (idle, load): only 400 ms bursts end warm.
        assert_eq!(duty(&g, 0.250, 0.400, 30).0, warm);
        assert_eq!(duty(&g, 1.000, 0.400, 30).0, warm);
        assert_ne!(duty(&g, 0.250, 0.100, 30).0, warm);
        assert_ne!(duty(&g, 0.050, 0.100, 30).0, warm);
        assert_ne!(duty(&g, 0.050, 0.025, 30).0, warm);
        // Back-to-back 100 ms heats (pass-3 bench) accumulate to warm.
        assert_eq!(duty(&g, 0.002, 0.100, 10).0, warm);
        // Decay after 2 s of load: hot through 100 ms idle, cold by 500.
        let h = Heat::default().busy(2.0, 2.0, &g);
        assert_ne!(h.state_at(2.100, &g), ClockState::Cold);
        assert_eq!(h.state_at(2.500, &g), ClockState::Cold);
        assert_eq!(h.state_at(2.001, &g), warm);
        assert_eq!(h.state_at(2.050, &g), ClockState::Cooling);
    }

    #[test]
    fn cpu_params_reproduce_the_duty_probe() {
        let c = HeatParams::cpu();
        let warm = ClockState::Warm;
        assert_ne!(duty(&c, 3.0, 0.025, 1).0, warm);
        assert_eq!(duty(&c, 3.0, 0.050, 1).0, warm);
        assert_eq!(duty(&c, 0.250, 0.100, 30).0, warm);
        assert_eq!(duty(&c, 0.050, 0.025, 30).0, warm);
        let h = Heat::default().busy(2.0, 2.0, &c);
        assert_eq!(h.state_at(2.020, &c), ClockState::Cooling);
        assert_eq!(h.state_at(2.100, &c), ClockState::Cooling);
        assert_eq!(h.state_at(2.200, &c), ClockState::Cold);
    }

    #[test]
    fn now_is_monotonic() {
        let a = now();
        let b = now();
        assert!(b >= a);
    }
}
