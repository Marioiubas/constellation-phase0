//! Offload admission: the Phase 0 net-margin rule
//!
//! ```text
//! admit  <=>  LCB( T_saved - T_secondary - T_transfer - T_sync - T_redundant ) > delta
//! ```
//!
//! with the lower confidence bound taken conservatively (component standard
//! deviations add, i.e. no independence assumption: std(sum) <= sum(std)),
//! plus hysteresis: a currently-declined plan must clear `delta + enter`,
//! a currently-admitted one stays while it clears `delta`. The rule never
//! admits with LCB <= delta.
//!
//! Terms, for a heterogeneous plan P vs. the single-device baseline B
//! (identity: `net_mean == B.makespan - P.makespan`, see `scheduler`):
//! * `t_saved`     — B's predicted makespan minus P's primary-device compute
//!   on P's critical path.
//! * `t_secondary` — secondary-device compute on P's critical path.
//! * `t_transfer`  — moves (cross-device, uploads, downloads) on the path.
//! * `t_sync`      — per-submission fence/commit overheads, queue waits and
//!   idle slack on the path.
//! * `t_redundant` — duplicated work: a graph input uploaded to more than
//!   one device, recomputed nodes.

use crate::cost::Prediction;
use crate::types::Seconds;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct OffloadCandidate {
    pub t_saved: Prediction,
    pub t_secondary: Prediction,
    pub t_transfer: Prediction,
    pub t_sync: Prediction,
    pub t_redundant: Prediction,
}

impl OffloadCandidate {
    /// Mean net margin.
    pub fn net_mean(&self) -> Seconds {
        self.t_saved.mean
            - self.t_secondary.mean
            - self.t_transfer.mean
            - self.t_sync.mean
            - self.t_redundant.mean
    }
    /// Conservative std of the net margin (sum of component stds).
    pub fn net_std(&self) -> Seconds {
        self.t_saved.std
            + self.t_secondary.std
            + self.t_transfer.std
            + self.t_sync.std
            + self.t_redundant.std
    }
    pub fn net_lcb(&self, z: f64) -> Seconds {
        self.net_mean() - z * self.net_std()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdmissionPolicy {
    /// Required margin in seconds (delta > 0).
    pub delta: Seconds,
    /// One-sided z for the lower bound (1.645 = 95%).
    pub z: f64,
    /// Extra margin a declined plan must clear to become admitted.
    pub enter_margin: Seconds,
}

impl Default for AdmissionPolicy {
    fn default() -> Self {
        AdmissionPolicy {
            delta: 50e-6,
            z: 1.645,
            enter_margin: 25e-6,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionReason {
    /// LCB cleared the threshold.
    Admitted,
    /// LCB <= delta.
    BelowDelta,
    /// delta < LCB <= delta + enter_margin while previously declined.
    Hysteresis,
    /// Only one usable device, nothing to offload to.
    SingleDevice,
    /// Caller forced a placement (tests, pinned nodes).
    Forced,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdmissionDecision {
    pub admitted: bool,
    pub reason: DecisionReason,
    pub net_mean: Seconds,
    pub net_lcb: Seconds,
    pub threshold: Seconds,
    pub candidate: OffloadCandidate,
}

impl AdmissionPolicy {
    /// Evaluate a candidate. `previously_admitted` drives hysteresis.
    pub fn evaluate(&self, c: &OffloadCandidate, previously_admitted: bool) -> AdmissionDecision {
        let lcb = c.net_lcb(self.z);
        let threshold = if previously_admitted {
            self.delta
        } else {
            self.delta + self.enter_margin
        };
        // Written positively: a non-finite bound (NaN/inf from a poisoned
        // fit) never admits.
        let above_delta = lcb.is_finite() && lcb > self.delta;
        let (admitted, reason) = if !above_delta {
            (false, DecisionReason::BelowDelta)
        } else if lcb > threshold {
            (true, DecisionReason::Admitted)
        } else {
            (false, DecisionReason::Hysteresis)
        };
        AdmissionDecision {
            admitted,
            reason,
            net_mean: c.net_mean(),
            net_lcb: lcb,
            threshold,
            candidate: *c,
        }
    }

    /// A decision record for cases where the rule was not consulted.
    pub fn fixed(&self, admitted: bool, reason: DecisionReason) -> AdmissionDecision {
        AdmissionDecision {
            admitted,
            reason,
            net_mean: 0.0,
            net_lcb: 0.0,
            threshold: self.delta,
            candidate: OffloadCandidate::default(),
        }
    }
}
