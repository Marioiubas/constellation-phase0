#!/usr/bin/env python3
"""SFR boundary-controller simulator (Phase 0, EXP-SFR decline-logic item).

Authorized on DLS-1 closure. Simulates the split-frame boundary controller of
blueprint §20 under the board-ruled objective (erratum E2):

    b* = argmin_b [ max(T_P(b), T_S(b) + T_xfer(b)) + T_composite(b) + T_serial ]

with T_serial (UI, final post, presentation) entirely on the primary. The §20
completion-time equality survives only as the seeding heuristic and as the A/B
comparator this simulator measures it against.

Controller realism: per-macrotile cost histograms with measurement noise, EWMA
smoothing, delayed timestamp readback, clamped boundary movement with a
deadband, and the COUNTERFACTUAL problem handled by a per-class scale-factor
model — the secondary's cost density on the primary's region is never observed;
the controller estimates rho_hat = T_S_measured / predicted and extrapolates.

Admission is NOT decided here: the simulator hands (primary-only, SFR) frame
times to the authoritative decline machinery — randomized paired probes with
arm-level bounded utility, envelope debit, and the fail-closed guard
(decline_policies.policy_probe). Empirical-mixture results may prioritize
candidates but never authorize offload.
"""

import argparse
import json
import os
import numpy as np
import decline_policies as dp
import decline_probe as dpr

TILE = 64
WIDTH = 3840
NT = WIDTH // TILE               # 60 macrotile columns
T_SERIAL = 3.0                   # ms, primary-only tail (post + UI + present)
T_COMP0, T_COMP_TILE = 0.20, 0.005   # composite cost: fixed + per secondary tile
XFER_TILE = 0.02                 # ms per secondary tile column returned
RHO_TRUE = 1.7                   # secondary per-unit-work time ratio (slower GPU)
T_SYNC = 0.6                     # ms, cross-adapter fence/sync cost per SFR frame
MEAS_NOISE = 0.08                # multiplicative per-tile timestamp noise (sd)
EWMA_ALPHA = 0.4                 # per §20: 2-5 frame effective window
READBACK_DELAY = 3               # frames until timestamps are readable (§20)
CLAMP_TILES = 2                  # max boundary movement per frame
DEADBAND_TILES = 1               # hysteresis: ignore |b*-b| <= this


# ------------------------------------------------------------ scene density

def density(t, kind, rng=None):
    """Per-tile primary cost (ms/tile column); total ~10 ms GPU frame."""
    x = np.arange(NT)
    if kind == "static":
        center, width, amp = 20.0, 8.0, 0.25
    elif kind == "step":
        center = 20.0 if t < 150 else 40.0
        width, amp = 8.0, 0.25
    elif kind == "ramp":
        center = 15.0 + 0.12 * max(0, t - 100)      # hotspot drifts right
        width, amp = 8.0, 0.25
    else:
        raise ValueError(kind)
    c = 0.10 + amp * np.exp(-0.5 * ((x - center) / width) ** 2)
    return c * (10.0 / c.sum())


# ------------------------------------------------------------ frame model

def frame_time(c, b, rho=RHO_TRUE):
    """True SFR frame time at boundary b (tiles [0,b) primary, [b,NT) secondary).
    A zero-secondary assignment (b == NT) is primary-only execution and pays no
    composite, transfer, or sync cost."""
    if b >= NT:
        return c.sum() + T_SERIAL
    t_p = c[:b].sum()
    t_s = rho * c[b:].sum() + XFER_TILE * (NT - b)
    comp = T_COMP0 + T_COMP_TILE * (NT - b)
    return max(t_p, t_s) + comp + T_SERIAL + T_SYNC


def primary_only_time(c):
    return c.sum() + T_SERIAL


def best_boundary(c, rho, corrected=True, plateau_tol=0.02):
    """Boundary under the E2 objective, or the §20 equality (seeding).

    The E2 objective has a flat plateau around its minimum (the max() of two
    nearly-crossing curves), so a naive argmin jitters under measurement noise;
    the PLATEAU CENTER (mean index of all candidates within `plateau_tol` ms of
    the minimum) is returned — a stable selector for the correct target.
    b == NT (zero-secondary) is scored as primary-only: no composite, transfer,
    or sync cost."""
    csum = np.concatenate([[0.0], np.cumsum(c)])
    total = csum[-1]
    b_arr = np.arange(NT + 1)
    t_p = csum
    t_s = rho * (total - csum) + XFER_TILE * (NT - b_arr)
    comp = T_COMP0 + T_COMP_TILE * (NT - b_arr)
    if corrected:
        costs = np.maximum(t_p, t_s) + comp + T_SERIAL + T_SYNC
        costs[NT] = total + T_SERIAL
    else:
        costs = np.abs(t_p - (t_s + comp))           # §20 equality form
    near = np.where(costs <= costs.min() + plateau_tol)[0]
    return int(round(near.mean()))


# Controller dynamics and admission live in sfr_admission.py (the
# observation-faithful engine). The Level-0 run_controller/admission_episode
# were REMOVED per the SFR-integration ruling: they leaked RHO_TRUE, the exact
# density, and primary-equivalent costs for secondary tiles.


def settle_time_arr(b, oracle, change_at, tol_tiles=1, hold=10):
    """Frames after `change_at` until |b - oracle| <= tol sustained `hold`."""
    err = np.abs(np.asarray(b, float) - np.asarray(oracle, float))
    for t in range(change_at, len(err) - hold):
        if (err[t:t + hold] <= tol_tiles).all():
            return t - change_at
    return -1


def direction_changes(b, start=0, end=None):
    """Boundary direction changes in [start, end) — usable over the RESPONSE
    interval, not only the steady state."""
    d = np.diff(np.asarray(b)[start:end])
    d = d[d != 0]
    return int((np.sign(d[1:]) != np.sign(d[:-1])).sum()) if len(d) > 1 else 0
