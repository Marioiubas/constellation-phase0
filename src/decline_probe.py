#!/usr/bin/env python3
"""Probe-protocol simulation (DLS-1B-P-RUNTIME closure).

Two path-dependent phases, with carryover state evolved through EVERY frame:

  Phase 1 (dense, pre-enable): consecutive randomized pairs — coin -> arm A ->
  washout W (excluded) -> measure L -> arm B -> washout W -> measure L.

  Phase 2 (post-enable): unprobed slots run DUAL-ONLY; at the configured cadence
  (one slot in PROBE_SPACING) a REAL randomized probe pair with washouts runs.
  The carryover state at the enable frame is inherited from phase 1, and the
  disable monitor sees ONLY post-enable probes. Each probe's completion frame is
  stored directly — sparse latencies are measured on the actual assignment path,
  never by re-indexing dense probes.
"""

import numpy as np
from scipy import stats
import decline_policies as dp


def dual_mask_pairs(coins, seg):
    """Frame-level dual mask for consecutive probe pairs. coin=1 -> (primary,
    dual); coin=0 -> (dual, primary)."""
    eps_n, K = coins.shape
    segA = np.repeat(coins == 0, seg, axis=1).reshape(eps_n, K, seg)
    segB = np.repeat(coins == 1, seg, axis=1).reshape(eps_n, K, seg)
    return np.stack([segA, segB], axis=2).reshape(eps_n, 2 * seg * K)


def observe(base, net, dual, carry, deadline, h0=None):
    """Observed frame times under the arm schedule + carryover; returns
    (bounded arm costs, raw arm costs, carry-state series)."""
    eps_n, T = dual.shape
    obs = base - net * dual
    hseries = np.zeros((eps_n, T))
    if carry is not None:
        rho = np.exp(-1.0 / carry["tau"])
        h = np.zeros(eps_n) if h0 is None else h0.astype(float).copy()
        for t in range(T):
            hseries[:, t] = h
            h = rho * h + (1.0 - rho) * dual[:, t]
        obs = obs + carry["sign"] * carry["mag"] * hseries * (~dual)
    raw = obs - deadline
    return np.clip(raw, -dp.ARM_CAP, dp.ARM_CAP), raw, hseries


def dense_phase(rng, base, net, L, W, carry, deadline):
    """Phase 1. Returns (S_bounded, S_raw, coins, ledger, hseries, seg)."""
    eps_n, T = base.shape
    seg = W + L
    K = T // (2 * seg)
    if K < 2:
        raise ValueError("horizon too short for probe protocol")
    coins = rng.integers(0, 2, (eps_n, K))
    Tp = 2 * seg * K
    dual = dual_mask_pairs(coins, seg)
    bnd, raw, hseries = observe(base[:, :Tp], net[:, :Tp], dual, carry, deadline)

    def seg_means(x):
        return x.reshape(eps_n, K, 2, seg)[:, :, :, W:].mean(3)

    mb, mr = seg_means(bnd), seg_means(raw)
    s_bnd = dp.paired_scores(mb[:, :, 0], mb[:, :, 1], coins)
    s_raw = dp.paired_scores(mr[:, :, 0], mr[:, :, 1], coins)
    sat = (np.abs(raw) > dp.ARM_CAP).reshape(eps_n, K, 2, seg)[:, :, :, W:]
    sat_a, sat_b = sat[:, :, 0, :].sum(2), sat[:, :, 1, :].sum(2)
    dist = np.abs(s_raw - s_bnd)
    ledger = dict(
        sat_frames_primary=int(np.where(coins == 1, sat_a, sat_b).sum()),
        sat_frames_dual=int(np.where(coins == 1, sat_b, sat_a).sum()),
        pairs_touching_bound=int(sat.any(3).any(2).sum()),
        distortion_max=float(dist.max()) if dist.size else 0.0,
        distortion_p99=float(np.percentile(dist, 99)) if dist.size else 0.0,
        distortion_ep_max_mean=float(dist.max(1).mean()) if dist.size else 0.0)
    return s_bnd, s_raw, coins, ledger, hseries, seg


def post_enable_phase(rng, base, net, en_end_frame, h0, L, W, carry, deadline,
                      b_debit, spacing=dp.PROBE_SPACING, window=6, consec=2,
                      min_probes=3):
    """Phase 2, path-dependent per episode. From each episode's own enable frame:
    slots of 2*(W+L) frames; every `spacing`-th slot is a real randomized probe
    pair with washouts, all other slots run dual-only. Carry state h0 is
    inherited from phase 1 and evolved through every intervening frame. The
    disable monitor starts EMPTY and consumes only post-enable probe scores
    (debited by b_debit). Returns disable_frame (absolute; -1 = never).

    PRODUCTION NOTE (DLS-1 closure ruling): this repeated sliding-window t-test
    is OPERATIONALLY CALIBRATED, not time-uniform — production must assign it an
    explicit finite-generation false-disable budget (a per-generation probe-count
    cap, with the budget certified by simulation at that cap). Any evidence of
    envelope exceedance (M > M_MAX, tau > TAU_MAX) must trigger a fail-closed
    disable or open a new statistical generation."""
    eps_n, total = base.shape
    disable = np.full(eps_n, -1, dtype=np.int64)
    act = np.where(en_end_frame >= 0)[0]
    if act.size == 0:
        return disable
    seg = W + L
    slot_f = 2 * seg
    t0 = en_end_frame[act]
    n_slots = (total - t0) // slot_f
    if n_slots.max() < spacing:
        return disable
    Smax = int(n_slots.max())
    idx = np.minimum(t0[:, None] + np.arange(Smax * slot_f), total - 1)
    b = np.take_along_axis(base[act], idx, axis=1)
    n = np.take_along_axis(net[act], idx, axis=1)
    # schedule: probe slots at s = spacing-1, 2*spacing-1, ...
    probe_slot = (np.arange(Smax) + 1) % spacing == 0
    n_probe_slots = int(probe_slot.sum())
    coins = rng.integers(0, 2, (act.size, n_probe_slots))
    dual = np.ones((act.size, Smax * slot_f), dtype=bool)
    pmask = dual_mask_pairs(coins, seg)             # act x n_probe*slot_f
    ps = np.where(probe_slot)[0]
    for j, s in enumerate(ps):
        dual[:, s * slot_f:(s + 1) * slot_f] = \
            pmask[:, j * slot_f:(j + 1) * slot_f]
    h0a = h0[act] if h0 is not None else None
    bnd, raw, _ = observe(b, n, dual, carry, deadline, h0=h0a)
    # probe scores: measured windows inside probe slots only
    r = bnd.reshape(act.size, Smax, 2, seg)[:, :, :, W:].mean(3)  # act x S x 2
    w_a, w_b = r[:, ps, 0], r[:, ps, 1]
    scores = dp.paired_scores(w_a, w_b, coins) - b_debit
    probe_valid = ps[None, :] < n_slots[:, None]     # probe fits this episode
    probe_frame = t0[:, None] + (ps[None, :] + 1) * slot_f   # completion frames
    # disable monitor: trailing t UCB over post-enable probes only
    tq = stats.t.ppf(0.95, window - 1)
    consec_ct = np.zeros(act.size, dtype=np.int64)
    fired = np.full(act.size, -1, dtype=np.int64)
    for j in range(n_probe_slots):
        w0 = max(0, j - window + 1)
        avail = j - w0 + 1
        live = (fired < 0) & probe_valid[:, j] & (avail >= min_probes)
        if not live.any():
            consec_ct = np.where(live, consec_ct, 0)
            continue
        seg_s = scores[:, w0:j + 1]
        m = seg_s.mean(1)
        sd = seg_s.std(1, ddof=1)
        ucb = m + tq * sd / np.sqrt(avail)
        bad = live & (ucb < dp.DELTA)
        consec_ct = np.where(bad, consec_ct + 1, 0)
        hit = live & (consec_ct >= consec)
        fired[hit & (fired < 0)] = j
    got = fired >= 0
    disable[act[got]] = probe_frame[np.arange(act.size), np.maximum(fired, 0)][got]
    return disable
