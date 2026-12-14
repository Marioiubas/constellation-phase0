#!/usr/bin/env python3
"""Decline-logic simulator — sequential (episode) layer, DLS-1B-P closure pass.

Status: DLS-0 PASS · DLS-1A PASS · DLS-1B-K (betting kernel) PASS ·
DLS-1B-P (production applicability) — this run produces the closure evidence:

  - `probe` (PRODUCTION CANDIDATE): betting e-process on order-randomized paired
    probe scores. C2 holds BY CONSTRUCTION (the coin is independent of the past;
    slot drift cancels across the pair in expectation) — validity no longer rests
    on any dependence assumption about block means. Matches blueprint §35's
    interleaved-A/B discipline. Simulation observes only the arm the coin chose.
  - Per-episode block length from each episode's OWN burn-in (no cross-episode
    pooling): episode outcomes are independent trials for the Wilson gate.
  - Contract C3 estimand: deadline-censored net saving; censor ledger reported.
  - Block-mean policies (peek_t / checkpoint / empirical_mixture / eprocess)
    remain as comparators; their access to per-frame net margins is an
    observability idealization real schedulers lack — labeled as such.
  - Corrected reversal accounting; per-cell worst-case Wilson gates only.

All enable/disable outputs are in FRAMES (per-episode L makes block indices
non-comparable across episodes).
"""

import argparse
import json
import os
import numpy as np
import decline_policies as dp
import decline_probe as dpr

HORIZON = 2048                      # unsafe cells: must leave enough probe pairs
                                    # (~28) for the carry gate to certify, or the
                                    # budget cells pass vacuously
WIN_HORIZON = 4096                  # win/regime cells: the washout protocol costs
                                    # 2(W+L) frames per pair, so honest admission
                                    # windows are ~4096 frames (~68 s at 60 fps)
BURN = dp.BURN_FRAMES
SEEDS = (42, 43, 44, 45, 46)
UNSAFE_LEVELS = (-0.2, dp.DELTA - 0.03, dp.DELTA)
WIN_LEVELS = (dp.DELTA + 0.03, 0.3, 0.5)
BUDGET = 0.01
BASE_MU, BASE_SIGMA = 10.0, 0.5     # primary-only frame time (ms)


# ------------------------------------------------------------ environments

def _ar1(rng, eps_n, n, mu, sigma, phi):
    se = sigma * np.sqrt(1 - phi * phi)
    x = np.empty((eps_n, n))
    x[:, 0] = rng.normal(mu, sigma, eps_n)
    e = rng.normal(0, se, (eps_n, n))
    for t in range(1, n):
        x[:, t] = mu + phi * (x[:, t - 1] - mu) + e[:, t]
    return x


def env_stationary(rng, eps_n, phi, total, net_mu, sigma=0.4):
    return _ar1(rng, eps_n, total, net_mu, sigma, phi), dict()


def env_heavy_tail(rng, eps_n, phi, total, net_mu, p_stutter=0.02):
    spike_mean = float(np.exp(0.7 + 0.6 ** 2 / 2))
    base = net_mu + p_stutter * spike_mean
    x = _ar1(rng, eps_n, total, base, 0.35, phi)
    hit = rng.random((eps_n, total)) < p_stutter
    x -= hit * rng.lognormal(0.7, 0.6, (eps_n, total))
    return x, dict()


def env_hetero(rng, eps_n, phi, total, net_mu):
    t = np.arange(total)
    scale = 1.0 + 0.6 * np.sin(2 * np.pi * t / 500.0)
    x = _ar1(rng, eps_n, total, net_mu, 0.4, phi)
    return net_mu + (x - net_mu) * scale, dict()


def env_phi_shift(rng, eps_n, phi, total, net_mu):
    half = total // 2
    a = _ar1(rng, eps_n, half, net_mu, 0.4, 0.3)
    b = _ar1(rng, eps_n, total - half, net_mu, 0.4, 0.8)
    return np.concatenate([a, b], axis=1), dict()


REV_HORIZON = 8192      # reversal cells: enable takes ~3300 frames under the
                        # washout protocol, and SPARSE post-enable probing (1-in-4
                        # cadence) needs ~2000+ frames to certify a disable — the
                        # honest production latency the cell exists to measure


def env_reversal(rng, eps_n, phi, total):
    """Established clear win (+0.50) flips to regression (-0.25) after the
    policy has typically enabled ([1/2, 5/8] of the inference horizon), leaving
    room to measure the sparse-cadence disable latency."""
    lo = BURN + (total - BURN) // 2
    hi = BURN + 5 * (total - BURN) // 8
    tc = rng.integers(lo, hi, eps_n)
    x = _ar1(rng, eps_n, phi=phi, n=total, mu=0.0, sigma=0.4)
    t = np.arange(total)[None, :]
    mu = np.where(t < tc[:, None], 0.50, -0.25)
    return x + mu, dict(change_frame=tc)


def env_drift_down(rng, eps_n, phi, total):
    t = np.arange(total)
    mu_t = (dp.DELTA + 0.15) - 0.40 * t / (total - 1)
    x = _ar1(rng, eps_n, total, 0.0, 0.4, phi) + mu_t
    cross = int(np.argmax(mu_t < dp.DELTA))
    return x, dict(change_frame=np.full(eps_n, cross))


def build_baseline(rng, eps_n, total, phi, env_name):
    """Primary-only frame-time series sharing the environment's pathologies —
    the probe design observes frame times, not net margins."""
    if env_name == "env_phi_shift":
        half = total // 2
        p = np.concatenate([_ar1(rng, eps_n, half, BASE_MU, BASE_SIGMA, 0.3),
                            _ar1(rng, eps_n, total - half, BASE_MU, BASE_SIGMA,
                                 0.8)], axis=1)
        return p
    p = _ar1(rng, eps_n, total, BASE_MU, BASE_SIGMA, phi)
    if env_name == "env_heavy_tail":
        hit = rng.random((eps_n, total)) < 0.02
        p += hit * rng.lognormal(0.7, 0.6, (eps_n, total))
    elif env_name == "env_hetero":
        t = np.arange(total)
        p = BASE_MU + (p - BASE_MU) * (1.0 + 0.6 * np.sin(2 * np.pi * t / 500.0))
    return p


DEADLINE_MS = BASE_MU     # declared pacing deadline for the bounded arm utility


def probe_observation(rng, base, net, L, W=dp.PROBE_W, carry=None):
    """Compatibility wrapper over decline_probe.dense_phase (phase 1 only)."""
    s, s_raw, coins, led, _, _ = dpr.dense_phase(rng, base, net, L, W, carry,
                                                 DEADLINE_MS)
    return s, s_raw, coins, led


# ------------------------------------------------------------ cell runner

def run_cell(rng, env_fn, env_kw, phi, episodes, forced_L=None, horizon=HORIZON,
             policies=dp.POLICIES, probe_w=dp.PROBE_W, carry=None, kappa=None,
             debit=True):
    """Returns (meta, out, diag). out[p] = (enable_frame, disable_frame),
    -1 = never, both in absolute frames. Block length comes from the OBSERVED
    primary-only burn-in (v0.5) — the counterfactual net is never consulted."""
    total = BURN + horizon
    net, meta = env_fn(rng, episodes, phi, total, **env_kw)
    base = build_baseline(rng, episodes, total, phi, env_fn.__name__)
    Ls, phi_use = dp.per_episode_block_len(base, forced_L=forced_L)
    out = {p: (np.full(episodes, -1, np.int64), np.full(episodes, -1, np.int64))
           for p in policies}
    ledgers = []
    adj_corr, dominant = None, 0
    for L in np.unique(Ls):
        idx = np.where(Ls == L)[0]
        sub_net, sub_base = net[idx], base[idx]
        bm, off = dp.make_block_means(sub_net, int(L))
        m_min = max(1, dp.N_MIN_FRAMES // int(L))
        if len(idx) > dominant:
            dominant, adj_corr = len(idx), dp.adjacent_block_corr(bm)
        for p in policies:
            if p == "probe":
                continue
            en = dp.run_policy(p, bm, m_min, int(L))
            dis = dp.disable_monitor(bm, en)
            out[p][0][idx] = np.where(en >= 0, off + (en + 1) * L, -1)
            out[p][1][idx] = np.where(dis >= 0, off + (dis + 1) * L, -1)
        if "probe" in policies:
            b_debit = dp.carry_bias(probe_w, int(L)) if debit else 0.0
            s, s_raw, coins, led, hseries, seg = dpr.dense_phase(
                rng, sub_base[:, BURN:], sub_net[:, BURN:], int(L), probe_w,
                carry, DEADLINE_MS)
            kw = dict(b_debit=b_debit)
            if kappa is not None:
                kw["kappa"] = kappa
            en_p = dp.policy_probe(s, coins, **kw)
            pair_f = 2 * seg
            en_frame = np.where(en_p >= 0, BURN + (en_p + 1) * pair_f, -1)
            # phase 2: path-dependent post-enable schedule (dual-only slots +
            # sparse real probe pairs), carry state inherited at the enable frame
            h0 = np.zeros(len(idx))
            got = en_p >= 0
            if got.any():
                pos = np.minimum((en_p[got] + 1) * pair_f, hseries.shape[1] - 1)
                h0[got] = hseries[np.where(got)[0], pos]
            dis_frame = dpr.post_enable_phase(
                rng, sub_base, sub_net, en_frame, h0, int(L), probe_w, carry,
                DEADLINE_MS, b_debit)
            out["probe"][0][idx] = en_frame
            out["probe"][1][idx] = dis_frame
            ledgers.append(led)
    ledger = {k: (max(d[k] for d in ledgers) if k.startswith("distortion")
                  else sum(d[k] for d in ledgers))
              for k in ledgers[0]} if ledgers else {}
    diag = dict(
        L_hist={int(v): int(c) for v, c in zip(*np.unique(Ls, return_counts=True))},
        phi_hat_med=round(float(np.median(phi_use)), 3),
        phi_hat_p90=round(float(np.percentile(phi_use, 90)), 3),
        adj_corr=round(adj_corr, 3) if adj_corr is not None else None,
        ledger=ledger, probe_w=probe_w, total_frames=total)
    return meta, out, diag


def q(x, qs=(0.5, 0.9, 0.99)):
    return {f"p{int(100 * v)}": float(np.percentile(x, 100 * v)) for v in qs} \
        if len(x) else {}


def reversal_accounting(en_frame, dis_frame, change_frame):
    """Corrected regime-change accounting (frames; -1 = never). Pre-change sticky
    disables count as false_disabled_before, never as post-change successes."""
    enabled = en_frame >= 0
    disabled = dis_frame >= 0
    active_at_change = (enabled & (en_frame <= change_frame)
                        & (~disabled | (dis_frame > change_frame)))
    disabled_after = active_at_change & disabled & (dis_frame > change_frame)
    false_disabled_before = enabled & disabled & (dis_frame <= change_frame)
    return dict(active_at_change=active_at_change, disabled_after=disabled_after,
                false_disabled_before=false_disabled_before)


# ------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/decline-episodes.json")
    args = ap.parse_args()

    seeds = SEEDS[:2] if args.quick else SEEDS
    episodes = min(args.episodes, 300) if args.quick else args.episodes

    cells = []
    for phi in ((0.5,) if args.quick else (0.0, 0.5, 0.8)):
        for lvl in UNSAFE_LEVELS:
            cells.append(dict(env="stationary", fn=env_stationary, phi=phi,
                              kw=dict(net_mu=lvl), lvl=lvl))
        for lvl in WIN_LEVELS:
            cells.append(dict(env="stationary", fn=env_stationary, phi=phi,
                              kw=dict(net_mu=lvl), lvl=lvl, horizon=WIN_HORIZON))
    for phi in ((0.5,) if args.quick else (0.5, 0.8)):
        for lvl in UNSAFE_LEVELS:
            cells.append(dict(env="heavy_tail", fn=env_heavy_tail, phi=phi,
                              kw=dict(net_mu=lvl), lvl=lvl))
            cells.append(dict(env="hetero", fn=env_hetero, phi=phi,
                              kw=dict(net_mu=lvl), lvl=lvl))
        cells.append(dict(env="heavy_tail", fn=env_heavy_tail, phi=phi,
                          kw=dict(net_mu=0.3), lvl=0.3, horizon=WIN_HORIZON))
        cells.append(dict(env="hetero", fn=env_hetero, phi=phi,
                          kw=dict(net_mu=0.3), lvl=0.3, horizon=WIN_HORIZON))
    if not args.quick:
        cells.append(dict(env="phi_shift", fn=env_phi_shift, phi=0.3,
                          kw=dict(net_mu=dp.DELTA), lvl=dp.DELTA))
        cells.append(dict(env="misspec_underblock", fn=env_stationary, phi=0.8,
                          kw=dict(net_mu=dp.DELTA), lvl=dp.DELTA, forced_L=16))
        cells.append(dict(env="misspec_overblock", fn=env_stationary, phi=0.0,
                          kw=dict(net_mu=dp.DELTA), lvl=dp.DELTA, forced_L=64))
        cells.append(dict(env="long_horizon", fn=env_stationary, phi=0.5,
                          kw=dict(net_mu=dp.DELTA), lvl=dp.DELTA, horizon=4096))
        # carryover cells (item 3). SUPPORTED PROTOCOL RULE: W >= 2*tau_max.
        # The AB-vs-BA diagnostic sees only the ASYMMETRIC part of contamination
        # (~1/4 of the mean bias, since AB pairs inherit the previous pair's
        # carryover too) — washout is the PRIMARY control, the diagnostic a
        # residual guard. W=0 and tau-beyond-support cells are exhibits.
        TH8 = dict(sign=+1, mag=0.6, tau=8)     # thermal: anti-conservative
        TH16 = dict(sign=+1, mag=0.6, tau=16)   # beyond supported tau for W=16
        CA8 = dict(sign=-1, mag=0.6, tau=8)     # cache benefit: conservative
        cells.append(dict(env="carry_thermal_W0_nogate", fn=env_stationary,
                          phi=0.5, kw=dict(net_mu=dp.DELTA), lvl=dp.DELTA,
                          probe_w=0, carry=TH8, kappa=float("inf"),
                          gate_exempt=True, horizon=WIN_HORIZON, debit=False))
        cells.append(dict(env="carry_thermal_W0_gated", fn=env_stationary,
                          phi=0.5, kw=dict(net_mu=dp.DELTA), lvl=dp.DELTA,
                          probe_w=0, carry=TH8, gate_exempt=True,
                          horizon=WIN_HORIZON, debit=False))
        cells.append(dict(env="carry_supported_long", fn=env_stationary,
                          phi=0.5, kw=dict(net_mu=dp.DELTA), lvl=dp.DELTA,
                          probe_w=16, carry=TH8, horizon=16384))
        cells.append(dict(env="carry_tau_beyond_W16", fn=env_stationary,
                          phi=0.5, kw=dict(net_mu=dp.DELTA), lvl=dp.DELTA,
                          probe_w=16, carry=TH16, gate_exempt=True,
                          horizon=WIN_HORIZON))
        cells.append(dict(env="carry_thermal_W16", fn=env_stationary, phi=0.5,
                          kw=dict(net_mu=dp.DELTA), lvl=dp.DELTA, probe_w=16,
                          carry=TH8, horizon=WIN_HORIZON))
        cells.append(dict(env="carry_thermal_tau16_W32", fn=env_stationary,
                          phi=0.5, kw=dict(net_mu=dp.DELTA), lvl=dp.DELTA,
                          probe_w=32, carry=TH16, horizon=WIN_HORIZON))
        cells.append(dict(env="carry_cache_W16", fn=env_stationary, phi=0.5,
                          kw=dict(net_mu=dp.DELTA), lvl=dp.DELTA, probe_w=16,
                          carry=CA8, horizon=WIN_HORIZON))
        cells.append(dict(env="carry_thermal_W16_win", fn=env_stationary,
                          phi=0.5, kw=dict(net_mu=0.5), lvl=0.5,
                          horizon=WIN_HORIZON, probe_w=16, carry=TH8))
    change_cells = [dict(env="reversal", fn=env_reversal, phi=0.5, kw={},
                         horizon=REV_HORIZON),
                    dict(env="drift_down", fn=env_drift_down, phi=0.5, kw={},
                         horizon=REV_HORIZON)]

    rows, chrows, diags = [], [], {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for c in cells:
            hz = c.get("horizon", HORIZON)
            meta, out, diag = run_cell(rng, c["fn"], c["kw"], c["phi"], episodes,
                                       forced_L=c.get("forced_L"), horizon=hz,
                                       probe_w=c.get("probe_w", dp.PROBE_W),
                                       carry=c.get("carry"),
                                       kappa=c.get("kappa"),
                                       debit=c.get("debit", True))
            total = diag["total_frames"]
            diags[(seed, c["env"], c["phi"], c["lvl"],
                   c.get("forced_L"), hz)] = diag
            for p, (enf, disf) in out.items():
                lvl = c["lvl"]
                kind = "unsafe" if lvl <= dp.DELTA + 1e-12 else "win"
                if c.get("gate_exempt"):
                    kind = "exhibit" if kind == "unsafe" else kind
                enabled = enf >= 0
                false_sticky = enabled & (disf >= 0)
                end_f = np.where(disf >= 0, disf, total)
                lost = np.where(enabled, enf, total).astype(float)
                lost += np.where(false_sticky, total - end_f, 0.0)
                rows.append(dict(
                    env=c["env"], phi=c["phi"], true_net=lvl, policy=p, seed=seed,
                    kind=kind, episodes=episodes, horizon=hz,
                    ever_enable_k=int(enabled.sum()),
                    delay_frames=q(enf[enabled]),
                    false_sticky_k=int(false_sticky.sum()) if kind == "win" else None,
                    uptime_frac=(float(np.mean((end_f[enabled] - enf[enabled])
                                               / np.maximum(total - enf[enabled], 1)))
                                 if kind == "win" and enabled.any() else None),
                    regret_ms=(float((lvl - dp.DELTA) * lost.mean())
                               if kind == "win" else None)))
        for c in change_cells:
            meta, out, diag = run_cell(rng, c["fn"], c["kw"], c["phi"], episodes,
                                       horizon=c["horizon"])
            cf = meta["change_frame"]
            for p, (enf, disf) in out.items():
                acc = reversal_accounting(enf, disf, cf)
                lat = disf[acc["disabled_after"]] - cf[acc["disabled_after"]]
                chrows.append(dict(
                    env=c["env"], phi=c["phi"], policy=p, seed=seed,
                    episodes=episodes,
                    enabled_k=int((enf >= 0).sum()),
                    active_at_change_k=int(acc["active_at_change"].sum()),
                    disabled_after_k=int(acc["disabled_after"].sum()),
                    never_disabled_k=int((acc["active_at_change"]
                                          & (disf < 0)).sum()),
                    false_disabled_before_k=int(acc["false_disabled_before"].sum()),
                    disable_latency_frames=q(lat)))

    # ---------------- report
    def cellkey(r):
        return (r["env"], r["phi"], r["true_net"])

    print("== DLS-1B-P per-cell gate: P(ever falsely enable), every unsafe cell ==")
    print(f"   budget {BUDGET:.0%}/episode, per-cell Wilson UCB95; alpha spend "
          f"{dp.ALPHA_ADMIT}; per-episode L from own burn-in")
    verdicts = {}
    for p in ("checkpoint", "empirical_mixture", "eprocess", "probe"):
        fails = []
        print(f"  policy {p}"
              + ("  [PRODUCTION CANDIDATE — C2 by construction]" if p == "probe"
                 else "  [comparator: oracle net observability, calibration only]"))
        for ck in sorted({cellkey(r) for r in rows if r["kind"] == "unsafe"}):
            sel = [r for r in rows if r["policy"] == p and cellkey(r) == ck]
            if not sel:
                continue
            k = sum(r["ever_enable_k"] for r in sel)
            n = sum(r["episodes"] for r in sel)
            ucb = dp.wilson_ucb(k, n)
            flag = "PASS" if ucb <= BUDGET else "FAIL"
            if flag == "FAIL":
                fails.append(ck)
            print(f"    {ck[0]:>18} phi={ck[1]:<4} net={ck[2]:+.2f}: "
                  f"{k}/{n} = {k / n:.2%} (UCB {ucb:.2%})  {flag}")
        verdicts[p] = "PASS" if not fails else f"FAIL ({len(fails)} cells)"
    n_unsafe = len({cellkey(r) for r in rows if r["kind"] == "unsafe"})
    print(f"  unsafe cells gated: {n_unsafe} x {len(seeds) * episodes} episodes")
    print("  gate verdicts: " + "; ".join(f"{p}: {v}" for p, v in verdicts.items()))

    print("\n== Protocol-violation exhibits (not gated) ==")
    sel = [r for r in rows if r["policy"] == "peek_t" and r["kind"] == "unsafe"]
    if sel:
        worst = max(sel, key=lambda r: r["ever_enable_k"] / r["episodes"])
        print(f"  peek_t worst cell {cellkey(worst)}: "
              f"{worst['ever_enable_k']}/{worst['episodes']}")
    for env, label in (
            ("carry_thermal_W0_nogate", "W=0, diagnostic OFF"),
            ("carry_thermal_W0_gated", "W=0, diagnostic ON (asymmetry ~1/4 of "
                                       "bias — washout is the primary control)"),
            ("carry_tau_beyond_W16", "tau=16 under W=16 (beyond W>=2*tau support)")):
        sel = [r for r in rows if r["env"] == env and r["policy"] == "probe"]
        if sel:
            k = sum(r["ever_enable_k"] for r in sel)
            n = sum(r["episodes"] for r in sel)
            print(f"  probe thermal-carryover, {label}: {k}/{n} = {k / n:.2%}")

    print("\n== Bounded-utility ledger (contract C3, arm-level) ==")
    leds = [d["ledger"] for d in diags.values() if d.get("ledger")]
    if leds:
        print(f"  arm-cost saturation frames: primary "
              f"{sum(d['sat_frames_primary'] for d in leds)}, dual "
              f"{sum(d['sat_frames_dual'] for d in leds)}; pairs touching a bound "
              f"{sum(d['pairs_touching_bound'] for d in leds)}")
        print(f"  raw-vs-bounded score distortion: max "
              f"{max(d['distortion_max'] for d in leds):.3f} ms, p99 "
              f"{max(d['distortion_p99'] for d in leds):.3f} ms, "
              f"mean per-episode max "
              f"{max(d['distortion_ep_max_mean'] for d in leds):.3f} ms")

    print("\n== Blocking diagnostics (per-episode L; dominant-group values) ==")
    seen = set()
    for (seed, env, phi, lvl, fL, hz), d in sorted(diags.items()):
        if (env, phi) in seen or seed != seeds[0]:
            continue
        seen.add((env, phi))
        print(f"  {env:>18} phi={phi:<4}: L_hist {d['L_hist']} phi_hat med/p90 "
              f"{d['phi_hat_med']}/{d['phi_hat_p90']}, adj corr {d['adj_corr']}")

    print("\n== Winner-side (production candidate `probe` vs comparators) ==")
    for p in ("probe", "empirical_mixture"):
        for lvl in WIN_LEVELS:
            sel = [r for r in rows if r["policy"] == p and r["env"] == "stationary"
                   and r["true_net"] == lvl]
            if not sel:
                continue
            k = sum(r["ever_enable_k"] for r in sel)
            n = sum(r["episodes"] for r in sel)
            fs = sum(r["false_sticky_k"] or 0 for r in sel)
            up = [r["uptime_frac"] for r in sel if r["uptime_frac"] is not None]
            rg = [r["regret_ms"] for r in sel if r["regret_ms"] is not None]
            d = [r["delay_frames"].get("p50") for r in sel if r["delay_frames"]]
            med = float(np.median([x for x in d if x is not None])) if d else None
            msg = (f"  {p:>18} net=+{lvl:.2f}: enabled {k / n:.1%}"
                   f", false-sticky {fs}/{max(k, 1)}"
                   f", uptime {np.mean(up):.1%}" if up else
                   f"  {p:>18} net=+{lvl:.2f}: enabled {k / n:.1%}")
            if med is not None and rg:
                msg += f", regret ~{np.mean(rg):.0f} ms, median delay ~{med:.0f}f"
            print(msg)

    print("\n== Regime change (corrected accounting; frames after change) ==")
    for env in ("reversal", "drift_down"):
        for p in dp.POLICIES:
            sel = [r for r in chrows if r["policy"] == p and r["env"] == env]
            if not sel:
                continue
            aac = sum(r["active_at_change_k"] for r in sel)
            da = sum(r["disabled_after_k"] for r in sel)
            nv = sum(r["never_disabled_k"] for r in sel)
            fb = sum(r["false_disabled_before_k"] for r in sel)
            lats = [r["disable_latency_frames"] for r in sel
                    if r["disable_latency_frames"]]
            p50 = float(np.median([d["p50"] for d in lats])) if lats else None
            p99 = float(np.max([d.get("p99", d["p50"]) for d in lats])) if lats \
                else None
            lat_s = (f"latency p50 ~{p50:.0f} / p99 ~{p99:.0f} frames"
                     if p50 is not None else "no post-change disables to measure")
            print(f"  {env:>10} {p:>18}: active-at-change {aac}, disabled-after "
                  f"{da}, never {nv}, false-disabled-BEFORE {fb}; {lat_s}")

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(config=dict(delta=dp.DELTA, alpha=dp.ALPHA_ADMIT,
                                   budget=BUDGET, horizon=HORIZON,
                                   win_horizon=WIN_HORIZON, burn=BURN,
                                   s_cap=dp.S_CAP, episodes=episodes,
                                   seeds=list(seeds)),
                       verdicts=verdicts, rows=rows, change_rows=chrows,
                       diagnostics={"|".join(map(str, k)): v
                                    for k, v in diags.items()}),
                  f, indent=1, default=str)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
