#!/usr/bin/env python3
"""Closed-loop SFR admission engine, v3 — admission-safety gate closure.

v2's observation/controller integration is ruled PASS; v3 closes the
gate-construction blockers:

  1. WORLD DRAWS ARE COIN-INDEPENDENT: per-frame randomness (tile noise,
     spikes, timestamp loss) is keyed by (world_seed, frame). Both potential
     arm outcomes at any frame are defined before any coin is flipped, and
     branch simulations replay identical worlds.
  2. POINTWISE HANDICAP on the EXACT EXECUTED TIMELINE with REALIZED noise:
     H_t(omega) = S_oracle(t, omega) - S_target, where S_oracle maximizes the
     same-frame saving over EVERY boundary (b = NT included) under the realized
     AR(1) frame multiplier. Hence saving(t, b) <= S_target for every frame and
     every possible controller assignment — the pairwise conditional null
     E[S_k | F_{k-1}] <= S_target holds by construction, not on average.
  3. MACHINE-CHECKED NULL CERTIFICATE emitted with each run: every pair is
     simulated down BOTH potential order paths from the SAME persisted
     controller state and identical world draws; certificate =
     max over pairs/episodes of (S_primary_first + S_dual_first)/2, required
     <= target + tolerance. Regrouped by slot each term is a same-frame saving,
     so the pointwise bound transfers exactly; the certificate validates the
     EXECUTED code path, not the algebra.
  4. ADVERSARIAL construction check: a first-half-profitable / second-half-
     losing world whose full-run average sits at delta — the legacy scalar
     time-averaged handicap must FAIL this certificate; the pointwise
     construction must pass it.
  5. PER-EPISODE L from each episode's own calibration burn-in (quantized,
     grouped): Wilson trials are independent; no cross-episode median.

Controller semantics are unchanged from the ruled-PASS v2 engine: state
persists across dual segments; EXECUTION freezes during primary segments (no
dual frames are issued, the dither counter does not advance) but DELAYED DUAL
READBACKS MAY RETIRE during them and update rho/boundary when they arrive —
production-realistic retirement semantics; the delay-3 readback queue runs
continuously; timestamp loss drops whole readbacks; rho is learned only from
recently both-rendered tiles under charged +/-1 dither excitation.

C3 ESTIMAND ORDER (admission-safety closure): the bounded utility is applied
PER FRAME — bounded_cost = arm_cost(ft, deadline) — and segment WINDOW MEANS of
bounded costs are the scores, identically in both certificate branches and the
mixed-coin evidence path. mean(clip(x)) and clip(mean(x)) do not commute; the
canonical DLS-1 estimand is the former, and nothing re-clips afterwards. Raw
(unbounded) means are preserved only for the saturation/distortion ledger.
"""

import numpy as np
import decline_policies as dp
import sfr_sim as sf

CAL_FRAMES = 96
DELAY = 3
EWMA_A = 0.4
RHO_EWMA = 0.1
CLAMP = 2
DEADBAND = 1
DITHER_HALF = 8
BOUNDARY_CADENCE = 4
AGE_FRESH = 64
TILE_NOISE = 0.08
FRAME_NOISE_SD, FRAME_NOISE_PHI = 0.03, 0.5
CERT_TOL = 1e-6


def rho_const(x, t):
    return np.full(sf.NT, sf.RHO_TRUE)


def rho_drift(x, t):
    return np.full(sf.NT, sf.RHO_TRUE + 0.4 * min(1.0, t / 4000.0))


def rho_nonuniform(x, t):
    return sf.RHO_TRUE + 0.3 * np.sin(2 * np.pi * x / sf.NT)


def rho_adversarial(split_tf):
    """First half strongly profitable (rho 1.2), second half losing (2.8)."""
    def f(x, t):
        return np.full(sf.NT, 1.2 if t < split_tf else 2.8)
    return f


def _ar1(rng, eps_n, n, sigma, phi):
    se = sigma * np.sqrt(1 - phi * phi)
    x = np.empty((eps_n, n))
    x[:, 0] = rng.normal(0, sigma, eps_n)
    e = rng.normal(0, se, (eps_n, n))
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x


def _curves(c, rho_x):
    """Per-frame boundary curves: GPU-work max M(b) and overhead o(b);
    b = NT is primary-only (no composite/transfer/sync)."""
    csum = np.concatenate([[0.0], np.cumsum(c)])
    rcsum = np.concatenate([[0.0], np.cumsum(rho_x * c)])
    b_arr = np.arange(sf.NT + 1)
    m = np.maximum(csum, (rcsum[-1] - rcsum) + sf.XFER_TILE * (sf.NT - b_arr))
    o = sf.T_COMP0 + sf.T_COMP_TILE * (sf.NT - b_arr) + sf.T_SYNC
    m[sf.NT] = csum[-1]
    o[sf.NT] = 0.0
    return m, o


def handicap_frame(f_t, m, o, target):
    """Pointwise H_t = S_oracle(t, omega) - target (signed).
    S_oracle(t, omega) = max_b [ f_t*(C_tot - M(b)) - o(b) ]  (0 at b = NT)."""
    s_orc = (f_t[:, None] * (m[sf.NT] - m[None, :]) - o[None, :]).max(1)
    return s_orc - target


def vec_best_boundary(p_hat, s_hat, tol=0.02):
    eps_n = p_hat.shape[0]
    zp = np.zeros((eps_n, 1))
    csum = np.concatenate([zp, np.cumsum(p_hat, 1)], 1)
    scs = np.concatenate([zp, np.cumsum(s_hat, 1)], 1)
    b_arr = np.arange(sf.NT + 1)[None, :]
    t_s = (scs[:, -1:] - scs) + sf.XFER_TILE * (sf.NT - b_arr)
    comp = sf.T_COMP0 + sf.T_COMP_TILE * (sf.NT - b_arr)
    costs = np.maximum(csum, t_s) + comp + sf.T_SERIAL + sf.T_SYNC
    costs[:, sf.NT] = csum[:, -1] + sf.T_SERIAL
    mask = costs <= costs.min(1, keepdims=True) + tol
    return np.rint((mask * b_arr).sum(1) / mask.sum(1)).astype(np.int64)


def _new_state(ewma_p0, rho_prior):
    eps = ewma_p0.shape[0]
    return dict(ewma_p=ewma_p0.copy(), ewma_s=np.zeros_like(ewma_p0),
                age_p=np.zeros(ewma_p0.shape, np.int64),
                age_s=np.full(ewma_p0.shape, 10 ** 6, np.int64),
                rho=np.full(eps, float(rho_prior)), b=None,
                dd=np.zeros(eps, np.int64), upd=np.zeros(eps, np.int64),
                queue=[], min_b=np.full(eps, sf.NT, np.int64))


def _save(st):
    s = {k: (v.copy() if isinstance(v, np.ndarray) else v)
         for k, v in st.items() if k != "queue"}
    s["queue"] = [tuple(a.copy() for a in q) for q in st["queue"]]
    return s


def _restore(st, snap):
    for k, v in snap.items():
        if k == "queue":
            st["queue"] = [tuple(a.copy() for a in q) for q in v]
        else:
            st[k] = v.copy() if isinstance(v, np.ndarray) else v


def _step(st, cfg, draws, tf, f_t, arm_dual, h_t):
    """One frame of world + controller. Returns (ft, ft_prim, ft_dual)."""
    x_idx = np.arange(sf.NT)
    c = sf.density(tf, cfg["scene"])
    rho_x = cfg["rho_fn"](x_idx, tf)
    m, o = _curves(c, rho_x)
    tile_n, spike, lost = draws(tf)
    dith = np.where((st["dd"] // DITHER_HALF) % 2 == 0, 1, -1)
    b_eff = np.clip(np.where(arm_dual, st["b"] + dith, st["b"]), 1, sf.NT - 1)
    st["min_b"] = np.where(arm_dual, np.minimum(st["min_b"], b_eff),
                           st["min_b"])
    st["dd"] = st["dd"] + arm_dual
    ft_dual = m[b_eff] * f_t + o[b_eff] + sf.T_SERIAL + h_t + spike
    ft_prim = m[sf.NT] * f_t + sf.T_SERIAL
    ft = np.where(arm_dual, ft_dual, ft_prim)
    sec = x_idx[None, :] >= b_eff[:, None]
    obs = np.where(arm_dual[:, None] & sec, (rho_x * c)[None, :],
                   c[None, :]) * tile_n
    st["queue"].append((arm_dual.copy(), b_eff.copy(), obs, ~lost))
    st["age_p"] += 1
    st["age_s"] += 1
    if len(st["queue"]) > DELAY:
        q_arm, q_b, q_obs, q_ok = st["queue"].pop(0)
        sec_q = x_idx[None, :] >= q_b[:, None]
        up_p = q_ok[:, None] & (~q_arm[:, None] | ~sec_q)
        up_s = q_ok[:, None] & q_arm[:, None] & sec_q
        st["ewma_p"] = np.where(up_p, (1 - EWMA_A) * st["ewma_p"]
                                + EWMA_A * q_obs, st["ewma_p"])
        st["ewma_s"] = np.where(up_s, (1 - EWMA_A) * st["ewma_s"]
                                + EWMA_A * q_obs, st["ewma_s"])
        st["age_p"] = np.where(up_p, 0, st["age_p"])
        st["age_s"] = np.where(up_s, 0, st["age_s"])
        both = (st["age_p"] <= AGE_FRESH) & (st["age_s"] <= AGE_FRESH)
        d_pop = q_arm & q_ok & (both.sum(1) >= 2)
        if d_pop.any():
            ratio = np.where(both, st["ewma_s"]
                             / np.maximum(st["ewma_p"], 1e-6), 0.0)
            r_m = np.clip(ratio.sum(1) / np.maximum(both.sum(1), 1), 0.5, 5.0)
            st["rho"] = np.where(d_pop, (1 - RHO_EWMA) * st["rho"]
                                 + RHO_EWMA * r_m, st["rho"])
        st["upd"] = st["upd"] + (q_arm & q_ok)
        mv = q_arm & q_ok & (st["upd"] % BOUNDARY_CADENCE == 0)
        if mv.any():
            p_hat = np.where(st["age_p"] <= st["age_s"], st["ewma_p"],
                             st["ewma_s"] / np.maximum(st["rho"][:, None], 0.5))
            s_hat = np.where(st["age_s"] <= st["age_p"], st["ewma_s"],
                             st["rho"][:, None] * st["ewma_p"])
            b_star = vec_best_boundary(p_hat, s_hat)
            step = np.clip(b_star - st["b"], -CLAMP, CLAMP)
            step = np.where(np.abs(b_star - st["b"]) > DEADBAND, step, 0)
            st["b"] = np.clip(np.where(mv, st["b"] + step, st["b"]),
                              1, sf.NT - 1)
    return ft, ft_prim, ft_dual


def _run_pair(st, cfg, draws, f_noise, hcol, t0, seg, W, arm_dual_seg0,
              deadline, sav_sum=None, ledger=None):
    """One pair (2 segments); arm_dual_seg0: (eps,) bool — is segment 0 dual.
    Returns (bounded_means, raw_means), each (eps, 2): PER-FRAME bounded costs
    arm_cost(ft, deadline) averaged over the measured window (the canonical C3
    estimand — mean of clipped frames, never clip of the mean); raw means feed
    only the saturation/distortion ledger. Mutates st."""
    eps = f_noise.shape[0]
    means_b = np.zeros((eps, 2))
    means_r = np.zeros((eps, 2))
    for i in range(2 * seg):
        t = t0 + i
        seg_i, in_seg = i // seg, i % seg
        arm_dual = arm_dual_seg0 if seg_i == 0 else ~arm_dual_seg0
        ft, ftp, ftd = _step(st, cfg, draws, CAL_FRAMES + t, f_noise[:, t],
                             arm_dual, hcol[:, t])
        if sav_sum is not None:
            sav_sum += np.where(arm_dual, ftp - ftd, 0.0)
        if in_seg >= W:
            raw = ft - deadline
            means_b[:, seg_i] += dp.arm_cost(ft, deadline) / (seg - W)
            means_r[:, seg_i] += raw / (seg - W)
            if ledger is not None:
                ledger["sat_frames"] += int((np.abs(raw) > dp.ARM_CAP).sum())
    return means_b, means_r


def run_cell(rng, cfg, episodes, dual_only=False, trace=False, certify=True,
             handicap_mode="pointwise", forced_L=None):
    """v3 run: per-episode L groups; branched null certificate; pointwise (or,
    for the adversarial demonstration only, legacy scalar) handicap."""
    scene, target = cfg["scene"], cfg.get("target")
    horizon = cfg["horizon"]
    wseed = int(rng.integers(0, 2 ** 31))
    f_all = 1.0 + _ar1(rng, episodes, CAL_FRAMES + horizon,
                       FRAME_NOISE_SD, FRAME_NOISE_PHI)
    world = dict(cfg=cfg, wseed=wseed,
                 spikes=cfg.get("spikes", False),
                 ts_loss=cfg.get("ts_loss", 0.0))

    draw_cache = {}

    def draws_all(tf):
        if tf not in draw_cache:
            if len(draw_cache) > 300:
                draw_cache.clear()
            r = np.random.default_rng([world["wseed"], tf])
            tile_n = 1 + TILE_NOISE * r.standard_normal((episodes, sf.NT))
            spike = ((r.random(episodes) < 0.02)
                     * r.lognormal(0.7, 0.6, episodes)) if world["spikes"] \
                else np.zeros(episodes)
            lost = r.random(episodes) < world["ts_loss"]
            draw_cache[tf] = (tile_n, spike, lost)
        return draw_cache[tf]

    # charged primary-only calibration: ewma_p, deadline, per-episode L
    ewma_p0 = np.zeros((episodes, sf.NT))
    cal_ft = np.empty((episodes, CAL_FRAMES))
    for t in range(CAL_FRAMES):
        c = sf.density(t, scene)
        tile_n, _, lost = draws_all(t)
        cal_ft[:, t] = c.sum() * f_all[:, t] + sf.T_SERIAL
        new = c[None, :] * tile_n if t == 0 else \
            (1 - EWMA_A) * ewma_p0 + EWMA_A * c[None, :] * tile_n
        ewma_p0 = np.where(~lost[:, None], new, ewma_p0)
    deadline = cal_ft.mean(1)
    Ls, _ = dp.per_episode_block_len(cal_ft, burn_frames=CAL_FRAMES,
                                     forced_L=forced_L)

    # legacy scalar handicap (adversarial demonstration only), EXECUTED timeline
    scalar_h = 0.0
    if target is not None and handicap_mode == "scalar":
        x_idx = np.arange(sf.NT)
        s_avg = []
        for tf in np.linspace(CAL_FRAMES, CAL_FRAMES + horizon - 1, 32):
            m, o = _curves(sf.density(int(tf), scene),
                           cfg["rho_fn"](x_idx, int(tf)))
            s_avg.append(((m[sf.NT] - m) - o).max())
        scalar_h = float(np.mean(s_avg)) - target

    out_en = np.full(episodes, -1, np.int64)
    out_minb = np.full(episodes, sf.NT, np.int64)
    out_scores = {}
    ledgers = []
    cert_max = -np.inf
    realized, rho_errs = [], []
    tr = dict(b_cmd=[], oracle=[])

    for L in np.unique(Ls):
        idx = np.where(Ls == L)[0]
        eps = len(idx)
        W = dp.PROBE_W
        seg = W + int(L)
        K = horizon // (2 * seg)
        f_noise = f_all[idx, CAL_FRAMES:]

        def draws(tf, _idx=idx):
            tile_n, spike, lost = draws_all(tf)
            return tile_n[_idx], spike[_idx], lost[_idx]

        hcol = np.zeros((eps, horizon))
        if target is not None:
            x_idx = np.arange(sf.NT)
            for t in range(horizon):
                m, o = _curves(sf.density(CAL_FRAMES + t, scene),
                               cfg["rho_fn"](x_idx, CAL_FRAMES + t))
                hcol[:, t] = (handicap_frame(f_noise[:, t], m, o, target)
                              if handicap_mode == "pointwise" else scalar_h)

        st = _new_state(ewma_p0[idx], cfg.get("rho_prior", 2.2))
        st["b"] = np.clip(vec_best_boundary(
            st["ewma_p"], st["rho"][:, None] * st["ewma_p"]), 1, sf.NT - 1)

        if dual_only:
            for t in range(horizon):
                _step(st, cfg, draws, CAL_FRAMES + t, f_noise[:, t],
                      np.ones(eps, bool), hcol[:, t])
                if trace:
                    tr["b_cmd"].append(st["b"].copy())
                    m, o = _curves(sf.density(CAL_FRAMES + t, scene),
                                   cfg["rho_fn"](np.arange(sf.NT),
                                                 CAL_FRAMES + t))
                    # per-episode oracle under the REALIZED frame multiplier
                    costs = (f_noise[:, t][:, None] * m[None, :]
                             + o[None, :] + sf.T_SERIAL)
                    msk = costs <= costs.min(1, keepdims=True) + 0.02
                    ba = np.arange(sf.NT + 1)[None, :]
                    tr["oracle"].append(np.rint((msk * ba).sum(1)
                                                / msk.sum(1)).astype(int))
            rt = cfg["rho_fn"](np.arange(sf.NT), CAL_FRAMES + horizon).mean()
            rho_errs.append(float(np.mean(np.abs(st["rho"] - rt))))
            continue

        coins = rng.integers(0, 2, (eps, K))      # coin=1 -> (primary, dual)
        w_a = np.zeros((eps, K))
        w_b = np.zeros((eps, K))
        sav_sum = np.zeros(eps)
        dual_frames = 0
        ledger = dict(sat_frames=0, distortion_max=0.0)
        for k in range(K):
            t0 = k * 2 * seg
            if certify:
                snap = _save(st)
                s_branch = {}
                for dual_first in (False, True):
                    _restore(st, snap)
                    mm, _ = _run_pair(st, cfg, draws, f_noise, hcol, t0, seg,
                                      W, np.full(eps, dual_first),
                                      deadline[idx])
                    # primary-first: seg0 is the primary arm -> S = ca - cb;
                    # means are already per-frame-bounded costs — no re-clip
                    s_branch[dual_first] = (mm[:, 0] - mm[:, 1]) \
                        if not dual_first else (mm[:, 1] - mm[:, 0])
                cert_max = max(cert_max, float(
                    (0.5 * (s_branch[False] + s_branch[True])).max()))
                _restore(st, snap)
            mb, mr = _run_pair(st, cfg, draws, f_noise, hcol, t0, seg, W,
                               coins[:, k] == 0, deadline[idx], sav_sum,
                               ledger)
            w_a[:, k], w_b[:, k] = mb[:, 0], mb[:, 1]
            dist = np.abs((mr[:, 0] - mr[:, 1]) - (mb[:, 0] - mb[:, 1]))
            ledger["distortion_max"] = max(ledger["distortion_max"],
                                           float(dist.max()))
            dual_frames += seg
        scores = dp.paired_scores(w_a, w_b, coins)
        en = dp.policy_probe(scores, coins, b_debit=dp.carry_bias(W, int(L)))
        out_en[idx] = en
        out_minb[idx] = st["min_b"]
        out_scores[int(L)] = scores
        ledgers.append(ledger)
        realized.append(float(sav_sum.mean() / max(dual_frames, 1)))
        rt = cfg["rho_fn"](np.arange(sf.NT), CAL_FRAMES + horizon).mean()
        rho_errs.append(float(np.mean(np.abs(st["rho"] - rt))))

    res = dict(L_hist={int(v): int(cnt) for v, cnt in
                       zip(*np.unique(Ls, return_counts=True))},
               rho_err=float(np.mean(rho_errs)) if rho_errs else None,
               realized_saving=float(np.mean(realized)) if realized else None)
    if dual_only:
        res.update(b_cmd=np.array(tr["b_cmd"]), b=np.array(tr["b_cmd"]),
                   oracle=np.array(tr["oracle"]))
        return res
    res.update(enable=out_en, ever=float((out_en >= 0).mean()),
               scores=out_scores, min_b_eff=out_minb,
               ledger=dict(sat_frames=sum(d["sat_frames"] for d in ledgers),
                           distortion_max=max((d["distortion_max"]
                                               for d in ledgers), default=0.0))
               if ledgers else None,
               cert_max=(cert_max if certify else None),
               certified=((cert_max <= target + CERT_TOL)
                          if certify and target is not None else None))
    return res


# ------------------------------------------------------------ cell grid

EPS_DEF = 0.03


def grid(seeds=(42, 43, 44), episodes=400):
    cells = []
    for scene in ("static", "step", "ramp"):
        for tgt in (dp.DELTA - EPS_DEF, dp.DELTA):
            cells.append(dict(name=f"{scene}@{tgt:+.2f}", scene=scene,
                              rho_fn=rho_const, target=tgt, horizon=3072,
                              kind="unsafe"))
        cells.append(dict(name=f"{scene}@+0.70", scene=scene,
                          rho_fn=rho_const, target=0.70, horizon=4096,
                          kind="win"))
    cells.append(dict(name="step@+0.70/8k", scene="step", rho_fn=rho_const,
                      target=0.70, horizon=8192, kind="win"))
    for r in (dict(name="spikes@delta", spikes=True),
              dict(name="rho_drift@delta", rho_fn=rho_drift),
              dict(name="rho_nonuniform@delta", rho_fn=rho_nonuniform),
              dict(name="ts_loss@delta", ts_loss=0.3),
              dict(name="wrong_prior@delta", rho_prior=1.0)):
        c = dict(name=r.pop("name"), scene="static", rho_fn=rho_const,
                 target=dp.DELTA, horizon=3072, kind="unsafe")
        c.update(r)
        cells.append(c)
    # adversarial construction check (certificate demonstration, not gated on
    # the scalar arm): profitable first half, losing second half, average delta
    cells.append(dict(name="adversarial@delta[scalar]", scene="static",
                      rho_fn=rho_adversarial(CAL_FRAMES + 1536),
                      target=dp.DELTA, horizon=3072, kind="exhibit",
                      handicap_mode="scalar"))
    cells.append(dict(name="adversarial@delta[pointwise]", scene="static",
                      rho_fn=rho_adversarial(CAL_FRAMES + 1536),
                      target=dp.DELTA, horizon=3072, kind="unsafe"))

    rows = []
    for cell in cells:
        k = n = 0
        cert = -np.inf
        certified = True
        realized = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            r = run_cell(rng, cell, episodes,
                         handicap_mode=cell.get("handicap_mode", "pointwise"))
            k += int((r["enable"] >= 0).sum())
            n += episodes
            cert = max(cert, r["cert_max"])
            certified = certified and bool(r["certified"])
            realized.append(r["realized_saving"])
        ucb = dp.wilson_ucb(k, n)
        gate = "PASS" if (ucb <= 0.01 and certified) else "FAIL"
        rows.append(dict(cell=cell["name"], kind=cell["kind"], k=k, n=n,
                         rate=k / n, ucb=ucb, cert_max=cert,
                         certified=certified,
                         realized=float(np.mean(realized)),
                         verdict=gate if cell["kind"] == "unsafe" else "-"))
    return rows


def main():
    import json
    import os
    rows = grid()
    print("== SFR closed-loop admission gate v3 "
          "(pointwise null + branched certificate) ==")
    print("   a cell PASSes only if its null CERTIFICATE holds "
          "(max pair conditional mean <= target + 1e-6) AND UCB <= 1%")
    fails = 0
    for r in rows:
        if r["kind"] == "unsafe":
            print(f"  {r['cell']:>28}: {r['k']}/{r['n']} = {r['rate']:.2%} "
                  f"(UCB {r['ucb']:.2%}) cert_max {r['cert_max']:+.4f} "
                  f"[{'OK' if r['certified'] else 'VIOLATED'}]  {r['verdict']}")
            fails += r["verdict"] == "FAIL"
    print(f"  unsafe verdict: {'PASS' if fails == 0 else f'FAIL ({fails})'}")
    for r in rows:
        if r["kind"] == "exhibit":
            lab = ("OK" if r["certified"]
                   else "VIOLATED — as the legacy scalar handicap must be")
            print(f"  {r['cell']:>28}: cert_max {r['cert_max']:+.3f} "
                  f"[{lab}], enables {r['rate']:.1%}")
    print("  win detection:")
    for r in rows:
        if r["kind"] == "win":
            print(f"  {r['cell']:>28}: enabled {r['rate']:.1%} — power "
                  f"explained by realized mean saving ~{r['realized']:+.2f} ms"
                  f" (cert envelope {r['cert_max']:+.3f}: upper bound of "
                  f"conditional pair scores, not an achieved margin)")
    os.makedirs("results", exist_ok=True)
    with open("results/sfr-admission.json", "w") as f:
        json.dump(rows, f, indent=1, default=float)
    print("wrote results/sfr-admission.json")


if __name__ == "__main__":
    main()
