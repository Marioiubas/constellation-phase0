#!/usr/bin/env python3
"""Regression tests, decline-logic simulator DLS-1B-P pass.

Pre-registered budget B1: P(ever falsely enable) <= 1% per episode, gated PER
CELL (never pooled) at the same 1% for every cell INCLUDING contract-deviation
cells (the misspec test no longer receives a doubled budget).
Run: python3 tests/test_decline_sim.py
"""

import sys
import pathlib
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
import decline_sim as ds         # noqa: E402
import decline_policies as dpol  # noqa: E402
import decline_episode as de     # noqa: E402


def test_ar1_marginal_sd():
    rng = np.random.default_rng(1)
    x = ds.ar1(rng, 4000, 128, mu=2.0, sigma=0.5, phi=0.8)
    assert abs(x.mean() - 2.0) < 0.02
    assert abs(x[:, 64:].std() - 0.5) < 0.03


def test_dls0_blueprint_rule_approves_regression():
    rng = np.random.default_rng(2)
    sc = ds.SCENARIOS["worked_example"]
    saved, cost = ds.gen_saved_cost(rng, 4000, 9, sc, phi=0.0)
    assert ds.rule_blueprint(saved, cost).mean() > 0.90


def test_floor_declines_everything():
    rng = np.random.default_rng(4)
    sc = ds.SCENARIOS["clear_win"]
    saved, cost = ds.gen_saved_cost(rng, 200, 16, sc, phi=0.0)
    assert ds.admit(ds.lcb_t(saved - cost, ds.ALPHA), 16).sum() == 0


def test_fixed_sample_matched_comparators_at_delta():
    rng = np.random.default_rng(6)
    sc = ds.SCENARIOS["delta_exact"]
    saved, cost = ds.gen_saved_cost(rng, 1500, 320, sc, phi=0.8)
    lcb = ds.lcb_block_mean_t(saved - cost, ds.ALPHA,
                              block_l=dpol.block_len_for_phi(0.8))
    assert ds.wilson_ucb(int(ds.admit(lcb, 320).sum()), 1500) <= 0.12
    saved, cost = ds.gen_saved_cost(rng, 1500, 128, sc, phi=0.5)
    lcb = ds.lcb_block_mean_t(saved - cost, ds.ALPHA,
                              block_l=dpol.block_len_for_phi(0.5))
    assert ds.wilson_ucb(int(ds.admit(lcb, 128).sum()), 1500) <= 0.12


def test_b2_production_statistic_coverage():
    rng = np.random.default_rng(8)
    x = ds.ar1(rng, 1500, 320, mu=0.0, sigma=0.4, phi=0.8)
    lcb = ds.lcb_block_mean_t(x, ds.ALPHA, block_l=dpol.block_len_for_phi(0.8))
    assert ds.wilson_ucb(int((lcb > 0.0).sum()), 1500) <= 0.10
    x64 = ds.ar1(rng, 1500, 64, mu=0.0, sigma=0.4, phi=0.8)
    assert (ds.lcb_block(x64, ds.ALPHA, rng) > 0.0).mean() > 0.08  # documented hazard


def test_b1_percell_probe_stationary_delta():
    """B1: production candidate at the delta boundary (per-episode L, no oracle)."""
    rng = np.random.default_rng(7)
    episodes = 1500
    _, out, _ = de.run_cell(rng, de.env_stationary, dict(net_mu=dpol.DELTA),
                            0.5, episodes)
    for p in ("probe", "empirical_mixture", "eprocess"):
        enf, _ = out[p]
        k = int((enf >= 0).sum())
        ucb = dpol.wilson_ucb(k, episodes)
        assert ucb <= 0.010, f"{p}: ever-enable {k}/{episodes}, UCB {ucb:.2%}"


def test_b1_percell_probe_heavytail_phi08():
    rng = np.random.default_rng(11)
    episodes = 1500
    _, out, _ = de.run_cell(rng, de.env_heavy_tail, dict(net_mu=dpol.DELTA),
                            0.8, episodes)
    enf, _ = out["probe"]
    k = int((enf >= 0).sum())
    ucb = dpol.wilson_ucb(k, episodes)
    assert ucb <= 0.010, f"probe heavy-tail phi=0.8: {k}/{episodes}, UCB {ucb:.2%}"


def test_b1_misspec_underblock_full_budget():
    """Contract-deviation cell holds the SAME 1% budget — no doubled allowance.
    For the probe design, mis-blocked L affects power only; validity is by
    randomization."""
    rng = np.random.default_rng(12)
    episodes = 1500
    _, out, _ = de.run_cell(rng, de.env_stationary, dict(net_mu=dpol.DELTA),
                            0.8, episodes, forced_L=16)
    enf, _ = out["probe"]
    k = int((enf >= 0).sum())
    ucb = dpol.wilson_ucb(k, episodes)
    assert ucb <= 0.010, f"under-blocked probe: {k}/{episodes}, UCB {ucb:.2%}"


def test_probe_finds_clear_wins():
    rng = np.random.default_rng(9)
    episodes = 600
    _, out, _ = de.run_cell(rng, de.env_stationary, dict(net_mu=0.5),
                            0.5, episodes, horizon=de.WIN_HORIZON)
    enf, _ = out["probe"]
    rate = (enf >= 0).mean()
    assert rate > 0.80, f"clear-win enable rate only {rate:.1%}"


def test_L_from_observed_burnin_only():
    """Item 1: hidden counterfactual net cannot influence L — blocking uses the
    observed primary-only burn-in. Net here is phi=0.85 while the observable
    baseline is phi=0.0, so L must come out as the phi~0 value (16) everywhere."""
    def env_hot_net(rng, eps_n, phi, total, **kw):
        return de._ar1(rng, eps_n, total, 0.1, 0.4, 0.85), dict()
    rng = np.random.default_rng(21)
    _, _, diag = de.run_cell(rng, env_hot_net, {}, 0.0, 300)
    assert set(diag["L_hist"]) == {16}, diag["L_hist"]


def test_carry_hazard_and_washout():
    """Item 3: with no washout and the diagnostic off, thermal carryover breaks
    the budget (the exhibit); under the supported protocol (W >= 2*tau) the
    budget holds at the full 1%."""
    rng = np.random.default_rng(22)
    TH8 = dict(sign=1, mag=0.6, tau=8)
    _, out, _ = de.run_cell(rng, de.env_stationary, dict(net_mu=dpol.DELTA),
                            0.5, 400, horizon=de.WIN_HORIZON, probe_w=0,
                            carry=TH8, kappa=float("inf"), debit=False)
    enf, _ = out["probe"]
    assert (enf >= 0).mean() > 0.10, "carryover hazard failed to reproduce"
    rng = np.random.default_rng(23)
    _, out, _ = de.run_cell(rng, de.env_stationary, dict(net_mu=dpol.DELTA),
                            0.5, 1000, horizon=de.WIN_HORIZON, probe_w=16,
                            carry=TH8)
    enf, _ = out["probe"]
    k = int((enf >= 0).sum())
    ucb = dpol.wilson_ucb(k, 1000)
    assert ucb <= 0.010, f"supported washout: {k}/1000, UCB {ucb:.2%}"


def test_arm_level_bounding():
    """Item 2: scores are bounded by 2*ARM_CAP because the bound is applied per
    arm before differencing; the ledger carries the promised fields."""
    rng = np.random.default_rng(24)
    base = de._ar1(rng, 50, 2000, de.BASE_MU, 2.0, 0.5)   # wide -> saturates
    net = de._ar1(rng, 50, 2000, 0.1, 0.4, 0.5)
    s, s_raw, coins, led = de.probe_observation(rng, base, net, 20)
    assert (np.abs(s) <= 2 * dpol.ARM_CAP + 1e-9).all()
    assert (np.abs(s_raw) > 2 * dpol.ARM_CAP).any(), "raw should exceed bound here"
    for key in ("sat_frames_primary", "sat_frames_dual", "pairs_touching_bound",
                "distortion_max", "distortion_p99", "distortion_ep_max_mean"):
        assert key in led
    assert led["pairs_touching_bound"] > 0


def test_reversal_accounting_unit():
    """Pre-change sticky disable counts as false_disabled_before, never success."""
    enf = np.array([100, 100, -1, 300])
    disf = np.array([224, 624, -1, -1])
    cf = np.array([400, 400, 400, 400])
    acc = de.reversal_accounting(enf, disf, cf)
    assert acc["false_disabled_before"][0] and not acc["active_at_change"][0]
    assert not acc["disabled_after"][0]
    assert acc["active_at_change"][1] and acc["disabled_after"][1]
    assert not acc["active_at_change"][2]
    assert acc["active_at_change"][3] and not acc["disabled_after"][3]


def test_reversal_end_to_end():
    rng = np.random.default_rng(10)
    episodes = 500
    meta, out, _ = de.run_cell(rng, de.env_reversal, {}, 0.5, episodes,
                               horizon=de.REV_HORIZON)
    enf, disf = out["probe"]
    acc = de.reversal_accounting(enf, disf, meta["change_frame"])
    active = acc["active_at_change"]
    assert active.sum() > 0.4 * episodes, \
        f"only {active.sum()}/{episodes} active at change"
    frac = acc["disabled_after"][active].mean()
    assert frac > 0.90, f"only {frac:.1%} of active episodes disabled post-change"


def test_checkpoint_timestamps_adaptive_L():
    mks, k_declared = dpol.checkpoint_blocks(L=40, horizon_inf=1024, m_eff=8)
    assert k_declared == 6
    assert mks == sorted(set(mks))
    assert all(mk >= 8 for mk in mks)
    assert all(mk * 40 <= 1024 for mk in mks)
    assert mks[0] * 40 >= 128


def test_per_episode_L_independence():
    """Blocking is per-episode (own burn-in only): distinct episodes may get
    distinct L, and outcomes never share a cross-episode data-derived quantity."""
    rng = np.random.default_rng(13)
    net, _ = de.env_stationary(rng, 400, 0.5, de.BURN + 256, net_mu=0.0)
    Ls, phi_use = dpol.per_episode_block_len(net)
    assert len(np.unique(Ls)) > 1, "expected L to vary across episodes"
    assert Ls.shape == (400,) and phi_use.shape == (400,)


def test_carry_bias_budget():
    """W=PROBE_W satisfies the preregistered bias budget for every supported L."""
    for L in (16, 20, 27, 32, 41, 54, 64):
        b = dpol.carry_bias(dpol.PROBE_W, L)
        assert b <= dpol.B_BUDGET, (L, b)


def test_long_horizon_debit_regression():
    """The UNADJUSTED policy eventually admits under supported nonzero carryover
    (persistent positive bias defeats a time-uniform test pointed at DELTA);
    the bias-debited policy remains valid at the same horizon. Run at a thin
    washout (W=8) where the envelope leaves a large residual — realized (M, tau)
    are inside the declared envelope; the debit is computed FOR that W. This is
    also the demonstration of WHY the budget rule selects W=16 for production:
    carry_bias(8, L) ~ 0.086 ms would consume most of a real win's margin."""
    import decline_probe as dprobe
    rng = np.random.default_rng(30)
    eps, L, W = 100, 20, 8
    total = de.BURN + 1024 * 2 * (W + L)
    net, _ = de.env_stationary(rng, eps, 0.5, total, net_mu=dpol.DELTA)
    base = de.build_baseline(rng, eps, total, 0.5, "env_stationary")
    TH8 = dict(sign=1, mag=0.6, tau=8)
    s, _, coins, _, _, _ = dprobe.dense_phase(rng, base[:, de.BURN:],
                                              net[:, de.BURN:], L, W, TH8,
                                              de.DEADLINE_MS)
    rate_unadj = (dpol.policy_probe(s, coins, b_debit=0.0) >= 0).mean()
    k_debit = int((dpol.policy_probe(
        s, coins, b_debit=dpol.carry_bias(W, L)) >= 0).sum())
    assert rate_unadj > 0.25, f"unadjusted only {rate_unadj:.1%}"
    assert k_debit <= 2, f"debited policy admitted {k_debit}/100"


def test_post_enable_path_unit():
    """Phase-2 fidelity: disable frames land exactly on probe completion
    boundaries of the sparse cadence, and the monitor sees only post-enable
    probes (structurally: it is built from them alone)."""
    import decline_probe as dprobe
    rng = np.random.default_rng(31)
    eps, L, W = 50, 20, 16
    slot = 2 * (W + L)
    total = 6000
    base = de._ar1(rng, eps, total, de.BASE_MU, 0.3, 0.0)
    net = np.full((eps, total), -0.4)          # plan is bad after enable
    en_end = np.full(eps, 500, dtype=np.int64)
    dis = dprobe.post_enable_phase(rng, base, net, en_end, np.zeros(eps), L, W,
                                   None, de.DEADLINE_MS, 0.0)
    assert (dis >= 0).mean() > 0.9
    d = dis[dis >= 0] - 500
    assert np.all(d % slot == 0), "disable must land on slot boundaries"
    assert np.all((d // slot) % dpol.PROBE_SPACING == 0), \
        "disable must land on PROBE completion slots"
    assert np.all(d >= 4 * slot), "cannot fire before enough post-enable probes"


def test_monolithic_carry_equivalence():
    """Cleanup 2 (DLS-1 closure): one uninterrupted carry recurrence must equal
    the split dense -> post-enable execution with inherited state, at randomized
    split boundaries, for both carry signs."""
    import decline_probe as dprobe
    rng = np.random.default_rng(40)
    eps, T = 30, 4000
    base = de._ar1(rng, eps, T, de.BASE_MU, 0.5, 0.5)
    net = de._ar1(rng, eps, T, 0.3, 0.4, 0.5)
    dual = rng.random((eps, T)) < 0.6
    for sign in (+1, -1):
        carry = dict(sign=sign, mag=0.6, tau=8)
        bnd_full, raw_full, h_full = dprobe.observe(base, net, dual, carry,
                                                    de.DEADLINE_MS)
        for t_star in rng.integers(500, 3500, 5):
            t_star = int(t_star)
            b1, r1, _ = dprobe.observe(base[:, :t_star], net[:, :t_star],
                                       dual[:, :t_star], carry, de.DEADLINE_MS)
            h0 = h_full[:, t_star]        # state entering frame t_star
            b2, r2, _ = dprobe.observe(base[:, t_star:], net[:, t_star:],
                                       dual[:, t_star:], carry, de.DEADLINE_MS,
                                       h0=h0)
            assert np.allclose(np.concatenate([b1, b2], 1), bnd_full)
            assert np.allclose(np.concatenate([r1, r2], 1), raw_full)


def test_w14_is_minimal_for_budget():
    """Cleanup 4: W=14 is the smallest integer satisfying the 0.05 ms budget at
    the worst supported L (=16); PROBE_W=16 is the conservative quantized
    default."""
    assert dpol.carry_bias(14, 16) <= dpol.B_BUDGET
    assert dpol.carry_bias(13, 16) > dpol.B_BUDGET
    assert dpol.PROBE_W >= 14


def test_makedirs_guard():
    import subprocess
    src = pathlib.Path(__file__).resolve().parent.parent / "src" / "decline_sim.py"
    r = subprocess.run(
        [sys.executable, str(src), "--quick", "--mode", "report",
         "--out", "tmp-decline-test.json"],
        capture_output=True, text=True, cwd="/tmp")
    assert r.returncode == 0, r.stderr[-800:]
    (pathlib.Path("/tmp") / "tmp-decline-test.json").unlink(missing_ok=True)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(fns)} tests passed")
