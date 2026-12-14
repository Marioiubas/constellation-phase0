#!/usr/bin/env python3
"""Regression tests: SFR kernel + observation-faithful admission engine.
Run: python3 tests/test_sfr_sim.py"""

import sys
import pathlib
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
import decline_policies as dpol  # noqa: E402
import sfr_sim as sf             # noqa: E402
import sfr_admission as sa       # noqa: E402


# ------------------------------------------------------------ kernel

def test_e2_target_is_optimal():
    for kind, t in (("static", 0), ("step", 200), ("ramp", 300)):
        c = sf.density(t, kind)
        b_e2 = sf.best_boundary(c, sf.RHO_TRUE, corrected=True)
        b_eq = sf.best_boundary(c, sf.RHO_TRUE, corrected=False)
        assert sf.frame_time(c, b_e2) <= sf.frame_time(c, b_eq) + 1e-9


def test_zero_secondary_pays_nothing():
    """Mechanical fix: b == NT is primary-only — no composite/transfer/sync."""
    c = sf.density(0, "static")
    assert abs(sf.frame_time(c, sf.NT) - sf.primary_only_time(c)) < 1e-12


def test_sfr_win_exists():
    c = sf.density(0, "static")
    b = sf.best_boundary(c, sf.RHO_TRUE)
    assert sf.primary_only_time(c) - sf.frame_time(c, b) > 2.0


# ------------------------------------------------------------ controller dynamics

def test_certificate_null_and_adversarial():
    """v3 gate closure: the null certificate (max pair conditional
    randomization mean over both order branches) must hold for the pointwise
    construction and must be VIOLATED by the legacy scalar time-averaged
    handicap on the adversarial world (profitable first half, losing second,
    delta on average)."""
    rng = np.random.default_rng(2)
    cfg = dict(scene="static", rho_fn=sa.rho_const, target=dpol.DELTA,
               horizon=2048)
    r = sa.run_cell(rng, cfg, 150)
    assert r["certified"], f"pointwise static cert_max {r['cert_max']:+.4f}"
    adv = sa.rho_adversarial(sa.CAL_FRAMES + 1024)
    rng = np.random.default_rng(2)
    cfg = dict(scene="static", rho_fn=adv, target=dpol.DELTA, horizon=2048)
    r_scalar = sa.run_cell(rng, cfg, 150, handicap_mode="scalar")
    assert not r_scalar["certified"], "legacy scalar handicap must FAIL"
    assert r_scalar["cert_max"] > dpol.DELTA + 0.3
    rng = np.random.default_rng(2)
    r_point = sa.run_cell(rng, cfg, 150, handicap_mode="pointwise")
    assert r_point["certified"], f"cert_max {r_point['cert_max']:+.4f}"
    k = int((r_point["enable"] >= 0).sum())
    assert dpol.wilson_ucb(k, 150) <= 0.03


def test_per_episode_L_restores_independent_trials():
    rng = np.random.default_rng(5)
    cfg = dict(scene="static", rho_fn=sa.rho_const, target=dpol.DELTA,
               horizon=2048)
    r = sa.run_cell(rng, cfg, 200, certify=False)
    assert len(r["L_hist"]) > 1, r["L_hist"]


def test_dynamics_step_settles():
    """Step response settles within travel bound + delay + estimator slack.
    Settle and oscillation are PER-EPISODE metrics (a cross-episode median
    trace manufactures spurious direction changes), and oscillation is
    measured over the RESPONSE interval, not only the steady state."""
    rng = np.random.default_rng(0)
    cfg = dict(scene="step", rho_fn=sa.rho_const, target=None, horizon=1400)
    r = sa.run_cell(rng, cfg, 8, dual_only=True, trace=True, forced_L=20)
    orc = np.array(r["oracle"])                 # (frames, eps): per-episode
    idx = max(150 - sa.CAL_FRAMES, 0)           # oracle under realized noise
    settles, oscs = [], []
    bound = 0
    for i in range(r["b_cmd"].shape[1]):
        bi = r["b_cmd"][:, i]      # COMMANDED boundary: the +/-1 dither on the
        oi = orc[:, i]             # executed boundary is designed excitation
        db = abs(int(oi[min(idx + 400, len(oi) - 1)])
                 - int(oi[max(idx - 5, 0)]))
        bound = max(bound, int(np.ceil(db / sa.CLAMP)) * sa.BOUNDARY_CADENCE
                    + sa.DELAY + 20)
        settles.append(
            sf.settle_time_arr(bi, oi, idx + 5, tol_tiles=2, hold=10))
        oscs.append(sf.direction_changes(bi.astype(int),
                                         start=idx, end=idx + 300))
    s_med, osc_med = float(np.median(settles)), float(np.median(oscs))
    assert 0 <= s_med <= bound, f"settle {s_med} vs bound {bound}"
    assert osc_med <= 10, f"response-interval oscillation: {osc_med}"


def test_dynamics_no_oracle_dependence_on_prior():
    """The controller starts from a wrong prior and converges via observable
    overlap tiles only — final boundary near oracle regardless of prior side."""
    for prior in (1.0, 3.0):
        rng = np.random.default_rng(3)
        cfg = dict(scene="static", rho_fn=sa.rho_const, target=None,
                   horizon=1400, rho_prior=prior)
        r = sa.run_cell(rng, cfg, 6, dual_only=True, trace=True, forced_L=20)
        b_end = np.median(r["b"][-100:])
        orc_end = float(np.median(np.array(r["oracle"])[-1]))
        assert abs(b_end - orc_end) <= 3, (prior, b_end, orc_end)
        assert r["rho_err"] < 0.15, (prior, r["rho_err"])


# ------------------------------------------------------------ admission gates

def test_gate_boundary_cells_all_scenes():
    """delta-boundary cells with the REAL controller in the arms: <=1% UCB."""
    for scene in ("static", "step", "ramp"):
        rng = np.random.default_rng(11)
        cfg = dict(scene=scene, rho_fn=sa.rho_const, target=dpol.DELTA,
                   horizon=3072)
        r = sa.run_cell(rng, cfg, 800)
        assert r["certified"], f"{scene}: cert_max {r['cert_max']:+.4f}"
        k = int((r["enable"] >= 0).sum())
        ucb = dpol.wilson_ucb(k, 800)
        assert ucb <= 0.010, f"{scene}: {k}/800, UCB {ucb:.2%}"


def test_gate_robustness_cells():
    """Spikes, nonuniform rho, timestamp loss, wrong prior — all at the delta
    boundary, all must hold the full 1% budget."""
    variants = (dict(spikes=True), dict(rho_fn=sa.rho_nonuniform),
                dict(ts_loss=0.3), dict(rho_prior=1.0))
    for i, v in enumerate(variants):
        rng = np.random.default_rng(20 + i)
        cfg = dict(scene="static", rho_fn=sa.rho_const, target=dpol.DELTA,
                   horizon=3072)
        cfg.update(v)
        r = sa.run_cell(rng, cfg, 800)
        assert r["certified"], f"{v}: cert_max {r['cert_max']:+.4f}"
        k = int((r["enable"] >= 0).sum())
        ucb = dpol.wilson_ucb(k, 800)
        assert ucb <= 0.010, f"{v}: {k}/800, UCB {ucb:.2%}"


def test_win_detected_with_real_controller():
    rng = np.random.default_rng(9)
    cfg = dict(scene="static", rho_fn=sa.rho_const, target=0.7, horizon=4096)
    r = sa.run_cell(rng, cfg, 400)
    assert r["certified"], f"win cell cert_max {r['cert_max']:+.4f}"
    assert r["ever"] > 0.80, f"win detection only {r['ever']:.1%}"


def test_bounded_utility_noncommutation():
    """C3 estimand order (admission-safety closure): the simulator must
    implement mean(clip(ft - deadline)) — clipping per measured frame BEFORE
    the window mean — on a window where the two orders provably differ."""
    scripted = [15.0, 9.8, 15.0, 9.8]           # deadline 10, cap 1:
    deadline = np.array([10.0])                 # mean(clip)=0.4, clip(mean)=1.0
    exp_mean_clip = np.mean(np.clip(np.array(scripted) - 10.0,
                                    -dpol.ARM_CAP, dpol.ARM_CAP))
    exp_clip_mean = np.clip(np.mean(scripted) - 10.0, -dpol.ARM_CAP,
                            dpol.ARM_CAP)
    assert abs(exp_mean_clip - exp_clip_mean) > 0.5   # genuinely non-commuting
    seg, W = 8, 4
    seq = {"i": 0}
    real_step = sa._step

    def stub_step(st, cfg, draws, tf, f_t, arm_dual, h_t):
        v = scripted[seq["i"] % 4] if seq["i"] // seg % 2 == 0 else 10.0
        seq["i"] += 1
        one = np.array([v])
        return one, one, one
    sa._step = stub_step
    try:
        mb, mr = sa._run_pair({}, {}, None,
                              np.zeros((1, 2 * seg)), np.zeros((1, 2 * seg)),
                              0, seg, W, np.array([False]), deadline)
    finally:
        sa._step = real_step
    # measured window of segment 0 sees scripted values cyclically
    win_vals = [scripted[(W + j) % 4] for j in range(seg - W)]
    want = np.mean(np.clip(np.array(win_vals) - 10.0, -dpol.ARM_CAP,
                           dpol.ARM_CAP))
    got = float(mb[0, 0])
    assert abs(got - want) < 1e-9, (got, want)
    assert abs(got - float(np.clip(np.mean(win_vals) - 10.0, -dpol.ARM_CAP,
                                   dpol.ARM_CAP))) > 0.3


def test_no_dependence_on_unobserved_tiles():
    """Decisions cannot depend on tile costs no device rendered: two worlds
    differing ONLY in rho(x) on tiles the secondary provably never touched
    must produce identical scores, decisions, and boundaries."""
    def make_rho(low_val):
        def f(x, t):
            r = np.full(sf.NT, sf.RHO_TRUE)
            r[:8] = low_val          # tiles 0..7: unobserved if boundary >= 8
            return r
        return f
    results = []
    for low_val in (0.3, 9.9):
        rng = np.random.default_rng(77)
        cfg = dict(scene="static", rho_fn=make_rho(low_val),
                   target=dpol.DELTA, horizon=2048)
        results.append(sa.run_cell(rng, cfg, 200, certify=False))
    a, b = results
    assert int(a["min_b_eff"].min()) >= 8, "boundary reached the altered tiles"
    assert int(b["min_b_eff"].min()) >= 8
    assert np.array_equal(a["enable"], b["enable"])
    assert set(a["scores"]) == set(b["scores"])
    for L in a["scores"]:
        assert np.allclose(a["scores"][L], b["scores"][L])
    assert np.array_equal(a["min_b_eff"], b["min_b_eff"])


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(fns)} tests passed")
