#!/usr/bin/env python3
"""Admission-policy statistics for the decline-logic simulator (DLS-1B pass).

PRODUCTION STOCHASTIC CONTRACT (v0.4 — DLS-1B-P closure)
--------------------------------------------------------
The production candidate is `policy_probe`: a betting e-process on RANDOMIZED
PAIRED PROBE SCORES, which makes the martingale null true BY CONSTRUCTION.

  Design: inference proceeds in consecutive block pairs. An independent fair
  coin C_k (known randomization, drawn independently of everything past)
  assigns the order (primary-only, dual-plan) or (dual-plan, primary-only)
  within pair k. The score is the order-corrected difference of observed
  block-mean frame times:

      S_k = W_primary(k) - W_dual(k)         (an estimate of the net saving)

  Because C_k is independent of F_{k-1} and slot-position drift cancels across
  the pair in expectation over the coin, E[S_k | F_{k-1}] equals the pair's
  conditional average net saving REGARDLESS of the autocorrelation of the
  underlying frame times. Under H0 (conditional net saving <= delta),
  E[S_k - delta | F_{k-1}] <= 0 holds by design — no dependence assumption on
  block means is needed. This is the blueprint's own §35 interleaved-A/B
  discipline, used as the source of statistical validity.

  C1  Block length L is frozen per statistical generation from the generation's
      OWN single burn-in of OBSERVED PRIMARY-ONLY frame times (v0.5: the
      counterfactual net margin is never consulted — production cannot see it).
      L affects only variance/power, never the validity of the martingale null.
  C2  Under the probe PROTOCOL (coin -> switch arm -> washout W (excluded) ->
      measure L -> switch -> washout W -> measure L), randomization gives
      E[S_k | F_{k-1}] = (pair-average net saving) + (residual carryover bias).
      Order randomization does NOT remove carryover (thermal, cache residency,
      clock hysteresis, dual effects persisting into later blocks) — VALIDITY
      COMES FROM THE DEBIT: scores are tested against DELTA + carry_bias(W, L),
      the worst-case residual bias under the declared envelope (M <= M_MAX,
      tau <= TAU_MAX, 0 <= h <= 1), so E[S_k - B - delta | F_{k-1}] <= 0 holds
      under H0 within the envelope. Arm-level clipping is 1-Lipschitz and
      cannot amplify the bias. The order-asymmetry diagnostic exists ONLY to
      DETECT envelope violations (fail-closed at Bonferroni-spent checkpoints);
      it is not, and must never be treated as, a source of validity.
      PRODUCTION RULE: any evidence that the calibrated M_MAX or TAU_MAX is
      exceeded must trigger a fail-closed disable or open a new statistical
      generation with a recalibrated envelope.
  C3  Estimand: the DECLARED BOUNDED-UTILITY treatment effect. The bound is
      applied PER ARM, PER FRAME — cost = clip(frame - deadline, +/-ARM_CAP) —
      BEFORE differencing, so E[S_k|F_{k-1}] equals exactly the pair-average
      difference of bounded arm utilities (post-difference clipping does NOT
      have this property and is forbidden). The ledger reports arm-level
      saturation, raw-vs-bounded score distortion (max and p99 per episode),
      and pairs touching either bound.

Kernel (DLS-1B-K, ruled PASS): K_t = prod(1 + lambda_t (Y_t - delta')) with
predictable bounded lambda is a nonnegative supermartingale under the null;
Ville's inequality gives time-uniform level alpha.

Comparators, NOT production: `policy_eprocess` applies the same kernel directly
to net block means — its C2 does NOT hold for autocorrelated frame times
(blocking reduces correlation; it does not create a martingale-difference
sequence), so it is finite-horizon empirically calibrated evidence only.
`policy_empirical_mixture` (formerly "confseq") is likewise calibration-only.
"""

import numpy as np
from scipy import stats

DELTA = 0.1
ALPHA_ADMIT = 0.005       # per-episode alpha spend (pre-registered budget: 1%)
N_MIN_FRAMES = 32
M_EFF_MIN = 8             # blocks — variance/betting warm-up floor, all policies
PHI_CEILING = 0.85
A_CLIP, B_CLIP = -1.5, 1.5    # ms, per-block clip range for the block-mean comparator
ARM_CAP = 1.0                 # ms, ARM-LEVEL bounded utility (contract C3, v0.5):
                              # each arm's per-frame cost is clip(frame - deadline,
                              # +/-ARM_CAP) BEFORE differencing, so the randomized
                              # score is unbiased for the declared bounded-utility
                              # effect (post-difference clipping broke that identity).
S_CAP = 2.0 * ARM_CAP         # implied score range; no post-difference clipping
CARRY_BOUND = 0.10            # ms, preregistered carryover-diagnostic bound kappa —
                              # the FAIL-CLOSED residual guard: a checkpointed test
                              # DETECTING |gamma| > kappa permanently blocks admission.
                              # Validity does NOT come from this guard; it comes from
                              # debiting the supported-envelope bias (carry_bias).
M_MAX, TAU_MAX = 0.6, 8.0     # declared supported carryover envelope (ms, frames)
B_BUDGET = 0.05               # ms, preregistered residual-bias budget: W is chosen
                              # as the smallest washout with carry_bias(W,L) <= this
PROBE_W = 16                  # frames, washout per arm switch — the CONSERVATIVE,
                              # QUANTIZED default. The smallest integer satisfying
                              # the 0.05 ms budget at the worst supported L (=16)
                              # is W=14 (B(14,16)=0.0480); 16 rounds up to a
                              # power-of-two-friendly value with extra margin
                              # (B(16,16)=0.0374, B(16,54)=0.0128).
PROBE_SPACING = 4             # post-enable probing: one probe pair per 4 pair slots
DIAG_CHECKPOINTS = (8, 16, 32, 64, 128, 256)   # pairs; Bonferroni alpha spending


def carry_bias(W, L, m_max=M_MAX, tau_max=TAU_MAX):
    """Conservative supported-envelope residual carryover bias on a measured
    window (ms): worst case has the state at m_max when the dual segment ends;
    it decays e^{-W/tau} through the washout, then averages over the L measured
    frames. Monotone in tau, so tau_max gives the envelope maximum:

        B(W,L) = m_max * e^{-W/tau} * (1 - e^{-L/tau}) / (L * (1 - e^{-1/tau}))

    Debited from every probe score before testing against DELTA — under the
    envelope, E[S_k - B | F_{k-1}] <= DELTA holds even with residual carryover,
    restoring the supermartingale null that washout alone cannot guarantee."""
    decay = np.exp(-W / tau_max)
    window_avg = (1.0 - np.exp(-L / tau_max)) / (L * (1.0 - np.exp(-1.0 / tau_max)))
    return float(m_max * decay * window_avg)
DISABLE_WINDOW = 16
DISABLE_CONSEC = 2
BURN_FRAMES = 128         # phi-estimation window; excluded from inference


def wilson_ucb(k, n, conf=0.95):
    if n == 0:
        return 1.0
    z = stats.norm.ppf(conf)
    p = k / n
    denom = 1 + z * z / n
    center = p + z * z / (2 * n)
    rad = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((center + rad) / denom)


# ------------------------------------------------------------ blocking (no oracle)

def block_len_for_phi(phi):
    """L ~ 8/(1-phi), floor 16, cap 64. NOTE: adjacent block-mean correlation is
    NOT phi^L — averaging leaves boundary-driven dependence (measured: ~0.045 at
    phi=0.5/L=16, ~0.06 at phi=0.8/L=41). The residual is reported per cell."""
    return int(min(64, max(16, np.ceil(8.0 / max(1e-6, 1.0 - phi)))))


def estimate_phi(burn, margin=0.10):
    """Per-episode lag-1 autocorrelation of the burn-in frames, then a
    conservative shift toward the ceiling. Returns per-episode phi_use."""
    d = burn - burn.mean(1, keepdims=True)
    num = (d[:, :-1] * d[:, 1:]).sum(1)
    den = np.maximum((d * d).sum(1), 1e-12)
    r1 = np.clip(num / den, 0.0, PHI_CEILING)
    return np.minimum(r1 + margin, PHI_CEILING)


def per_episode_block_len(net, burn_frames=BURN_FRAMES, forced_L=None):
    """PRODUCTION-FAITHFUL blocking (DLS-1B-P item 2): each episode estimates phi
    from its OWN single burn-in and freezes its own L for the generation — no
    cross-episode pooling, so episode outcomes stay independent Bernoulli trials
    for the Wilson gate, and phi-estimation uncertainty is fully expressed.
    phi is quantized to 0.05 steps so episodes group for vectorization.
    Returns (L per episode, phi_use per episode)."""
    phi_use = estimate_phi(net[:, :burn_frames])
    if forced_L is not None:
        return np.full(net.shape[0], int(forced_L), dtype=np.int64), phi_use
    qphi = np.round(phi_use / 0.05) * 0.05
    Ls = np.array([block_len_for_phi(p) for p in qphi], dtype=np.int64)
    return Ls, phi_use


def make_block_means(net, L, burn_frames=BURN_FRAMES):
    """Block means over the post-burn-in region. Returns (bm, offset_frames)."""
    inf = net[:, burn_frames:]
    M = inf.shape[1] // L
    return inf[:, :M * L].reshape(net.shape[0], M, L).mean(2), burn_frames


def adjacent_block_corr(bm):
    """Measured adjacent block-mean correlation, pooled over episodes."""
    d = bm - bm.mean(1, keepdims=True)
    num = (d[:, :-1] * d[:, 1:]).sum()
    den = np.maximum((d * d).sum(), 1e-12)
    return float(num / den)


# ------------------------------------------------------------ admission policies
# All return enable_block (index into bm, -1 = never), evaluated causally.


def _first_true(ok):
    any_ok = ok.any(1)
    return np.where(any_ok, ok.argmax(1), -1)


def _rescale(bm):
    """Clip to [A_CLIP, B_CLIP] and rescale to [0,1]; returns (y, delta_prime)."""
    y = (np.clip(bm, A_CLIP, B_CLIP) - A_CLIP) / (B_CLIP - A_CLIP)
    return y, (DELTA - A_CLIP) / (B_CLIP - A_CLIP)


def _bet_kernel(y, d0, m_eff, alpha):
    """Betting supermartingale on y in [0,1] against threshold d0, with
    PREDICTABLE WSR-style lambda (built from y_1..y_{j-1} only) and positivity
    cap. Returns first index where wealth crosses 1/alpha (>= m_eff), else -1.
    This kernel is DLS-1B-K (ruled PASS); validity of any policy built on it is
    exactly the validity of its null E[y_j | F_{j-1}] <= d0."""
    eps_n, M = y.shape
    lam_cap = 0.9 / max(d0, 1e-6)
    logK = np.zeros(eps_n)
    enable = np.full(eps_n, -1, dtype=np.int64)
    s1 = np.full(eps_n, 0.5)
    s2 = np.full(eps_n, 0.25)
    cnt = np.ones(eps_n)
    thresh = np.log(1.0 / alpha)
    for j in range(M):
        mu_prev = s1 / cnt
        var_prev = np.maximum(s2 / cnt, 1e-4)
        lam = np.sqrt(2.0 * np.log(1.0 / alpha)
                      / (var_prev * (j + 1) * np.log(j + 2.0)))
        lam = np.minimum(lam, lam_cap)
        yj = y[:, j]
        logK = logK + np.log1p(lam * (yj - d0))
        live = (enable < 0) & (j + 1 >= m_eff) & (logK >= thresh)
        enable[live] = j
        s1 = s1 + yj
        cnt = cnt + 1
        s2 = s2 + (yj - mu_prev) ** 2
    return enable


def arm_cost(frame_ms, deadline_ms):
    """Declared bounded per-frame utility (contract C3): clip(frame - deadline,
    +/-ARM_CAP), applied to EACH ARM before any differencing."""
    return np.clip(frame_ms - deadline_ms, -ARM_CAP, ARM_CAP)


def paired_scores(w_a, w_b, coins):
    """Order-corrected paired probe scores. w_a/w_b: (episodes, K) measured
    block means of the FIRST/SECOND segment of each pair (already arm costs);
    coin=1 -> order (primary, dual), coin=0 -> (dual, primary).
    S_k = W_primary - W_dual, an unbiased estimate (over the coin) of the
    pair-average bounded-utility treatment effect."""
    w_primary = np.where(coins == 1, w_a, w_b)
    w_dual = np.where(coins == 1, w_b, w_a)
    return w_primary - w_dual


def policy_probe(scores, coins, b_debit=0.0, alpha=ALPHA_ADMIT, k_min=None,
                 kappa=CARRY_BOUND):
    """PRODUCTION CANDIDATE: betting e-process on paired probe scores, tested
    against DELTA + b_debit — the supported-envelope carryover bias is CHARGED
    against the evidence (score_safe = S - B is equivalent), so the null
    E[S_k - B - DELTA | F_{k-1}] <= 0 holds under the envelope even with the
    residual carryover that washout leaves behind (~e^{-W/tau} of the state).

    The order-asymmetry diagnostic is a FAIL-CLOSED residual guard, not the
    source of validity: at fixed pair-count checkpoints (Bonferroni alpha
    spending across DIAG_CHECKPOINTS), if |gamma_hat| - z*se > kappa the episode
    is permanently blocked (envelope violation detected). No repeated pointwise
    certification remains anywhere in the admission path."""
    k_min = k_min if k_min is not None else max(4, M_EFF_MIN // 2)
    eps_n, K = scores.shape
    y = (scores + S_CAP) / (2.0 * S_CAP)
    d0 = (DELTA + b_debit + S_CAP) / (2.0 * S_CAP)
    lam_cap = 0.9 / max(d0, 1e-6)
    logK = np.zeros(eps_n)
    enable = np.full(eps_n, -1, dtype=np.int64)
    blocked = np.zeros(eps_n, dtype=bool)
    s1 = np.full(eps_n, 0.5)
    s2 = np.full(eps_n, 0.25)
    cnt = np.ones(eps_n)
    thresh = np.log(1.0 / alpha)
    z_diag = stats.norm.ppf(1.0 - 0.05 / (2 * len(DIAG_CHECKPOINTS)))
    nA = np.zeros(eps_n)
    nB = np.zeros(eps_n)
    sA = np.zeros(eps_n)
    sB = np.zeros(eps_n)
    ssq = np.zeros(eps_n)
    smu = np.zeros(eps_n)
    for k in range(K):
        yk = y[:, k]
        mu_prev = s1 / cnt
        var_prev = np.maximum(s2 / cnt, 1e-4)
        lam = np.minimum(np.sqrt(2.0 * np.log(1.0 / alpha)
                                 / (var_prev * (k + 1) * np.log(k + 2.0))), lam_cap)
        logK = logK + np.log1p(lam * (yk - d0))
        sk = scores[:, k]
        isA = coins[:, k] == 1
        nA += isA
        nB += ~isA
        sA += np.where(isA, sk, 0.0)
        sB += np.where(~isA, sk, 0.0)
        smu += sk
        ssq += sk * sk
        if (k + 1) in DIAG_CHECKPOINTS:
            with np.errstate(invalid="ignore", divide="ignore"):
                gamma = 0.5 * (sA / np.maximum(nA, 1) - sB / np.maximum(nB, 1))
                var_s = np.maximum((ssq - smu * smu / (k + 1))
                                   / np.maximum(k, 1), 1e-6)
                se_g = 0.5 * np.sqrt(var_s * (1 / np.maximum(nA, 1)
                                              + 1 / np.maximum(nB, 1)))
            violation = (nA >= 3) & (nB >= 3) & (np.abs(gamma) - z_diag * se_g
                                                 > kappa)
            blocked |= violation
        live = (enable < 0) & ~blocked & (k + 1 >= k_min) & (logK >= thresh)
        enable[live] = k
        s1 = s1 + yk
        cnt = cnt + 1
        s2 = s2 + (yk - mu_prev) ** 2
    return enable


def probe_disable_monitor(scores, enable_pair, window=6, consec=2, min_probes=3):
    """Post-enable monitoring on the (possibly sparse) probe stream: trailing
    t UCB of probe scores < DELTA for `consec` consecutive probes =>
    DISABLED_STICKY. The engine subsamples the stream to the production probe
    cadence before calling this."""
    eps_n, K = scores.shape
    disable = np.full(eps_n, -1, dtype=np.int64)
    active = enable_pair >= 0
    if not active.any():
        return disable
    consec_ct = np.zeros(eps_n, dtype=np.int64)
    tq = stats.t.ppf(0.95, window - 1)
    for k in range(K):
        w0 = max(0, k - window + 1)
        live = active & (enable_pair <= k) & (disable < 0) & (k - w0 + 1 >= min_probes)
        if not live.any():
            continue
        seg = scores[:, w0:k + 1]
        w = seg.shape[1]
        ucb = seg.mean(1) + tq * seg.std(1, ddof=1) / np.sqrt(w)
        bad = live & (ucb < DELTA)
        consec_ct = np.where(bad, consec_ct + 1, 0)
        fire = live & (consec_ct >= consec)
        disable[fire & (disable < 0)] = k
    return disable


def policy_eprocess(bm, m_min, alpha=ALPHA_ADMIT):
    """COMPARATOR ONLY (finite-horizon empirical calibration): the same betting
    kernel applied directly to net block means. Its null requires
    E[Y_j | F_{j-1}] <= delta', which autocorrelated frame times do NOT satisfy
    — blocking reduces correlation but does not create a martingale-difference
    sequence. The kernel itself is ruled PASS; this application is not."""
    y, d0 = _rescale(bm)
    return _bet_kernel(y, d0, max(m_min, M_EFF_MIN), alpha)


def policy_empirical_mixture(bm, m_min, alpha=ALPHA_ADMIT, rho_blocks=5.0):
    """Formerly 'confseq'. FINITE-HORIZON EMPIRICAL CALIBRATION ONLY — the
    normal-mixture boundary with a contemporaneous chi-square variance plug-in
    and data-dependent rho is NOT an always-valid confidence sequence (variance
    estimated from the same observations; pointwise bound; non-predictable
    plug-ins; heavy tails outside sub-Gaussian scope). Kept as a comparator."""
    eps_n, M = bm.shape
    m = np.arange(1, M + 1)
    csum = np.cumsum(bm, 1)
    csq = np.cumsum(bm * bm, 1)
    mean = csum / m
    var = np.maximum((csq - m * mean * mean) / np.maximum(m - 1, 1), 1e-12)
    m_eff = max(m_min, M_EFF_MIN)
    df = np.maximum(m - 1, 1)
    var_ucb = var * df[None, :] / np.maximum(stats.chi2.ppf(0.05, df), 1e-9)[None, :]
    rho = rho_blocks * var_ucb
    v = m[None, :] * var_ucb
    u = np.sqrt((v + rho) * (2 * np.log(1 / alpha) + np.log((v + rho) / rho)))
    lcb = mean - u / m[None, :]
    ok = (lcb > DELTA) & (m >= m_eff)[None, :]
    return _first_true(ok)


def checkpoint_blocks(L, horizon_inf, m_eff,
                      frame_marks=(128, 256, 512, 1024, 2048, 4096)):
    """Checkpoint schedule in BLOCK indices for adaptive L (timestamp fix): the
    test runs at the first block boundary AT or AFTER each declared frame mark,
    deduplicated, floored at m_eff. Alpha is spent over the DECLARED marks
    (conservative when dedup/floor drops some)."""
    M = horizon_inf // L
    mks = sorted({max(m_eff, int(np.ceil(f / L))) for f in frame_marks
                  if int(np.ceil(f / L)) <= M})
    return mks, len(frame_marks)


def policy_checkpoint(bm, m_min, L, alpha=ALPHA_ADMIT):
    """Predeclared checkpoints, Bonferroni alpha spending over the declared
    marks, Student-t LCB on block means at each checkpoint. (Percentile
    bootstrap was rejected empirically: cannot reach 0.1%-class tails from
    ~8 block means.)"""
    eps_n, M = bm.shape
    m_eff = max(m_min, M_EFF_MIN)
    mks, k_declared = checkpoint_blocks(L, M * L, m_eff)
    alpha_k = alpha / k_declared
    enable = np.full(eps_n, -1, dtype=np.int64)
    for mk in mks:
        x = bm[:, :mk]
        tq = stats.t.ppf(1 - alpha_k, mk - 1)
        lcb = x.mean(1) - tq * x.std(1, ddof=1) / np.sqrt(mk)
        hit = (lcb > DELTA) & (enable < 0)
        enable[hit] = mk - 1
    return enable


def policy_peek_t(bm, m_min, alpha=ALPHA_ADMIT):
    """Hazard exhibit: full-history t LCB at every block boundary, uncorrected."""
    eps_n, M = bm.shape
    m = np.arange(1, M + 1)
    csum = np.cumsum(bm, 1)
    csq = np.cumsum(bm * bm, 1)
    mean = csum / m
    var = np.maximum((csq - m * mean * mean) / np.maximum(m - 1, 1), 1e-12)
    m_eff = max(m_min, M_EFF_MIN)
    with np.errstate(invalid="ignore"):
        tq = stats.t.ppf(1 - alpha, np.maximum(m - 1, 1))
    lcb = mean - tq * np.sqrt(var / m)
    ok = (lcb > DELTA) & (m >= m_eff)[None, :]
    return _first_true(ok)


BLOCK_POLICIES = ("peek_t", "checkpoint", "empirical_mixture", "eprocess")
POLICIES = BLOCK_POLICIES + ("probe",)      # probe is engine-driven (paired scores)


def run_policy(name, bm, m_min, L):
    if name == "peek_t":
        return policy_peek_t(bm, m_min)
    if name == "checkpoint":
        return policy_checkpoint(bm, m_min, L)
    if name == "empirical_mixture":
        return policy_empirical_mixture(bm, m_min)
    return policy_eprocess(bm, m_min)


def disable_monitor(bm, enable_block):
    """Trailing-window t UCB < DELTA for DISABLE_CONSEC consecutive blocks =>
    DISABLED_STICKY. Sticky-down; no re-enable within a generation."""
    eps_n, M = bm.shape
    disable = np.full(eps_n, -1, dtype=np.int64)
    active = enable_block >= 0
    if not active.any():
        return disable
    consec = np.zeros(eps_n, dtype=np.int64)
    tq = stats.t.ppf(0.95, DISABLE_WINDOW - 1)
    for j in range(M):
        w0 = max(0, j - DISABLE_WINDOW + 1)
        live = active & (enable_block <= j) & (disable < 0) & (j - w0 + 1 >= 4)
        if not live.any():
            continue
        seg = bm[:, w0:j + 1]
        w = seg.shape[1]
        ucb = seg.mean(1) + tq * seg.std(1, ddof=1) / np.sqrt(w)
        bad = live & (ucb < DELTA)
        consec = np.where(bad, consec + 1, 0)
        fire = live & (consec >= DISABLE_CONSEC)
        disable[fire & (disable < 0)] = j
    return disable
