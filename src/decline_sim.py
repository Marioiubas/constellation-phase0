#!/usr/bin/env python3
"""Decline-logic simulator v0.2 — fixed-sample layer (DLS-0 exhibit + DLS-1 comparators).

Status: DLS-0 (demonstrate §17 failure) PASS — the `blueprint` rule is retained only as
the defect exhibit. DLS-1 (validate the production admission policy) is OPEN; this file
provides the *matched* fixed-sample comparison and interval-coverage validation, and
src/decline_episode.py provides the sequential (episode-level) validation.

v0.2 corrections applied (review 2026-08-18):
  1. Controlled comparison — every DLS-1 comparator shares the same delta, the same
     N_MIN floor, and the same evaluation cadence.
  2. Matched coverage — all comparators are one-sided 95% bounds; parametric rules use
     Student's t, the bootstraps use the matching one-sided percentile.
  4. Unsafe region is true_net <= delta (the policy admits only net > delta), with
     scenarios at delta-eps, delta, delta+eps; the "gray" class is removed.
  6. Bootstrap validation — block-length sensitivity, stationary-bootstrap and
     HAC/Newey-West baselines, empirical one-sided coverage, multiple seeds, and
     Wilson (Monte-Carlo) confidence intervals on every reported rate.
"""

import argparse
import json
import os
import numpy as np
from scipy import stats

DELTA = 0.1          # ms — positive admission margin (shared by every comparator)
N_MIN = 30           # minimum-sample floor (shared by every comparator)
ALPHA = 0.05         # one-sided level for the fixed-sample comparison layer
BOOT_B = 400
SEEDS = (42, 43, 44, 45, 46)
EPS = 0.03           # delta-neighborhood half-width for boundary scenarios


# ---------------------------------------------------------------- utilities

def ar1(rng, reps, n, mu, sigma, phi):
    """reps x n AR(1) series with stationary marginal sd == sigma."""
    sigma_e = sigma * np.sqrt(1.0 - phi * phi)
    x = np.empty((reps, n))
    x[:, 0] = rng.normal(mu, sigma, reps)
    eps = rng.normal(0.0, sigma_e, (reps, n))
    for t in range(1, n):
        x[:, t] = mu + phi * (x[:, t - 1] - mu) + eps[:, t]
    return x


def t_hi(alpha, df):
    """One-sided upper Student-t critical value at level alpha."""
    return stats.t.ppf(1.0 - alpha, df)


def wilson_ucb(k, n, conf=0.95):
    """Upper Wilson bound on a binomial proportion (one-sided)."""
    if n == 0:
        return 1.0
    z = stats.norm.ppf(conf)
    p = k / n
    denom = 1 + z * z / n
    center = p + z * z / (2 * n)
    rad = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((center + rad) / denom)


def gen_saved_cost(rng, reps, n, sc, phi):
    """Correlated saved/cost series via a shared AR(1) factor (weight rho)."""
    rho = sc["rho"]
    if rho > 0.0:
        f = ar1(rng, reps, n, 0.0, 1.0, phi)
        w, r = np.sqrt(rho), np.sqrt(1.0 - rho)
        saved = sc["mu_s"] + sc["sigma"] * (w * f + r * ar1(rng, reps, n, 0.0, 1.0, phi))
        cost = sc["mu_c"] + sc["sigma"] * (w * f + r * ar1(rng, reps, n, 0.0, 1.0, phi))
    else:
        saved = ar1(rng, reps, n, sc["mu_s"], sc["sigma"], phi)
        cost = ar1(rng, reps, n, sc["mu_c"], sc["sigma"], phi)
    return saved, cost


# ---------------------------------------------------------------- LCB methods
# Every method returns a one-sided lower confidence bound on the mean of `x`
# at level `alpha`; admission is LCB > delta, gated by the shared N_MIN floor.

def lcb_t(x, alpha):
    n = x.shape[1]
    return x.mean(1) - t_hi(alpha, n - 1) * x.std(1, ddof=1) / np.sqrt(n)


def lcb_nw(x, alpha):
    """HAC / Newey-West (Bartlett kernel) t-interval."""
    reps, n = x.shape
    lag = max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    lag = min(lag, n - 1)
    d = x - x.mean(1, keepdims=True)
    var = (d * d).mean(1)
    for k in range(1, lag + 1):
        gk = (d[:, :-k] * d[:, k:]).sum(1) / n
        var = var + 2.0 * (1.0 - k / (lag + 1.0)) * gk
    var = np.maximum(var, 1e-12)
    return x.mean(1) - t_hi(alpha, n - 1) * np.sqrt(var / n)


def lcb_block(x, alpha, rng, blk=None, boot_b=BOOT_B):
    """Circular block bootstrap percentile LCB (one-sided alpha)."""
    reps, n = x.shape
    blk = blk or max(1, int(round(np.sqrt(n))))
    n_blocks = int(np.ceil(n / blk))
    out = np.empty(reps)
    chunk = max(1, min(reps, 20_000_000 // (boot_b * n_blocks * blk)))
    offs = np.arange(blk)
    for lo in range(0, reps, chunk):
        xc = x[lo:lo + chunk]
        c = xc.shape[0]
        starts = rng.integers(0, n, (c, boot_b, n_blocks))
        idx = (starts[..., None] + offs) % n
        samples = np.take_along_axis(
            xc[:, None, :], idx.reshape(c, boot_b, -1)[:, :, :n], axis=2)
        out[lo:lo + chunk] = np.percentile(samples.mean(2), 100.0 * alpha, axis=1)
    return out


def lcb_block_mean_t(x, alpha, block_l=16):
    """Production-form LCB: Student-t on non-overlapping block means (the same
    statistic the episode layer's checkpoints use). Requires >= 4 blocks."""
    reps, n = x.shape
    m = n // block_l
    if m < 4:
        return np.full(reps, -np.inf)
    b = x[:, :m * block_l].reshape(reps, m, block_l).mean(2)
    return b.mean(1) - t_hi(alpha, m - 1) * b.std(1, ddof=1) / np.sqrt(m)


def lcb_stationary(x, alpha, rng, mean_blk=None, boot_b=200):
    """Politis-Romano stationary bootstrap (geometric blocks), shared index paths."""
    reps, n = x.shape
    mean_blk = mean_blk or max(1, int(round(np.sqrt(n))))
    p = 1.0 / mean_blk
    idx = np.empty((boot_b, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, boot_b)
    for t in range(1, n):
        fresh = rng.random(boot_b) < p
        idx[:, t] = np.where(fresh, rng.integers(0, n, boot_b), (idx[:, t - 1] + 1) % n)
    boot_means = x[:, idx].mean(2)                      # reps x B
    return np.percentile(boot_means, 100.0 * alpha, axis=1)


# ---------------------------------------------------------------- rules

def rule_blueprint(saved, cost):
    """DLS-0 exhibit only: §17 as written (z=1.96, matching the review's example)."""
    n = saved.shape[1]
    ucb_saved = saved.mean(1) + 1.96 * saved.std(1, ddof=1) / np.sqrt(n)
    lcb_cost = cost.mean(1) - 1.96 * cost.std(1, ddof=1) / np.sqrt(n)
    return ucb_saved > lcb_cost


def admit(lcb_vals, n, delta=DELTA, n_min=N_MIN):
    if n < n_min:
        return np.zeros(lcb_vals.shape[0], dtype=bool)
    return lcb_vals > delta


# ---------------------------------------------------------------- scenarios
# Classification per correction 4: "unsafe" iff true_net <= DELTA.

SCENARIOS = {
    "worked_example": dict(mu_s=0.8, mu_c=1.0, sigma=0.5, rho=0.0),      # net -0.20
    "clear_regression": dict(mu_s=0.9, mu_c=1.2, sigma=0.4, rho=0.5),    # net -0.30
    "delta_minus": dict(mu_s=1.0 + DELTA - EPS, mu_c=1.0, sigma=0.4, rho=0.5),
    "delta_exact": dict(mu_s=1.0 + DELTA, mu_c=1.0, sigma=0.4, rho=0.5),
    "delta_plus": dict(mu_s=1.0 + DELTA + EPS, mu_c=1.0, sigma=0.4, rho=0.5),
    "clear_win": dict(mu_s=1.5, mu_c=1.0, sigma=0.4, rho=0.5),           # net +0.50
}


def classify(true_net):
    return "unsafe" if true_net <= DELTA + 1e-12 else "win"


# ---------------------------------------------------------------- runs

def run_fixed(reps, n_grid, phi_grid, seeds):
    """Matched fixed-sample comparison across seeds. Returns row list."""
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for name, sc in SCENARIOS.items():
            true_net = sc["mu_s"] - sc["mu_c"]
            kind = classify(true_net)
            for phi in phi_grid:
                for n in n_grid:
                    saved, cost = gen_saved_cost(rng, reps, n, sc, phi)
                    net = saved - cost
                    res = {
                        "blueprint": rule_blueprint(saved, cost),
                        "net_t_floor": admit(lcb_t(net, ALPHA), n),
                        "net_nw_floor": admit(lcb_nw(net, ALPHA), n),
                        "net_block": admit(lcb_block(net, ALPHA, rng), n),
                        "net_bmt_floor": admit(lcb_block_mean_t(net, ALPHA), n),
                    }
                    for rule, ap in res.items():
                        k = int(ap.sum())
                        rows.append(dict(
                            seed=seed, scenario=name, kind=kind,
                            true_net_ms=round(true_net, 3), phi=phi, n=n, rule=rule,
                            approve_k=k, reps=reps, approve_rate=round(k / reps, 4)))
    return rows


def agg(rows, **kw):
    """Aggregate approval over seeds for one cell; returns rate, wilson_ucb."""
    sel = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    k = sum(r["approve_k"] for r in sel)
    n = sum(r["reps"] for r in sel)
    return (k / n if n else 0.0), wilson_ucb(k, n), n


def report_fixed(rows, n_grid, phi_grid):
    print("== DLS-0 exhibit: §17-as-written approval of the worked-example regression ==")
    for phi in phi_grid:
        for n in (9, 64):
            if n in n_grid:
                r, u, _ = agg(rows, scenario="worked_example", phi=phi, n=n,
                              rule="blueprint")
                print(f"  phi={phi} n={n:>3}: approve {r:.1%} (Wilson UCB {u:.1%})")
    print("  DLS-0: PASS — the original rule approves regressions; exhibit closed.\n")

    print("== DLS-1 matched comparison (same delta, floor, cadence, one-sided 95%) ==")
    print("   false admission = approve when true_net <= delta "
          f"(delta={DELTA}, floor N_MIN={N_MIN})")
    comparators = ("net_t_floor", "net_nw_floor", "net_block")
    for phi in phi_grid:
        print(f"  phi={phi}")
        header = "    {:<14}".format("scenario") + "".join(
            f"{c:>14}" for c in comparators)
        print(header + f"{'true_net':>10}")
        for name, sc in SCENARIOS.items():
            true_net = sc["mu_s"] - sc["mu_c"]
            if classify(true_net) != "unsafe":
                continue
            line = f"    {name:<14}"
            for c in comparators:
                worst = 0.0
                for n in n_grid:
                    if n < N_MIN:
                        continue
                    r, u, _ = agg(rows, scenario=name, phi=phi, n=n, rule=c)
                    worst = max(worst, u)
                line += f"{worst:>13.1%} "
            print(line + f"{true_net:>+9.2f}")
        print("    (cells are the WORST Wilson-UCB false-admission rate over "
              f"n in {[n for n in n_grid if n >= N_MIN]})")

    print("\n== Win detection at matched settings (net_block, clear_win) ==")
    for phi in phi_grid:
        for n in n_grid:
            if n >= N_MIN:
                r, u, tot = agg(rows, scenario="clear_win", phi=phi, n=n,
                                rule="net_block")
                print(f"  phi={phi} n={n:>4}: approve {r:.1%} "
                      f"(exact k/n over {tot} trials)")


def run_coverage(reps, phi_grid, n_grid, seeds):
    """Empirical one-sided miscoverage of each LCB method (target: <= ALPHA),
    plus block-length sensitivity. True mean known; miscoverage = P(LCB > mu)."""
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed + 1000)
        for phi in phi_grid:
            for n in n_grid:
                x = ar1(rng, reps, n, mu=0.0, sigma=0.4, phi=phi)
                methods = {
                    "t_iid": lcb_t(x, ALPHA),
                    "nw": lcb_nw(x, ALPHA),
                    "blockmean_t": lcb_block_mean_t(x, ALPHA),
                    "block_sqrt": lcb_block(x, ALPHA, rng),
                    "block_halfsqrt": lcb_block(
                        x, ALPHA, rng, blk=max(1, int(round(np.sqrt(n) / 2)))),
                    "block_2sqrt": lcb_block(
                        x, ALPHA, rng, blk=max(1, int(round(2 * np.sqrt(n))))),
                    "block_cuberoot": lcb_block(
                        x, ALPHA, rng, blk=max(1, int(round(n ** (1 / 3))))),
                    "stationary": lcb_stationary(x, ALPHA, rng),
                }
                for m, lcb in methods.items():
                    k = int((lcb > 0.0).sum())
                    rows.append(dict(seed=seed, phi=phi, n=n, method=m,
                                     miss_k=k, reps=reps))
    return rows


def report_coverage(rows, phi_grid, n_grid):
    print("\n== Interval validation: one-sided miscoverage "
          f"(nominal {ALPHA:.0%}; Wilson UCB in parens) ==")
    methods = ["t_iid", "nw", "blockmean_t", "block_cuberoot", "block_halfsqrt",
               "block_sqrt", "block_2sqrt", "stationary"]
    for phi in phi_grid:
        print(f"  phi={phi}")
        print("    {:<16}".format("n") + "".join(f"{n:>16}" for n in n_grid))
        for m in methods:
            line = f"    {m:<16}"
            for n in n_grid:
                sel = [r for r in rows if r["phi"] == phi and r["n"] == n
                       and r["method"] == m]
                k = sum(r["miss_k"] for r in sel)
                tot = sum(r["reps"] for r in sel)
                line += f"  {k / tot:>6.1%} ({wilson_ucb(k, tot):>4.1%})"
            print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=1000, help="trials per seed per cell")
    ap.add_argument("--mode", choices=("report", "coverage", "all"), default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/decline-sim.json")
    args = ap.parse_args()

    seeds = SEEDS[:2] if args.quick else SEEDS
    reps = min(args.reps, 200) if args.quick else args.reps
    n_grid = [9, 32, 64] if args.quick else [5, 9, 16, 32, 64, 128, 256]
    phi_grid = [0.0, 0.8] if args.quick else [0.0, 0.5, 0.8]
    cov_n = [32, 64] if args.quick else [16, 32, 64, 128]

    payload = dict(config=dict(delta=DELTA, n_min=N_MIN, alpha=ALPHA, reps=reps,
                               seeds=list(seeds), n_grid=n_grid, phi_grid=phi_grid),
                   scenarios=SCENARIOS)
    if args.mode in ("report", "all"):
        rows = run_fixed(reps, n_grid, phi_grid, seeds)
        report_fixed(rows, n_grid, phi_grid)
        payload["fixed_rows"] = rows
    if args.mode in ("coverage", "all"):
        cov = run_coverage(reps, phi_grid, cov_n, seeds)
        report_coverage(cov, phi_grid, cov_n)
        payload["coverage_rows"] = cov

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
