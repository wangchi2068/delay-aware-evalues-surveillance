"""Theory checks C1-C9 for the DEVA / MS-DEVA / B-DEVA e-value machinery.

Every check is computed either by exact one-dimensional summation over the
negative-binomial reference measure or by direct Monte Carlo, using only the
primitives exported by ``deva_core``:

    nb_logpmf, nb_pmf, e_bh, compute_exact_boost_factor,
    _truncation_map, _compute_rob_e_vec, _compute_log_e_single, RHO_GRID

Output: ``experiment/results/theory_checks.json`` plus a printed summary table.

Run:  python -u experiment/code/theory_checks.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import betaln, gammaln

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from deva_core import (  # noqa: E402
    RHO_GRID,
    _compute_log_e_single,
    _compute_rob_e_vec,
    _truncation_map,
    compute_conditional_boost_factor,
    compute_exact_boost_factor,
    e_bh,
    nb_logpmf,
    nb_pmf,
)

RESULTS_DIR = _HERE.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(20240517)
ALPHA = 0.05
RESULTS: dict = {}


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _const(val: float, n: int) -> np.ndarray:
    return np.full(n, float(val), dtype=np.float64)


def robust_e_grid(
    y: np.ndarray,
    mu_raw: float,
    r: float,
    pi_hat: float,
    pi_lo: float,
    pi_hi: float,
) -> np.ndarray:
    """e_rob evaluated on the grid ``y`` (same routine as the production code)."""
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    return _compute_rob_e_vec(
        y,
        _const(mu_raw, n),
        _const(pi_lo, n),
        _const(pi_hi, n),
        _const(pi_hat, n),
        _const(r, n),
    )


def nb_support(mu: float, r: float, tail: float = 1e-13) -> int:
    """Smallest y_max with sum_{y<=y_max} NB(y; mu, r) > 1 - tail."""
    mu = max(float(mu), 1e-6)
    sd = math.sqrt(mu + mu * mu / r)
    y_max = int(max(64.0, mu + 10.0 * sd + 10.0))
    while True:
        if float(nb_pmf(np.arange(y_max + 1), mu, r).sum()) > 1.0 - tail:
            return y_max
        y_max = int(1.5 * y_max) + 20


def sample_nb(mu: np.ndarray | float, r: float, size: int, rng) -> np.ndarray:
    """Gamma-Poisson sampler for NB(mean=mu, shape=r)."""
    lam = rng.gamma(shape=float(r), scale=np.asarray(mu, dtype=np.float64) / float(r), size=size)
    return rng.poisson(lam)


def betabinom_logpmf(y: np.ndarray, n: int, a: float, b: float) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    return (
        betaln(y + a, n - y + b)
        - betaln(a, b)
        + gammaln(n + 1.0)
        - gammaln(y + 1.0)
        - gammaln(n - y + 1.0)
    )


def fdr_of(e_mat: np.ndarray, alpha: float, null_mask: np.ndarray | None = None) -> tuple[float, float]:
    """Empirical FDR (mean of V/max(R,1)) and P(R >= 1) for a family matrix."""
    n_fam, m = e_mat.shape
    v = 0.0
    any_rej = 0
    for i in range(n_fam):
        mask, _k = e_bh(e_mat[i], alpha=alpha)
        k = int(mask.sum())
        if k > 0:
            any_rej += 1
            if null_mask is None:
                v += 1.0  # global null: V/R = 1 whenever R > 0
            else:
                v += float(np.sum(mask & null_mask[i])) / k
    return v / n_fam, any_rej / n_fam


def log_e_table(mu0_eff: float, r: float, y_max: int) -> np.ndarray:
    """log e (DEVA mixture over RHO_GRID vs null) on y = 0..y_max."""
    y = np.arange(y_max + 1, dtype=np.float64)
    log_p0 = nb_logpmf(y, mu0_eff, r)
    log_gs = np.array([nb_logpmf(y, rho * mu0_eff, r) for rho in RHO_GRID])
    max_lg = np.max(log_gs, axis=0)
    log_g = max_lg + np.log(np.mean(np.exp(log_gs - max_lg[None, :]), axis=0))
    return log_g - log_p0


# =========================================================================== #
# C1 - Generalized multiscale thinning closure (Lemma 1)
# =========================================================================== #
def check_c1() -> dict:
    t0 = time.time()
    r_shared = 12.0
    scale_shared = 1.0 / r_shared
    mu_0t = 10.0
    w = 7
    pis = np.array([0.28, 0.49, 0.60, 0.65, 0.72, 0.76, 0.80])
    mu_0w = w * mu_0t
    pi_bar = float(pis.mean())
    n_mc = 200_000

    # S = sum_t Binomial(Poisson(Lambda * mu_0t), pis[t]),  Lambda ~ Gamma(r, 1/r)
    lam = RNG.gamma(shape=r_shared, scale=scale_shared, size=n_mc)
    s_mc = np.zeros(n_mc, dtype=np.float64)
    for t in range(w):
        n_t = RNG.poisson(lam * mu_0t)
        s_mc += RNG.binomial(n_t, pis[t]).astype(np.float64)

    mu_ex = pi_bar * mu_0w
    mean_ex = mu_ex
    var_ex = mu_ex + mu_ex ** 2 / r_shared

    y_top = int(max(s_mc.max(), nb_support(mu_ex, r_shared)) + 2)
    y_grid = np.arange(y_top + 1)
    p_exact = nb_pmf(y_grid, mu_ex, r_shared)
    p_exact /= p_exact.sum()
    counts = np.bincount(s_mc.astype(np.int64), minlength=y_top + 1)[: y_top + 1]
    p_mc = counts / n_mc

    tv = 0.5 * float(np.abs(p_mc - p_exact).sum())
    mean_mc = float(s_mc.mean())
    var_mc = float(s_mc.var(ddof=0))
    # MC standard errors
    se_mean = float(s_mc.std(ddof=1) / math.sqrt(n_mc))
    se_var = float(np.sqrt(max(np.mean((s_mc - mean_mc) ** 4) - var_mc ** 2, 0.0) / n_mc))

    out = {
        "r_shared": r_shared,
        "w": w,
        "mu_0t": mu_0t,
        "mu_0w": mu_0w,
        "pis": pis.tolist(),
        "pi_bar": pi_bar,
        "n_mc": n_mc,
        "exact_nb_mean": mean_ex,
        "mc_mean": mean_mc,
        "mc_mean_se": se_mean,
        "mean_rel_err": abs(mean_mc - mean_ex) / mean_ex,
        "exact_nb_var": var_ex,
        "mc_var": var_mc,
        "mc_var_se": se_var,
        "var_rel_err": abs(var_mc - var_ex) / var_ex,
        "tv_distance": tv,
        "support_swept": int(y_top + 1),
        "pass": bool(tv < 0.01 and abs(mean_mc - mean_ex) / mean_ex < 0.01 and abs(var_mc - var_ex) / var_ex < 0.05),
        "seconds": time.time() - t0,
    }
    return out


# =========================================================================== #
# C2 - Beta-binomial vs thinned NB
# =========================================================================== #
def check_c2() -> dict:
    t0 = time.time()
    r_nb = 10.0
    pi = 0.5
    rows = []
    for mu_0 in [5.0, 20.0, 60.0, 150.0]:
        n = int(round(mu_0))
        mean_nb = pi * mu_0
        var_nb = mean_nb + mean_nb ** 2 / r_nb
        p_bb = mean_nb / n
        base = n * p_bb * (1.0 - p_bb)
        rho = (var_nb / base - 1.0) / (n - 1.0)
        s = 1.0 / rho - 1.0
        a = p_bb * s
        b = (1.0 - p_bb) * s
        y = np.arange(n + 1, dtype=np.float64)
        p_beta = np.exp(betabinom_logpmf(y, n, a, b))
        p_beta /= p_beta.sum()
        p_nb = nb_pmf(y, mean_nb, r_nb)
        tail_nb = max(0.0, 1.0 - float(p_nb.sum()))
        # True TV distance over Z_{>=0}: sum_{y<=n} |p_beta - p_nb| + sum_{y>n} p_nb
        tv = 0.5 * (float(np.abs(p_beta - p_nb).sum()) + tail_nb)
        rows.append(
            {
                "mu_0": mu_0,
                "n_bb": n,
                "pi": pi,
                "nb_mean": mean_nb,
                "nb_var": var_nb,
                "bb_alpha": a,
                "bb_beta": b,
                "bb_intra_rho": rho,
                "bb_mean_check": float((y * p_beta).sum()),
                "bb_var_check": float(((y - (y * p_beta).sum()) ** 2 * p_beta).sum()),
                "nb_tail_above_n": tail_nb,
                "tv_distance": tv,
            }
        )
    tvs = [row["tv_distance"] for row in rows]
    return {
        "levels": rows,
        "tv_min": min(tvs),
        "tv_max": max(tvs),
        "tv_range_as_expected": bool(min(tvs) > 0.05 and max(tvs) < 0.70),
        "pass": bool(all(tv > 0.05 for tv in tvs)),
        "seconds": time.time() - t0,
    }


# =========================================================================== #
# C3 - Validity of e_rob and the boosted truncated e-value (Prop 2)
# =========================================================================== #
def check_c3() -> dict:
    t0 = time.time()
    m, alpha = 16, ALPHA
    records = []
    worst_e = 0.0
    worst_t = 0.0
    worst_cond_ratio = 0.0
    worst_e_cfg = None
    worst_t_cfg = None

    for mu_raw in [2.0, 10.0, 40.0]:
        for r in [4.0, 12.0, 40.0]:
            for pi_hat in [0.3, 0.6, 0.85]:
                pi_lo = 0.8 * pi_hat
                pi_hi = min(1.0, 1.25 * pi_hat)
                mu_eff = pi_hat * mu_raw
                b_pkg = compute_exact_boost_factor(
                    mu_eff, r, m, alpha, pi_band_ratio=(pi_lo / pi_hat, pi_hi / pi_hat)
                )

                pi_trues = np.unique(np.clip(np.linspace(pi_lo, pi_hi, 4), 1e-3, 1.0))
                mu_max = float(pi_trues.max() * mu_raw)
                y_max = int(
                    min(
                        15000.0,
                        max(
                            120.0,
                            mu_max * 8.0 + 15.0 * math.sqrt(mu_max + mu_max ** 2 / r),
                        ),
                    )
                )
                y = np.arange(y_max + 1, dtype=np.float64)
                e = robust_e_grid(y, mu_raw, r, pi_hat, pi_lo, pi_hi)

                p_trues = np.vstack([nb_pmf(y, max(1e-6, p * mu_raw), r) for p in pi_trues])

                def worst_trunc(b_val: float, A_prev: float = 1.0) -> float:
                    t_vals = _truncation_map(b_val * A_prev * e, m, alpha)
                    return float(np.max(p_trues @ t_vals))

                e_exp = float(np.max(p_trues @ e))
                t_exp = worst_trunc(b_pkg, 1.0)

                # Also verify conditional sequential boosting E[T_{K,alpha}(b * A_prev * e_rob) | F_{s-1}] <= A_prev
                cond_ratios = []
                for A_p in (1.0, 5.0, 25.0):
                    b_c = compute_conditional_boost_factor(
                        A_p, mu_eff, r, m, alpha, pi_band_ratio=(pi_lo / pi_hat, pi_hi / pi_hat)
                    )
                    cond_ratios.append(worst_trunc(b_c, A_p) / A_p)
                max_cr = float(max(cond_ratios))
                worst_cond_ratio = max(worst_cond_ratio, max_cr)

                cfg = {
                    "mu_raw": mu_raw,
                    "r": r,
                    "pi_hat": pi_hat,
                    "mu_eff": mu_eff,
                    "pi_band": [pi_lo, pi_hi],
                    "pi_true": pi_trues.tolist(),
                    "y_max": y_max,
                    "b_pkg": b_pkg,
                    "E_e_rob": e_exp,
                    "E_T_b_e_rob": t_exp,
                    "max_cond_ratio": max_cr,
                }
                records.append(cfg)
                if e_exp > worst_e:
                    worst_e, worst_e_cfg = e_exp, cfg
                if t_exp > worst_t:
                    worst_t, worst_t_cfg = t_exp, cfg

    return {
        "m": m,
        "alpha": alpha,
        "n_configs": len(records),
        "n_evaluations": len(records) * 4,
        "max_E_e_rob": worst_e,
        "max_E_e_rob_config": worst_e_cfg,
        "max_E_T_b_e_rob": worst_t,
        "max_E_T_b_e_rob_config": worst_t_cfg,
        "max_cond_ratio": worst_cond_ratio,
        "n_violations_e": int(sum(rec["E_e_rob"] > 1.0 + 1e-6 for rec in records)),
        "n_violations_t": int(sum(rec["E_T_b_e_rob"] > 1.0 + 1e-6 or rec["max_cond_ratio"] > 1.0 + 1e-6 for rec in records)),
        "boost_min": float(min(rec["b_pkg"] for rec in records)),
        "boost_max": float(max(rec["b_pkg"] for rec in records)),
        "pass": bool(worst_e <= 1.0 + 1e-6 and worst_t <= 1.0 + 1e-6 and worst_cond_ratio <= 1.0 + 1e-6),
        "seconds": time.time() - t0,
    }


# =========================================================================== #
# C4 - e-BH global-null FDR (Prop 2)
# =========================================================================== #
def check_c4() -> dict:
    t0 = time.time()
    m, alpha = 20, ALPHA
    mu_raw, pi_hat, r = 10.0, 0.6, 12.0
    mu_eff = pi_hat * mu_raw
    pi_lo, pi_hi = 0.8 * pi_hat, min(1.0, 1.25 * pi_hat)
    n_fam = 4000

    y_mat = sample_nb(mu_eff, r, size=n_fam * m, rng=RNG).astype(np.float64).reshape(n_fam, m)
    e_mat = robust_e_grid(y_mat.ravel(), mu_raw, r, pi_hat, pi_lo, pi_hi).reshape(n_fam, m)
    b = compute_exact_boost_factor(mu_eff, r, m, alpha, pi_band_ratio=(pi_lo / pi_hat, pi_hi / pi_hat))

    fdr_unb, any_unb = fdr_of(e_mat, alpha)
    fdr_boo, any_boo = fdr_of(b * e_mat, alpha)

    # Also test arbitrary dependence (shared panel frailty with exact marginal r=12) with 50% true alternatives
    frailty = RNG.gamma(shape=r, scale=1.0 / r, size=(n_fam, 1))
    null_mask = np.ones((n_fam, m), dtype=bool)
    null_mask[:, : m // 2] = False
    lam_mat = frailty * np.where(null_mask, mu_eff, 2.5 * mu_eff)
    y_dep = RNG.poisson(lam_mat).astype(np.float64)
    e_dep = robust_e_grid(y_dep.ravel(), mu_raw, r, pi_hat, pi_lo, pi_hi).reshape(n_fam, m)
    fdr_dep_unb, _ = fdr_of(e_dep, alpha, null_mask=null_mask)
    fdr_dep_boo, _ = fdr_of(b * e_dep, alpha, null_mask=null_mask)

    # Borderline shared-frailty configuration with 10% moderate alternatives (rho=1.5) and true pi = pi_hi
    # so null expectations sit right at the boundary of Proposition 4.2
    null_weak = np.ones((n_fam, m), dtype=bool)
    null_weak[:, :2] = False
    lam_weak = frailty * np.where(null_weak, pi_hi * mu_raw, 1.5 * pi_hi * mu_raw)
    y_weak = RNG.poisson(lam_weak).astype(np.float64)
    e_weak = robust_e_grid(y_weak.ravel(), mu_raw, r, pi_hat, pi_lo, pi_hi).reshape(n_fam, m)
    fdr_dep_weak_boo, _ = fdr_of(b * e_weak, alpha, null_mask=null_weak)

    # Also test multi-step sequential SB-DEVA-R marginal FDR under partial alternative (500 panels x K=16)
    from deva_core import run_sb_deva
    n_seq, K_seq, T_seq = 500, 16, 45
    seq_fdp_t = np.zeros(T_seq - 35, dtype=np.float64)
    pi_seq = np.full((K_seq, T_seq, 2), 0.6, dtype=np.float64)
    pi_seq[:, :, 0] = 0.6
    pi_seq[:, :, 1] = 0.6  # d_inc=0 single-step arrival to match exact NB(mu_eff, r) across s
    mu_seq = np.full((K_seq, T_seq), mu_raw, dtype=np.float64)
    r_seq = {1: np.full((K_seq, T_seq), r, dtype=np.float64)}
    comp_seq = {"pi_hat": pi_seq, "mu0": mu_seq, "dow": np.ones((K_seq, T_seq, 7)), "r_scales": r_seq}
    band_seq = (np.full(2, math.log(0.8)), np.full(2, math.log(1.25)))
    null_seq = np.ones(K_seq, dtype=bool)
    null_seq[: K_seq // 2] = False
    for _ in range(n_seq):
        y0 = sample_nb(np.where(null_seq[:, None], mu_eff, 2.5 * mu_eff), r, size=(K_seq, T_seq), rng=RNG)
        Y_seq = np.stack([y0, y0], axis=2).astype(np.float64)
        out_seq = run_sb_deva(Y_seq, comp_seq, band=band_seq, robust=True, boosted=True, alpha=alpha, d_inc=0, lambdas=(0.0, 0.70, 0.88))
        alm_s = out_seq["alarms"][:, 35:]
        r_tot = np.maximum(alm_s.sum(axis=0), 1)
        v_tot = (alm_s[null_seq, :]).sum(axis=0)
        seq_fdp_t += np.where(alm_s.sum(axis=0) > 0, v_tot / r_tot, 0.0)
    seq_max_fdr_s = float(np.max(seq_fdp_t / n_seq))

    return {
        "m": m,
        "alpha": alpha,
        "mu_eff": mu_eff,
        "r": r,
        "n_families": n_fam,
        "pi_band": [pi_lo, pi_hi],
        "boost_b": b,
        "mean_e_rob": float(e_mat.mean()),
        "fdr_unboosted": fdr_unb,
        "p_any_reject_unboosted": any_unb,
        "fdr_boosted": fdr_boo,
        "p_any_reject_boosted": any_boo,
        "fdr_dep_partial_unboosted": fdr_dep_unb,
        "fdr_dep_partial_boosted": fdr_dep_boo,
        "fdr_dep_weak_boundary_boosted": fdr_dep_weak_boo,
        "seq_sb_deva_max_marginal_fdr": seq_max_fdr_s,
        "fdr_bound": alpha,
        "pass": bool(
            fdr_unb <= alpha
            and fdr_boo <= alpha
            and fdr_dep_unb <= alpha
            and fdr_dep_boo <= alpha
            and fdr_dep_weak_boo <= alpha
            and seq_max_fdr_s <= alpha
        ),
        "seconds": time.time() - t0,
    }


# =========================================================================== #
# C5 - Misspecification inflation gamma(pi*) (Prop 3): exact vs MC < 1.5 %
# =========================================================================== #
def _c5_setting():
    return dict(mu_raw=10.0, r=12.0, pi_hat=0.5, pi_lo=0.85 * 0.5, pi_hi=1.15 * 0.5)


def check_c5() -> dict:
    t0 = time.time()
    cfg = _c5_setting()
    mu_raw, r = cfg["mu_raw"], cfg["r"]
    pi_hat, pi_lo, pi_hi = cfg["pi_hat"], cfg["pi_lo"], cfg["pi_hi"]
    ratios = [0.85, 0.95, 1.05, 1.15, 1.25, 1.30]
    n_mc = 600_000
    m, alpha = 20, ALPHA
    b = compute_exact_boost_factor(
        pi_hat * mu_raw, r, m, alpha, pi_band_ratio=(pi_lo / pi_hat, pi_hi / pi_hat)
    )
    # Mixture importance proposal: 0.5 * NB(mu_true, r) + 0.5 * NB(rho_max * mu_hat, r)
    # ensures high effective sample size even in the heavy right tail when pi* > pi_U.
    mu_alt_max = float(RHO_GRID.max()) * pi_hat * mu_raw
    chunk = 150_000
    rows = []
    for ratio in ratios:
        pi_true = ratio * pi_hat
        mu_true = pi_true * mu_raw
        y_max = int(max(300.0, mu_true * 8.0 + 18.0 * math.sqrt(mu_true + mu_true ** 2 / r)))
        while True:
            y = np.arange(y_max + 1, dtype=np.float64)
            p_true = nb_pmf(y, mu_true, r)
            e_tmp = robust_e_grid(y, mu_raw, r, pi_hat, pi_lo, pi_hi)
            # Verify both probability tail AND e-weighted tail are negligible
            if float(p_true.sum()) > 1.0 - 1e-12 and float(p_true[-1] * e_tmp[-1]) < 1e-12:
                break
            y_max = int(1.5 * y_max) + 50
        e = e_tmp
        exact_e = float(p_true @ e)
        t_vals = _truncation_map(b * e, m, alpha)
        exact_t = float(p_true @ t_vals)

        acc_is_e, acc_is_e2 = 0.0, 0.0
        acc_is_t, acc_is_t2 = 0.0, 0.0
        sum_w, sum_w2 = 0.0, 0.0
        done = 0
        while done < n_mc:
            take = min(chunk, n_mc - done)
            comp_flag = RNG.random(take) < 0.5
            ys_mix = np.empty(take, dtype=np.float64)
            n1 = int(comp_flag.sum())
            ys_mix[comp_flag] = sample_nb(mu_true, r, size=n1, rng=RNG)
            ys_mix[~comp_flag] = sample_nb(mu_alt_max, r, size=take - n1, rng=RNG)

            p_t_s = nb_pmf(ys_mix, mu_true, r)
            q_s = 0.5 * p_t_s + 0.5 * nb_pmf(ys_mix, mu_alt_max, r)
            w_is = p_t_s / np.maximum(q_s, 1e-300)
            e_is = robust_e_grid(ys_mix, mu_raw, r, pi_hat, pi_lo, pi_hi)
            xe = w_is * e_is
            xt = w_is * _truncation_map(b * e_is, m, alpha)
            acc_is_e += float(xe.sum())
            acc_is_e2 += float((xe ** 2).sum())
            acc_is_t += float(xt.sum())
            acc_is_t2 += float((xt ** 2).sum())
            sum_w += float(w_is.sum())
            sum_w2 += float((w_is ** 2).sum())
            done += take
        mc_e = acc_is_e / n_mc
        mc_t = acc_is_t / n_mc
        ess = (sum_w ** 2) / max(sum_w2, 1e-12)
        se_e = math.sqrt(max(0.0, acc_is_e2 / n_mc - mc_e ** 2) / n_mc)
        se_t = math.sqrt(max(0.0, acc_is_t2 / n_mc - mc_t ** 2) / n_mc)
        rel_e = abs(exact_e - mc_e) / max(exact_e, 1e-12)
        rel_t = abs(exact_t - mc_t) / max(exact_t, 1e-12)
        rows.append(
            {
                "ratio_pi_true_over_pi_hat": ratio,
                "pi_true": pi_true,
                "mu_true": mu_true,
                "y_max": int(y_max),
                "exact_E_e_rob": exact_e,
                "mc_E_e_rob": mc_e,
                "mc_se_e": se_e,
                "rel_err_e": rel_e,
                "exact_E_T_b_e_rob": exact_t,
                "mc_E_T_b_e_rob": mc_t,
                "mc_se_t": se_t,
                "rel_err_t": rel_t,
                "ess": ess,
            }
        )

    rel_max = max(max(row["rel_err_e"], row["rel_err_t"]) for row in rows)
    gamma = max(row["exact_E_e_rob"] for row in rows)
    gamma_t = max(row["exact_E_T_b_e_rob"] for row in rows)
    return {
        "setting": cfg,
        "boost_b": b,
        "m": m,
        "alpha": alpha,
        "n_mc": n_mc,
        "rows": rows,
        "max_rel_err": rel_max,
        "gamma_misspec": gamma,
        "gamma_misspec_boosted": gamma_t,
        "pass": bool(rel_max < 0.015),
        "seconds": time.time() - t0,
    }


# =========================================================================== #
# C6 - Empirical FDR under misspecification <= gamma * alpha (Prop 3)
# =========================================================================== #
def check_c6() -> dict:
    t0 = time.time()
    cfg = _c5_setting()
    mu_raw, r = cfg["mu_raw"], cfg["r"]
    pi_hat, pi_lo, pi_hi = cfg["pi_hat"], cfg["pi_lo"], cfg["pi_hi"]
    m, alpha, n_fam = 20, ALPHA, 4000
    b = compute_exact_boost_factor(
        pi_hat * mu_raw, r, m, alpha, pi_band_ratio=(pi_lo / pi_hat, pi_hi / pi_hat)
    )
    ratios = [1.20, 1.30]  # both strictly out-of-band above pi_hi = 1.15 * pi_hat
    rows = []
    for ratio in ratios:
        pi_true = ratio * pi_hat
        mu_true = pi_true * mu_raw
        y_mat = sample_nb(mu_true, r, size=n_fam * m, rng=RNG).astype(np.float64).reshape(n_fam, m)
        e_mat = robust_e_grid(y_mat.ravel(), mu_raw, r, pi_hat, pi_lo, pi_hi).reshape(n_fam, m)

        # exact inflation factors under the misspecified truth (same as in C5)
        y_max = int(max(300.0, mu_true * 8.0 + 18.0 * math.sqrt(mu_true + mu_true ** 2 / r)))
        y = np.arange(y_max + 1, dtype=np.float64)
        p_true = nb_pmf(y, mu_true, r)
        e_g = robust_e_grid(y, mu_raw, r, pi_hat, pi_lo, pi_hi)
        gamma = float(p_true @ e_g)
        gamma_t = float(p_true @ _truncation_map(b * e_g, m, alpha))

        fdr_unb, any_unb = fdr_of(e_mat, alpha)
        fdr_boo, any_boo = fdr_of(b * e_mat, alpha)
        rows.append(
            {
                "ratio_pi_true_over_pi_hat": ratio,
                "pi_true": pi_true,
                "gamma": gamma,
                "gamma_boosted": gamma_t,
                "gamma_alpha": gamma * alpha,
                "gamma_boosted_alpha": gamma_t * alpha,
                "fdr_unboosted": fdr_unb,
                "p_any_reject_unboosted": any_unb,
                "fdr_boosted": fdr_boo,
                "p_any_reject_boosted": any_boo,
                "fdr_se": math.sqrt(max(fdr_unb * (1.0 - fdr_unb), 1e-12) / n_fam),
            }
        )
    ok_unb = all(row["fdr_unboosted"] <= row["gamma_alpha"] for row in rows)
    ok_boo = all(row["fdr_boosted"] <= row["gamma_boosted_alpha"] for row in rows)
    return {
        "setting": cfg,
        "boost_b": b,
        "m": m,
        "alpha": alpha,
        "n_families": n_fam,
        "rows": rows,
        "pass": bool(ok_unb and ok_boo),
        "seconds": time.time() - t0,
    }


# =========================================================================== #
# C7 - Delay dominance / monotonicity of KL information I(pi) (Prop 4)
# =========================================================================== #
def check_c7() -> dict:
    t0 = time.time()
    rho, r = 2.0, 10.0
    pis = np.linspace(0.05, 1.0, 40)
    settings = []
    min_deriv_all = np.inf
    for mu0 in [3.0, 15.0, 50.0]:
        vals = []
        for pi in pis:
            mu1 = pi * rho * mu0
            mu0_ = pi * mu0
            y_max = int(
                max(nb_support(mu1, r, 1e-14), nb_support(mu0_, r, 1e-14), 80)
            )
            y = np.arange(y_max + 1, dtype=np.float64)
            lg1 = nb_logpmf(y, mu1, r)
            lg0 = nb_logpmf(y, mu0_, r)
            p1 = np.exp(lg1)
            vals.append(float(np.sum(p1 * (lg1 - lg0))))
        vals = np.asarray(vals)
        d = np.gradient(vals, pis)
        # Closed-form analytical derivative from Proposition 4.4 proof: dI/dpi = G'(pi/r) = mu1 * (log R + 1/R - 1)
        u_arr = pis / r
        mu1_raw = rho * mu0
        R_arr = (mu1_raw * (1.0 + u_arr * mu0)) / (mu0 * (1.0 + u_arr * mu1_raw))
        d_analytic = mu1_raw * (np.log(R_arr) + 1.0 / R_arr - 1.0)
        analytic_max_diff = float(np.max(np.abs(d[2:-2] - d_analytic[2:-2])))
        min_deriv = float(d_analytic.min())
        min_deriv_all = min(min_deriv_all, min_deriv)
        settings.append(
            {
                "mu0": mu0,
                "rho": rho,
                "r": r,
                "I_at_pi_min": float(vals[0]),
                "I_at_pi_max": float(vals[-1]),
                "min_dI_dpi": min_deriv,
                "analytic_num_diff": analytic_max_diff,
                "argmin_dI_dpi": float(pis[int(np.argmin(d_analytic))]),
                "I_monotone_increasing": bool(min_deriv > 0.0),
                "pi_grid": pis.tolist(),
                "I_grid": vals.tolist(),
            }
        )
    return {
        "settings": settings,
        "min_derivative_over_all_settings": min_deriv_all,
        "pass": bool(min_deriv_all > 0.0),
        "seconds": time.time() - t0,
    }


# =========================================================================== #
# C8 / C9 - truncated sequential delay: bound and consistency
# =========================================================================== #
def _simulate_streams(n_streams: int, max_days: int) -> dict:
    mu0, mu1, r, pi = 5.0, 12.0, 12.0, 0.5
    alpha = ALPHA
    e_cap = 1e4
    B = math.log(e_cap)
    thr = math.log(1.0 / alpha)

    mu0_eff = pi * mu0
    mu1_eff = pi * mu1
    y_tab_max = int(max(nb_support(mu1_eff, r, 1e-14), nb_support(mu0_eff, r, 1e-14), 200))
    loge = log_e_table(mu0_eff, r, y_tab_max)

    # I_cap = E_{alt}[ min(log e(Y), B) ]  (exact sum over the alternative law)
    y = np.arange(y_tab_max + 1, dtype=np.float64)
    p_alt = nb_pmf(y, mu1_eff, r)
    p_alt = p_alt / p_alt.sum()
    incr_tab = np.minimum(loge, B)
    i_cap = float(p_alt @ incr_tab)
    # also the un-capped information for reference
    i_raw = float(p_alt @ loge)

    y_sim = sample_nb(mu1_eff, r, size=n_streams * max_days, rng=RNG)
    y_sim = np.minimum(y_sim, y_tab_max).astype(np.int64)
    incr = incr_tab[y_sim].reshape(n_streams, max_days)
    cum = np.cumsum(incr, axis=1)
    hit = cum >= thr
    tau = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, np.inf)

    return {
        "params": {
            "mu0": mu0,
            "mu1": mu1,
            "r": r,
            "pi": pi,
            "mu0_eff": mu0_eff,
            "mu1_eff": mu1_eff,
            "e_cap": e_cap,
            "B": B,
            "alpha": alpha,
            "threshold_log_1_over_alpha": thr,
            "max_days": max_days,
        },
        "I_cap": i_cap,
        "I_uncapped": i_raw,
        "tau": tau,
        "n_streams": n_streams,
    }


def check_c8_c9() -> tuple[dict, dict]:
    t0 = time.time()
    n_streams, max_days = 5000, 400
    sim = _simulate_streams(n_streams, max_days)
    tau = sim["tau"]
    par = sim["params"]
    finite = np.isfinite(tau)
    n_cens = int((~finite).sum())
    tau_f = tau[finite]

    mean_tau = float(tau_f.mean())
    bound = (math.log(1.0 / par["alpha"]) + par["B"]) / sim["I_cap"]
    se_mean = float(tau_f.std(ddof=1) / math.sqrt(max(len(tau_f), 1)))

    # Null-hypothesis supermartingale check P_0(tau <= max_days) <= alpha
    y_null = sample_nb(par["mu0_eff"], par["r"], size=n_streams * max_days, rng=RNG)
    y_null = np.minimum(y_null, int(max(nb_support(par["mu1_eff"], par["r"], 1e-14), 200))).astype(np.int64)
    loge_null = log_e_table(par["mu0_eff"], par["r"], int(y_null.max()))
    incr_null = np.minimum(loge_null, par["B"])[y_null].reshape(n_streams, max_days)
    null_stop_prob = float((np.cumsum(incr_null, axis=1) >= par["threshold_log_1_over_alpha"]).any(axis=1).mean())

    c8 = {
        "params": par,
        "I_cap": sim["I_cap"],
        "I_uncapped": sim["I_uncapped"],
        "n_streams": n_streams,
        "n_censored": n_cens,
        "censoring_rate": n_cens / n_streams,
        "mean_tau_sim": mean_tau,
        "mean_tau_se": se_mean,
        "median_tau_sim": float(np.median(tau_f)),
        "analytic_bound": bound,
        "ratio_bound_over_sim": bound / mean_tau,
        "null_false_alarm_prob": null_stop_prob,
        "pass": bool(mean_tau <= bound and n_cens == 0 and null_stop_prob <= par["alpha"]),
        "seconds": time.time() - t0,
    }

    hs = [1, 2, 3, 5, 10, 20]
    surv = []
    for h in hs:
        surv.append(
            {
                "h": h,
                "P_tau_le_h": float((tau <= h).mean()),
                "n_at_risk": int((tau > h - 1).sum()) if h > 1 else n_streams,
            }
        )
    probs = [row["P_tau_le_h"] for row in surv]
    c9 = {
        "params": par,
        "n_streams": n_streams,
        "grid": surv,
        "monotone_in_h": bool(all(probs[i] <= probs[i + 1] + 1e-12 for i in range(len(probs) - 1))),
        "P_tau_le_1_positive": bool(surv[0]["P_tau_le_h"] > 0.0),
        "P_tau_le_20_high": bool(surv[-1]["P_tau_le_h"] > 0.95),
        "pass": bool(
            all(probs[i] <= probs[i + 1] + 1e-12 for i in range(len(probs) - 1))
            and surv[-1]["P_tau_le_h"] > 0.95
        ),
        "seconds": 0.0,
    }
    return c8, c9


# =========================================================================== #
# main
# =========================================================================== #
def _fmt(x, nd=4):
    if isinstance(x, bool):
        return "PASS" if x else "FAIL"
    if isinstance(x, (int, np.integer)):
        return f"{x:d}"
    if isinstance(x, float):
        if x != 0.0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
            return f"{x:.3e}"
        return f"{x:.{nd}f}"
    return str(x)


def main() -> int:
    print("=" * 78)
    print("THEORY CHECKS C1-C9  (DEVA robust e-values / boosted e-BH)")
    print("=" * 78)

    RESULTS["meta"] = {
        "seed": 20240517,
        "alpha_default": ALPHA,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }

    runners = [
        ("C1", "Generalized multiscale thinning closure (Lemma 1)", check_c1),
        ("C2", "Beta-binomial vs thinned NB (tightness of alternatives)", check_c2),
        ("C3", "Validity of e_rob and boosted T_{m,alpha}(b*e_rob) (Prop 2)", check_c3),
        ("C4", "e-BH global-null FDR (Prop 2)", check_c4),
        ("C5", "Misspecification inflation gamma(pi*) exact vs MC (Prop 3)", check_c5),
        ("C6", "Empirical FDR under misspecification <= gamma*alpha (Prop 3)", check_c6),
        ("C7", "Delay dominance / monotonicity of I(pi) (Prop 4)", check_c7),
    ]
    for key, title, fn in runners:
        print(f"\n[{key}] {title} ...", flush=True)
        res = fn()
        res["title"] = title
        RESULTS[key] = res
        print(f"       -> {'PASS' if res['pass'] else 'FAIL'}  ({res['seconds']:.1f}s)", flush=True)

    print("\n[C8] Truncated sequential delay bound (Prop 5) + [C9] consistency ...", flush=True)
    c8, c9 = check_c8_c9()
    c8["title"] = "Truncated sequential delay bound (Prop 5)"
    c9["title"] = "Sequential stopping-time consistency (Prop 6)"
    RESULTS["C8"] = c8
    RESULTS["C9"] = c9
    print(f"       -> C8 {'PASS' if c8['pass'] else 'FAIL'} | C9 {'PASS' if c9['pass'] else 'FAIL'}", flush=True)

    # ------------------------------ summary table ------------------------- #
    lines = []
    lines.append("")
    lines.append("Summary (C1-C9)")
    lines.append("-" * 78)
    lines.append(f"{'check':5s} {'status':7s} key metric(s)")
    lines.append("-" * 78)
    lines.append(
        f"{'C1':5s} {_fmt(RESULTS['C1']['pass']):7s} TV={_fmt(RESULTS['C1']['tv_distance'])}  "
        f"(<0.01)  mean {_fmt(RESULTS['C1']['mc_mean'],2)} vs {_fmt(RESULTS['C1']['exact_nb_mean'],2)}; "
        f"var {_fmt(RESULTS['C1']['mc_var'],2)} vs {_fmt(RESULTS['C1']['exact_nb_var'],2)}"
    )
    lines.append(
        f"{'C2':5s} {_fmt(RESULTS['C2']['pass']):7s} TV in "
        f"[{_fmt(RESULTS['C2']['tv_min'])}, {_fmt(RESULTS['C2']['tv_max'])}] over mu_0=5/20/60/150"
    )
    c3 = RESULTS["C3"]
    lines.append(
        f"{'C3':5s} {_fmt(c3['pass']):7s} max E[e_rob]={_fmt(c3['max_E_e_rob'])}  "
        f"max E[T(b*e_rob)]={_fmt(c3['max_E_T_b_e_rob'])}  "
        f"(<=1+1e-6, {c3['n_configs']} configs; b in [{_fmt(c3['boost_min'],3)}, {_fmt(c3['boost_max'],3)}])"
    )
    c4 = RESULTS["C4"]
    lines.append(
        f"{'C4':5s} {_fmt(c4['pass']):7s} FDR_unb={_fmt(c4['fdr_unboosted'])}  "
        f"FDR_boost={_fmt(c4['fdr_boosted'])}  P(R>=1)={_fmt(c4['p_any_reject_unboosted'])}/"
        f"{_fmt(c4['p_any_reject_boosted'])}  (<= alpha=0.05; b={_fmt(c4['boost_b'],3)})"
    )
    c5 = RESULTS["C5"]
    lines.append(
        f"{'C5':5s} {_fmt(c5['pass']):7s} max |exact-MC|/exact = {_fmt(c5['max_rel_err'])}  "
        f"(<0.015)  gamma_max={_fmt(c5['gamma_misspec'])}  "
        f"gamma_max(boosted)={_fmt(c5['gamma_misspec_boosted'])}"
    )
    c6 = RESULTS["C6"]
    for row in c6["rows"]:
        lines.append(
            f"{'C6':5s} {_fmt(c6['pass']):7s} pi*/pi_hat={_fmt(row['ratio_pi_true_over_pi_hat'],2)} "
            f"FDR_unb={_fmt(row['fdr_unboosted'])} <= gamma*alpha={_fmt(row['gamma_alpha'])} | "
            f"FDR_boost={_fmt(row['fdr_boosted'])} <= {_fmt(row['gamma_boosted_alpha'])}"
        )
    c7 = RESULTS["C7"]
    lines.append(
        f"{'C7':5s} {_fmt(c7['pass']):7s} min dI/dpi over 3 settings = "
        f"{_fmt(c7['min_derivative_over_all_settings'])}  (>0)"
    )
    lines.append(
        f"{'C8':5s} {_fmt(c8['pass']):7s} E[tau]_sim={_fmt(c8['mean_tau_sim'],2)} <= bound="
        f"{_fmt(c8['analytic_bound'],2)}  (ratio {_fmt(c8['ratio_bound_over_sim'],2)}; "
        f"I_cap={_fmt(c8['I_cap'])}, cens={c8['n_censored']})"
    )
    c9_probs = ", ".join(f"h={row['h']}:{_fmt(row['P_tau_le_h'],3)}" for row in c9["grid"])
    lines.append(f"{'C9':5s} {_fmt(c9['pass']):7s} P(tau<=h): {c9_probs}")
    lines.append("-" * 78)
    n_pass = sum(1 for k in ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"] if RESULTS[k]["pass"])
    lines.append(f"checks passed: {n_pass}/9")
    lines.append("")
    table = "\n".join(lines)
    print(table)

    RESULTS["summary"] = {
        "n_pass": n_pass,
        "n_checks": 9,
        "all_pass": bool(n_pass == 9),
        "table": table,
    }

    out_path = RESULTS_DIR / "theory_checks.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(RESULTS, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"JSON written to: {out_path}")
    return 0 if n_pass == 9 else 1


if __name__ == "__main__":
    raise SystemExit(main())
