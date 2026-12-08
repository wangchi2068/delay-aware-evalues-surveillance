"""Conditional boosting for e-BH (Wang & Ramdas 2022 boosting, conditional on F_{s-1}).

Find the largest b in [1, b_max] with

    sup_{phi in [phi_L, phi_U]} E_{NB(phi mu, r)}[ T_{m,alpha}(b * A * e(Y)) ] <= A,

where e is the robust e-value of ``evalues.e_robust`` and A = A_i(s-1) is the predictable
multiplier of the sequential recursion.  The expectation is a finite sum on an integer grid
plus a conservative tail bound (1 - sum p) * m / alpha; the largest feasible b is found by
bisection (``n_bisect`` steps) on the target A * (1 - tol).

Monotonicity boundary (roadmap 2.3): when phi_U <= min(rho grid) the robust e-value is
nondecreasing in y and NB(phi mu, r) is stochastically increasing in phi, so the supremum over
the band is attained at phi_U and evaluated analytically; otherwise a 41-point phi grid is used
(the max constraint violation is checked a posteriori with a denser grid, ``boost_violation``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln

from .ebh import truncation_map
from .evalues import RHO_GRID


@dataclass
class BoostResult:
    b: float
    constraint: float      # sup_phi E[T(b A e)] (grid sum + tail bound) at the returned b
    target: float          # A * (1 - tol)
    status: str            # "bisect" | "b_max" | "b_one" | "tail" | "inactive"


def _nb_logpmf_on_grid(ys: np.ndarray, lg_comb: np.ndarray, m_val, r: float) -> np.ndarray:
    m_arr = np.maximum(np.asarray(m_val, dtype=np.float64), 1e-9)
    return (
        lg_comb
        + ys * np.log(np.maximum(m_arr / (m_arr + r), 1e-300))
        + r * np.log(np.maximum(r / (m_arr + r), 1e-300))
    )


def _boost_core(
    A_prev: float,
    mu_eff: float,
    r: float,
    m: int,
    alpha: float,
    rho_grid: np.ndarray,
    pi_band_ratio: tuple[float, float] | None,
    b_max: float,
    n_bisect: int = 18,
    tol: float = 1e-8,
    n_phi_grid: int = 41,
) -> BoostResult:
    A_prev = max(float(A_prev), 1e-6)
    mu_eff = max(float(mu_eff), 1e-4)
    r = max(float(r), 1.5)
    hi_rat = pi_band_ratio[1] if pi_band_ratio is not None else 1.0
    lo_rat = pi_band_ratio[0] if pi_band_ratio is not None else 1.0
    mu_hi = max(1e-5, hi_rat * mu_eff)
    mu_lo = max(1e-5, lo_rat * mu_eff)
    std_lo = np.sqrt(mu_lo + (mu_lo ** 2) / r)
    std_hi = np.sqrt(mu_hi + (mu_hi ** 2) / r)
    y_min = max(0, int(np.floor(mu_lo - 8.0 * std_lo)))
    y_max = int(min(200000, max(y_min + 80, np.ceil(mu_hi * 4.5 + 10.0 * std_hi))))
    ys = np.arange(y_min, y_max + 1, dtype=np.float64)
    lg_comb = gammaln(ys + r) - gammaln(r) - gammaln(ys + 1.0)

    def _lp(m_val):
        return _nb_logpmf_on_grid(ys, lg_comb, m_val, r)

    log_g_stack = np.vstack([_lp(rho * mu_eff) for rho in rho_grid])
    max_lg = np.max(log_g_stack, axis=0)
    g_y = np.exp(max_lg) * np.mean(np.exp(log_g_stack - max_lg[None, :]), axis=0)

    m_star = np.clip(ys, mu_lo, mu_hi)
    denom_y = np.maximum(np.exp(_lp(m_star)), 1e-300)
    e_y = g_y / denom_y

    if pi_band_ratio is None:
        null_mat = np.exp(_lp(mu_eff))[None, :]
    elif hi_rat <= float(np.min(rho_grid)) + 1e-12:
        null_mat = np.exp(_lp(mu_hi))[None, :]
    else:
        ratios = np.linspace(lo_rat, hi_rat, n_phi_grid, dtype=np.float64)
        null_mat = np.vstack([np.exp(_lp(max(1e-5, rat * mu_eff))) for rat in ratios])

    tail_rem = np.maximum(0.0, 1.0 - np.sum(null_mat, axis=1))
    tail_bound = tail_rem * (m / alpha)
    target = A_prev * (1.0 - tol)

    if float(np.max(tail_bound)) > target:
        return BoostResult(1.0, float(np.max(tail_bound)), target, "tail")
    act = (b_max * A_prev * e_y) >= (1.0 / alpha)
    if not np.any(act):
        return BoostResult(b_max, float(np.max(tail_bound)), target, "inactive")
    e_a = e_y[act]
    null_act = null_mat[:, act]
    low = 1.0 / alpha
    m_over_alpha = m / alpha
    single = null_act.shape[0] == 1
    null_vec = null_act[0]
    tb0 = float(tail_bound[0])

    def expected_trunc(b_val: float) -> float:
        # Same values as ebh.truncation_map (x >= m/alpha gives ceil(.) = 1 -> m/alpha), fewer temporaries.
        x = b_val * A_prev * e_a
        k_req = np.ceil(m / (alpha * x))
        t_vals = np.where(x >= low, m / (alpha * np.maximum(k_req, 1.0)), 0.0)
        if single:
            return float(null_vec @ t_vals + tb0)
        return float(np.max(null_act @ t_vals + tail_bound))

    v1 = expected_trunc(1.0)
    if v1 > target:
        return BoostResult(1.0, v1, target, "b_one")
    vmax = expected_trunc(b_max)
    if vmax <= target:
        return BoostResult(b_max, vmax, target, "b_max")
    lo, hi = 1.0, b_max
    v_lo = v1
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        v_mid = expected_trunc(mid)
        if v_mid <= target:
            lo, v_lo = mid, v_mid
        else:
            hi = mid
    return BoostResult(float(lo), v_lo, target, "bisect")


def compute_conditional_boost_factor(
    A_prev: float,
    mu_eff: float,
    r: float,
    m: int,
    alpha: float = 0.05,
    rho_grid: np.ndarray = RHO_GRID,
    pi_band_ratio: tuple[float, float] | None = None,
    b_max: float = 80.0,
    n_bisect: int = 18,
) -> float:
    """Largest b >= 1 such that sup_{phi in band} E[T_{m,alpha}(b A e(Y))] <= A (see module doc)."""
    return _boost_core(A_prev, mu_eff, r, m, alpha, rho_grid, pi_band_ratio, b_max, n_bisect).b


def compute_conditional_boost(
    A_prev: float, mu_eff: float, r: float, m: int, alpha: float = 0.05,
    rho_grid: np.ndarray = RHO_GRID, pi_band_ratio: tuple[float, float] | None = None,
    b_max: float = 80.0, n_bisect: int = 18,
) -> BoostResult:
    """Same as ``compute_conditional_boost_factor`` but returns the constraint value and status."""
    return _boost_core(A_prev, mu_eff, r, m, alpha, rho_grid, pi_band_ratio, b_max, n_bisect)


def compute_exact_boost_factor(
    mu_eff: float,
    r: float,
    m: int,
    alpha: float = 0.05,
    rho_grid: np.ndarray = RHO_GRID,
    pi_band_ratio: tuple[float, float] | None = None,
    b_max: float = 100.0,
) -> float:
    """Static boosting (A = 1): largest b >= 1 with sup_band E[T_{m,alpha}(b e(Y))] <= 1."""
    return compute_conditional_boost_factor(
        A_prev=1.0, mu_eff=mu_eff, r=r, m=m, alpha=alpha,
        rho_grid=rho_grid, pi_band_ratio=pi_band_ratio, b_max=b_max,
    )


def boost_violation(
    b: float,
    A_prev: float,
    mu_eff: float,
    r: float,
    m: int,
    alpha: float = 0.05,
    rho_grid: np.ndarray = RHO_GRID,
    pi_band_ratio: tuple[float, float] | None = None,
    n_phi_dense: int = 401,
    tail: float = 1e-14,
) -> float:
    """Independent a-posteriori check of the boosted constraint (Minor 4).

    Returns (sup_phi E_phi[T(b A e(Y))] - A) / A on a dense phi grid (``n_phi_dense`` points,
    always including both endpoints) and a y-grid that extends to the 1 - ``tail`` quantile of
    NB(phi_U mu, r), with the residual mass bounded by m/alpha.  Uses the same floors as the
    boost (A >= 1e-6, mu >= 1e-4, r >= 1.5).  A value <= 0 means the constraint holds.
    """
    from scipy.stats import nbinom

    from .evalues import e_robust

    A = max(float(A_prev), 1e-6)
    mu = max(float(mu_eff), 1e-4)
    rr = max(float(r), 1.5)
    lo_rat, hi_rat = pi_band_ratio if pi_band_ratio is not None else (1.0, 1.0)
    mu_hi = max(1e-5, hi_rat * mu)
    y_hi = int(nbinom.isf(tail, rr, rr / (rr + mu_hi))) + 2
    ys = np.arange(0, y_hi + 1, dtype=np.float64)
    e_y = e_robust(ys, np.full_like(ys, mu), np.full_like(ys, lo_rat), np.full_like(ys, hi_rat),
                   np.ones_like(ys), np.full_like(ys, rr), rho_grid=rho_grid)
    t_vals = truncation_map(b * A * e_y, m, alpha)
    worst = -np.inf
    for rat in np.linspace(lo_rat, hi_rat, n_phi_dense):
        mphi = max(1e-5, rat * mu)
        pm = nbinom.pmf(ys, rr, rr / (rr + mphi))
        val = float(pm @ t_vals + max(0.0, 1.0 - pm.sum()) * (m / alpha))
        worst = max(worst, val)
    return (worst - A) / A
