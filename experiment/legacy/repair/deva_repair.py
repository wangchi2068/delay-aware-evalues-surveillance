"""Calibration-repair variants of SB-DEVA-R.

This module NEVER modifies ``deva_core.py``.  It imports the numerical primitives
from ``deva_core`` and re-implements only the parts of ``run_sb_deva`` that are
under test (the Delta-X working shape ``r_dx``, the ambiguity band used for the
robust e-value / boost, and the mean used inside the conditional boost
constraint).

Pre-declared strategy configurations (one configuration per strategy, fixed
before any run; no tuning against the reported FWER grid):

S1  ``r_dx_mode="shared"``        r_dx = r1                  (shared-frailty exact shape)
S2  ``r_dx_mode="indep"``         r_dx = r1 * eff_mult       (independent reference-date exact shape)
S3  ``band_mode="dx"``            band from dev-split one-step-ahead Delta-X error quantiles
S4  ``r1_mult=0.5``               conservative r1 (half), base r_dx shape
S5  ``boost_mu_inflate=1.15``     nuisance-uncertainty inflation inside the boost constraint
S6  ``r_dx_mode="shared", r1_mult=0.5``  pre-declared combination S1+S4
"""

from __future__ import annotations

import numpy as np

from deva_core import (
    RHO_GRID,
    _compute_log_e_single,
    _compute_rob_e_vec,
    compute_conditional_boost_factor,
    e_bh,
)


def build_dx(Y: np.ndarray, comp: dict, d_inc: int = 7) -> dict:
    """Replicate exactly the Delta-X construction inside ``deva_core.run_sb_deva``."""
    K, T, D = Y.shape
    pi_hat, mu0 = comp["pi_hat"], comp["mu0"]
    d_inc = min(d_inc, D - 1)
    dx = np.zeros((K, T), dtype=np.float64)
    mu_dx = np.ones((K, T), dtype=np.float64)
    eff_mult = np.ones((K, T), dtype=np.float64)
    for s in range(d_inc, T):
        tot_y = Y[:, s, 0].copy()
        tot_m = pi_hat[:, s, 0] * mu0[:, s]
        sum_m2 = tot_m ** 2
        for d in range(1, d_inc + 1):
            inc_y = np.maximum(0.0, Y[:, s - d, d] - Y[:, s - d, d - 1])
            p_d = np.maximum(0.0, pi_hat[:, s, d] - pi_hat[:, s, d - 1])
            m_d = p_d * mu0[:, s - d]
            tot_y += inc_y
            tot_m += m_d
            sum_m2 += m_d ** 2
        dx[:, s] = tot_y
        mu_dx[:, s] = np.maximum(tot_m, 0.05)
        eff_mult[:, s] = np.clip((tot_m ** 2) / np.maximum(sum_m2, 1e-6), 1.0, 4.0)
    return {"dx": dx, "mu_dx": mu_dx, "eff_mult": eff_mult, "r1": comp["r_scales"][1]}


def r_dx_from_mode(r1: np.ndarray, eff_mult: np.ndarray, mode: str = "base") -> np.ndarray:
    if mode == "base":
        return np.minimum(r1 * (0.65 * eff_mult + 0.35), 120.0)
    if mode == "shared":
        return np.minimum(r1, 120.0)
    if mode == "indep":
        return np.minimum(r1 * eff_mult, 120.0)
    raise ValueError(f"unknown r_dx mode: {mode}")


def calibrate_dx_band(
    Y: np.ndarray,
    comp: dict,
    dev_end_idx: int,
    d_inc: int = 7,
    q_lo: float = 0.05,
    q_hi: float = 0.95,
    phi_floor: float = 0.40,
    phi_lo_ceil: float = 0.98,
    phi_hi_floor: float = 1.02,
    phi_hi_ceil: float = 3.00,
    min_n: int = 100,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Pooled Delta-X one-step-ahead error band from data strictly before ``dev_end_idx``.

    Ratios are ``log((dx + 0.25) / (mu_dx + 0.25))`` pooled over states and days
    ``d_inc <= s < dev_end_idx``.  The +0.25 continuity offset keeps zero counts finite.
    Returns band arrays of shape (D,) filled with log(phi_L), log(phi_U) and a small
    diagnostic dict (quantiles, n).
    """
    parts = build_dx(Y, comp, d_inc=d_inc)
    dx, mu_dx = parts["dx"], parts["mu_dx"]
    K, T, D = Y.shape
    s_lo = 35  # same warm-up as run_sb_deva
    s_hi = int(min(dev_end_idx, T))
    info = {"n": 0, "q_raw": [None, None], "phi": [None, None]}
    if s_hi <= s_lo + 1:
        return np.full(D, np.log(0.65)), np.full(D, np.log(1.30)), info
    rat = np.log((dx[:, s_lo:s_hi] + 0.25) / (mu_dx[:, s_lo:s_hi] + 0.25))
    rat = rat[np.isfinite(rat)]
    if rat.size < min_n:
        return np.full(D, np.log(0.65)), np.full(D, np.log(1.30)), info
    lo = float(np.quantile(rat, q_lo))
    hi = float(np.quantile(rat, q_hi))
    phi_lo = float(np.clip(np.exp(lo), phi_floor, phi_lo_ceil))
    phi_hi = float(np.clip(np.exp(hi), phi_hi_floor, phi_hi_ceil))
    info = {"n": int(rat.size), "q_raw": [lo, hi], "phi": [phi_lo, phi_hi]}
    return np.full(D, np.log(phi_lo)), np.full(D, np.log(phi_hi)), info


def run_sb_deva_variant(
    Y: np.ndarray,
    comp: dict,
    band: tuple[np.ndarray, np.ndarray] | None = None,
    robust: bool = True,
    boosted: bool = True,
    alpha: float = 0.05,
    lambdas: tuple[float, ...] = (0.0, 0.70, 0.88),
    cap: float = 5000.0,
    d_inc: int = 7,
    r_dx_mode: str = "base",
    r1_mult: float = 1.0,
    phi_clip: tuple[float, float, float, float] = (0.65, 0.98, 1.02, 1.30),
    boost_mu_inflate: float = 1.0,
    mu_dx_override: np.ndarray | None = None,
    r_dx_override: np.ndarray | None = None,
    start: int = 35,
    return_parts: bool = False,
) -> dict:
    """SB-DEVA-R with switchable calibration fixes; defaults reproduce ``deva_core.run_sb_deva``."""
    K, T, D = Y.shape
    if robust and band is None:
        raise ValueError("band required for robust SB-DEVA-R")
    pi_hat, mu0 = comp["pi_hat"], comp["mu0"]
    r1 = comp["r_scales"][1]
    r1_use = np.maximum(r1 * float(r1_mult), 2.0)
    d_inc = min(d_inc, D - 1)

    parts = build_dx(Y, comp, d_inc=d_inc)
    dx = parts["dx"]
    mu_dx = parts["mu_dx"].copy()
    if mu_dx_override is not None:
        mu_dx = np.asarray(mu_dx_override, dtype=np.float64).copy()
    if r_dx_override is not None:
        r_dx = np.asarray(r_dx_override, dtype=np.float64).copy()
    else:
        r_dx = np.clip(r_dx_from_mode(r1_use, parts["eff_mult"], r_dx_mode), 1.5, 120.0)

    if robust:
        qL, qU = band
        p_lo_r = float(np.clip(np.exp(qL[d_inc]), phi_clip[0], phi_clip[1]))
        p_hi_r = float(np.clip(np.exp(qU[d_inc]), phi_clip[2], phi_clip[3]))
        rat = (p_lo_r, p_hi_r)
    else:
        p_lo_r, p_hi_r = 1.0, 1.0
        rat = None

    alarms = np.zeros((K, T), dtype=bool)
    e_step = np.ones((K, T), dtype=np.float64)
    A_prev_arr = np.ones((K, T), dtype=np.float64)
    boost_arr = np.ones((K, T), dtype=np.float64)
    state_score = np.ones((K, T), dtype=np.float64)
    E_lam = np.ones((len(lambdas), K), dtype=np.float64)

    for s in range(start, T):
        if not robust:
            e_s = _compute_log_e_single(dx[:, s], mu_dx[:, s], r_dx[:, s])
        else:
            e_s = _compute_rob_e_vec(
                dx[:, s], mu_dx[:, s], np.full(K, p_lo_r), np.full(K, p_hi_r),
                np.ones(K), r_dx[:, s],
            )
        e_step[:, s] = e_s

        A_prev = np.mean(
            [(1.0 - lam) + lam * np.minimum(E_lam[li], cap) for li in range(len(lambdas)) for lam in [lambdas[li]]],
            axis=0,
        )
        A_prev_arr[:, s] = A_prev

        for li, lam in enumerate(lambdas):
            E_lam[li] = e_s * ((1.0 - lam) + lam * np.minimum(E_lam[li], cap))

        if boosted:
            b_vec = np.empty(K, dtype=np.float64)
            for i in range(K):
                b_vec[i] = compute_conditional_boost_factor(
                    A_prev[i],
                    float(mu_dx[i, s]) * float(boost_mu_inflate),
                    float(r_dx[i, s]),
                    m=K, alpha=alpha, rho_grid=RHO_GRID,
                    pi_band_ratio=rat,
                )
        else:
            b_vec = np.ones(K, dtype=np.float64)

        boost_arr[:, s] = b_vec
        E_final = b_vec * A_prev * e_s
        state_score[:, s] = E_final
        rej, _ = e_bh(E_final, alpha=alpha)
        alarms[:, s] = rej

    out = {
        "alarms": alarms,
        "state_score": state_score,
        "e_step": e_step,
        "A_prev": A_prev_arr,
        "boost_factors": boost_arr,
    }
    if return_parts:
        out.update({"dx": dx, "mu_dx": mu_dx, "r_dx": r_dx, "r1_use": r1_use, "eff_mult": parts["eff_mult"]})
    return out
