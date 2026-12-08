"""Plug-in and robust (band-supremum) negative-binomial e-values.

The alternative is the uniform mixture over the multiplicative effect grid ``RHO_GRID``;
the null is NB(mu, r) (plug-in) or the supremum of NB(phi * mu, r) over phi in a band
(robust).  For NB with fixed shape the likelihood in the mean is unimodal with maximiser
m* = y, hence the supremum over the band is attained at m* = clip(y, m_lo, m_hi).
"""

from __future__ import annotations

import numpy as np

from .nb import nb_logpmf

RHO_GRID = np.array([1.5, 2.0, 2.5, 3.0, 4.0], dtype=np.float64)
LOG_E_CLIP = (-50.0, 500.0)


def mixture_log_alt(y, mu, r, rho_grid: np.ndarray = RHO_GRID) -> np.ndarray:
    """log of mean_rho NB(y; rho * mu, r) computed with log-sum-exp."""
    log_gs = np.array([nb_logpmf(y, rho * mu, r) for rho in rho_grid])
    max_lg = np.max(log_gs, axis=0)
    return max_lg + np.log(np.mean(np.exp(log_gs - max_lg[None, :]), axis=0))


def e_plugin(y, mu0, r, rho_grid: np.ndarray = RHO_GRID) -> np.ndarray:
    """Plug-in e-value g(y) / NB(y; mu0, r) (returns e, not log e)."""
    log_p0 = nb_logpmf(y, mu0, r)
    log_g = mixture_log_alt(y, mu0, r, rho_grid)
    return np.exp(np.clip(log_g - log_p0, *LOG_E_CLIP))


def e_robust(y, mu0_raw, pi_lo, pi_hi, pi_hat, r, rho_grid: np.ndarray = RHO_GRID) -> np.ndarray:
    """Robust e-value g(y) / sup_{m in [pi_lo mu0, pi_hi mu0]} NB(y; m, r).

    The alternative is centred at pi_hat * mu0_raw.  Vectorised over all inputs.
    """
    mu_hat = np.maximum(pi_hat * mu0_raw, 1e-6)
    log_g = mixture_log_alt(y, mu_hat, r, rho_grid)
    m_lo = np.maximum(pi_lo * mu0_raw, 1e-6)
    m_hi = np.maximum(pi_hi * mu0_raw, m_lo)
    m_star = np.clip(y, m_lo, m_hi)
    log_p_sup = nb_logpmf(y, m_star, r)
    return np.exp(np.clip(log_g - log_p_sup, *LOG_E_CLIP))


# Backwards-compatible names used by the 77d7f28 scripts (see experiment/legacy/).
_compute_log_e_single = e_plugin
_compute_rob_e_vec = e_robust
