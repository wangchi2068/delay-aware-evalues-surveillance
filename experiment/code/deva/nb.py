"""Negative-binomial primitives, parametrised by mean ``mu`` and shape ``r``.

Var(Y) = mu + mu^2 / r.  ``r -> inf`` gives the Poisson limit.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln


def nb_logpmf(y, mu, r) -> np.ndarray:
    """Exact log-PMF of NB(mean=mu, shape=r) (legacy numerics, floors mu>=1e-9, r>=1e-6)."""
    y = np.asarray(y, dtype=np.float64)
    mu = np.maximum(np.asarray(mu, dtype=np.float64), 1e-9)
    r = np.maximum(np.asarray(r, dtype=np.float64), 1e-6)
    p_mu = mu / (mu + r)
    p_r = r / (mu + r)
    return (
        gammaln(y + r)
        - gammaln(r)
        - gammaln(y + 1.0)
        + y * np.log(np.maximum(p_mu, 1e-300))
        + r * np.log(np.maximum(p_r, 1e-300))
    )


def nb_pmf(y, mu, r) -> np.ndarray:
    return np.exp(nb_logpmf(y, mu, r))


def sample_nb(rng: np.random.Generator, mu, r, size=None) -> np.ndarray:
    """Gamma-Poisson draw of NB(mu, r)."""
    mu = np.asarray(mu, dtype=np.float64)
    lam = rng.gamma(shape=r, scale=mu / r, size=size)
    return rng.poisson(lam).astype(np.float64)


def nb_upper_tail_legacy(y_obs: float, mu: float, r: float) -> float:
    """P(Y >= y_obs) computed as 1 - sum_{y<y_obs} pmf (the shipped B5/B7 numerics)."""
    yk = int(np.round(y_obs))
    if yk <= 0:
        return 1.0
    ys = np.arange(yk, dtype=np.float64)
    return max(0.0, 1.0 - float(np.sum(nb_pmf(ys, mu, r))))


def nb_support_max(mu: float, r: float, tail: float = 1e-12) -> int:
    """Upper support point beyond which the NB(mu, r) mass is below ``tail`` (Chebyshev-free search)."""
    from scipy.stats import nbinom

    p = r / (r + max(mu, 1e-12))
    return int(nbinom.isf(tail, r, p)) + 1
