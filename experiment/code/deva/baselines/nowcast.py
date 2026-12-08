"""B8_bayes_nowcast: two-stage nowcast-then-detect comparator (roadmap 3.2, review M11).

Stage 1 (nowcast, Hoehle & an der Heiden 2014 reference-date Poisson-Gamma model): for reference day
t observed at reporting time s with lag d = s - t, N_t = Y_t(s) + U_t(s) with
    G_t | Y_t(s) ~ Gamma(r1 + Y_t(s), rate r1 + mu0_t pi_d),   U_t | G_t ~ Poisson(G_t mu0_t (1 - pi_d)),
so U_t(s) ~ NB(mean (r1 + Y) / (r1 + mu0 pi_d) * mu0 (1 - pi_d), shape r1 + Y).  The nowcast of the
w-day sum N_w(s) = sum_{t=s-w+1}^{s} N_t has posterior mean Nhat and variance V_now.
Stage 2 (detect, Farrington-type exceedance): the baseline law of N_w is NB(M0, r_w) with M0 = sum mu0_t
and r_w the causal w-day shape; the nowcast uncertainty is added to the null variance and the
exceedance p-value P(X >= round(Nhat)) is computed for X ~ NB moment-matched to (M0, Var0 + V_now).
BH across states at level ``alpha`` (tuned on development like the other classical baselines).

All nuisances (pi_hat, mu0, r) are F_{s-1}-measurable; the observed Y_t(s) are the provisional counts
available at the end of reporting day s, as for B4-B7.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import nbinom

from ..ebh import benjamini_hochberg


def compute_b8_pvalues(Y: np.ndarray, comp: dict, w: int = 7, is_weekly: bool = False,
                       min_pi: float = 0.05) -> dict:
    K, T, D = Y.shape
    pi_hat, mu0 = comp["pi_hat"], comp["mu0"]
    r1 = comp["r_scales"][1]
    w = 2 if is_weekly and w == 7 else w
    r_w = comp["r_scales"].get(w, None)
    start = 6 if is_weekly else 35
    pvals = np.ones((K, T))
    nowcast = np.zeros((K, T))
    nowcast_sd = np.zeros((K, T))
    for s in range(start, T):
        ts = np.arange(max(0, s - w + 1), s + 1)
        ds = np.minimum(s - ts, D - 1)
        y = Y[:, ts, ds]                                   # (K, n)
        pi = np.clip(pi_hat[:, s, ds], min_pi, 1.0)
        m0 = mu0[:, ts]
        rr = r1[:, s][:, None]
        shape_u = rr + y
        mean_u = shape_u / (rr + m0 * pi) * m0 * (1.0 - pi)
        var_u = mean_u + mean_u ** 2 / np.maximum(shape_u, 1e-9)
        n_hat = (y + mean_u).sum(axis=1)
        v_now = var_u.sum(axis=1)
        M0 = np.maximum(m0.sum(axis=1), 0.1)
        rw = r_w[:, s] if r_w is not None else w * r1[:, s]
        V = M0 + M0 ** 2 / np.maximum(rw, 1e-6) + v_now
        shape = M0 ** 2 / np.maximum(V - M0, 1e-9)
        k = np.round(n_hat)
        p = nbinom.sf(k - 1, shape, shape / (shape + M0))
        pvals[:, s] = np.where(k <= 0, 1.0, np.clip(p, 0.0, 1.0))
        nowcast[:, s] = n_hat
        nowcast_sd[:, s] = np.sqrt(v_now)
    return {"pvals": pvals, "nowcast": nowcast, "nowcast_sd": nowcast_sd, "w": w}


def run_b8_bayes_nowcast(pvals: np.ndarray, alpha: float = 0.01) -> dict:
    K, T = pvals.shape
    alarms = np.zeros((K, T), dtype=bool)
    for s in range(T):
        alarms[:, s] = benjamini_hochberg(pvals[:, s], alpha)
    return {"alarms": alarms}
