"""DEVA-1d: single-day e-BH over (state, reference day) cells in a lookback window (77d7f28)."""

from __future__ import annotations

import numpy as np

from ..ebh import e_bh
from ..evalues import RHO_GRID, e_plugin as _compute_log_e_single, e_robust as _compute_rob_e_vec


def run_deva_v1(
    Y: np.ndarray,
    comp: dict,
    robust: bool = False,
    band: tuple[np.ndarray, np.ndarray] | None = None,
    alpha: float = 0.05,
    W: int = 9,
    min_delay: int = 0,
    rho_grid: np.ndarray = RHO_GRID,
) -> dict:
    """Single-day DEVA-1d per-(state, ref_day) e-BH detector over lookback W."""
    K, T, D = Y.shape
    pi_hat = comp["pi_hat"]
    mu0 = comp["mu0"]
    r_1 = comp["r_scales"][1]
    alarms = np.zeros((K, T), dtype=bool)
    max_e = np.zeros((K, T), dtype=np.float64)

    if robust and band is None:
        raise ValueError("band required for robust DEVA-1d")

    for s in range(T):
        t_lo = max(0, s - W)
        t_hi = s - min_delay
        if t_hi < t_lo:
            continue
        ts = np.arange(t_lo, t_hi + 1)
        ds = np.minimum(s - ts, D - 1)
        n_t = len(ts)
        ys = Y[:, ts, ds]
        pis = pi_hat[:, s, ds]
        mus = mu0[:, ts]
        rs = np.broadcast_to(r_1[:, s : s + 1], (K, n_t))

        if not robust:
            e_mat = _compute_log_e_single(ys, np.maximum(pis * mus, 1e-6), rs, rho_grid=rho_grid)
        else:
            qL, qU = band
            p_lo = np.clip(pis * np.exp(qL[ds])[None, :], 1e-3, 1.0)
            p_hi = np.clip(pis * np.exp(qU[ds])[None, :], 1e-3, 1.0)
            e_mat = _compute_rob_e_vec(
                ys.ravel(), mus.ravel(), p_lo.ravel(), p_hi.ravel(), pis.ravel(), rs.ravel(), rho_grid=rho_grid
            ).reshape(K, n_t)

        max_e[:, s] = np.max(e_mat, axis=1)
        rej, _ = e_bh(e_mat.ravel(), alpha=alpha)
        alarms[:, s] = rej.reshape(K, n_t).any(axis=1)

    return {"alarms": alarms, "max_e": max_e}


run_deva_1d = run_deva_v1


def run_avg_lags(
    Y: np.ndarray,
    comp: dict,
    band: tuple[np.ndarray, np.ndarray],
    alpha: float = 0.05,
    W: int = 9,
) -> dict:
    """Per-state average of per-lag robust e-values, then e-BH across the K states.

    This is the direct analogue of MS-DEVA-R (which averages across window *scales*) but
    averaging across reference-day *lags*, which is the minimal repair for the K(W+1)
    multiplicity complaint in the review (W4).
    """
    K, T, D = Y.shape
    pi_hat, mu0, r_1 = comp["pi_hat"], comp["mu0"], comp["r_scales"][1]
    qL, qU = band
    alarms = np.zeros((K, T), dtype=bool)
    state_score = np.ones((K, T), dtype=np.float64)

    for s in range(T):
        t_lo = max(0, s - W)
        ts = np.arange(t_lo, s + 1)
        ds = np.minimum(s - ts, D - 1)
        ys = Y[:, ts, ds]
        pis = pi_hat[:, s, ds]
        mus = mu0[:, ts]
        rs = np.broadcast_to(r_1[:, s : s + 1], (K, len(ts)))
        p_lo = np.clip(pis * np.exp(qL[ds])[None, :], 1e-3, 1.0)
        p_hi = np.clip(pis * np.exp(qU[ds])[None, :], 1e-3, 1.0)
        e_mat = _compute_rob_e_vec(
            ys.ravel(), mus.ravel(), p_lo.ravel(), p_hi.ravel(), pis.ravel(), rs.ravel()
        ).reshape(K, len(ts))
        e_state = e_mat.mean(axis=1)
        state_score[:, s] = e_state
        rej, _ = e_bh(e_state, alpha=alpha)
        alarms[:, s] = rej
    return {"alarms": alarms, "state_score": state_score}
