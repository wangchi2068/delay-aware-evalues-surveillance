"""MS-DEVA-P/R (multiscale average of window e-values) and the unused B-DEVA boosted variants (77d7f28)."""

from __future__ import annotations

import numpy as np

from ..boost import compute_exact_boost_factor
from ..ebh import e_bh
from ..evalues import RHO_GRID, e_plugin as _compute_log_e_single, e_robust as _compute_rob_e_vec


def run_deva_v2(
    Y: np.ndarray,
    comp: dict,
    variant: str = "B-DEVA-R",
    scales: tuple[int, ...] = (1, 3, 7, 14),
    alpha: float = 0.05,
    band: tuple[np.ndarray, np.ndarray] | None = None,
    rho_grid: np.ndarray = RHO_GRID,
    fast_boost_cache: bool = False,
) -> dict:
    """Run multiscale DEVA (MS-DEVA-P/R or Boosted B-DEVA-P/R) with deterministic exact boosting."""
    K, T, D = Y.shape
    pi_hat = comp["pi_hat"]
    mu0 = comp["mu0"]
    r_scales = comp["r_scales"]
    is_robust = variant.endswith("-R")
    is_boosted = variant.startswith("B-DEVA")

    if is_robust and band is None:
        raise ValueError("band required for robust DEVA variants")
    if is_robust:
        qL, qU = band

    n_w = len(scales)
    m_fam = K * n_w if is_boosted else K
    alarms = np.zeros((K, T), dtype=bool)
    e_raw = np.ones((K, T, n_w), dtype=np.float64)
    boost_factors = np.ones((K, T, n_w), dtype=np.float64)
    state_score = np.ones((K, T), dtype=np.float64)
    hyp_rejections = np.zeros((K, T, n_w), dtype=bool)
    # fast_boost_cache is ignored: always use exact per-cell boost factors.
    _ = fast_boost_cache

    for s in range(T):
        b_mat = np.ones((K, n_w), dtype=np.float64)
        for wi, w in enumerate(scales):
            t_lo = max(0, s - w + 1)
            ts = np.arange(t_lo, s + 1)
            ds = np.minimum(s - ts, D - 1)
            S_iw = Y[:, ts, ds].sum(axis=1)
            mu_slice = mu0[:, ts]
            mu_raw_iw = mu_slice.sum(axis=1)
            pi_slice = pi_hat[:, s, ds]
            pi_bar = np.sum(pi_slice * mu_slice, axis=1) / np.maximum(mu_raw_iw, 1e-9)
            mu_eff = np.maximum(pi_bar * mu_raw_iw, 1e-4)
            r_iw = r_scales[w][:, s]

            if not is_robust:
                e_vec = _compute_log_e_single(S_iw, mu_eff, r_iw, rho_grid=rho_grid)
                e_raw[:, s, wi] = e_vec
            else:
                pi_bar_lo = np.sum(
                    np.clip(pi_slice * np.exp(qL[ds])[None, :], 1e-3, 1.0) * mu_slice, axis=1
                ) / np.maximum(mu_raw_iw, 1e-9)
                pi_bar_hi = np.sum(
                    np.clip(pi_slice * np.exp(qU[ds])[None, :], 1e-3, 1.0) * mu_slice, axis=1
                ) / np.maximum(mu_raw_iw, 1e-9)
                e_vec = _compute_rob_e_vec(
                    S_iw, mu_raw_iw, pi_bar_lo, pi_bar_hi, pi_bar, r_iw, rho_grid=rho_grid
                )
                e_raw[:, s, wi] = e_vec

            if is_boosted:
                for i in range(K):
                    rat = (
                        (
                            float(pi_bar_lo[i] / max(pi_bar[i], 1e-6)),
                            float(pi_bar_hi[i] / max(pi_bar[i], 1e-6)),
                        )
                        if is_robust
                        else None
                    )
                    b_mat[i, wi] = compute_exact_boost_factor(
                        mu_eff[i], r_iw[i], m=m_fam, alpha=alpha, rho_grid=rho_grid, pi_band_ratio=rat
                    )

        boost_factors[:, s, :] = b_mat
        if not is_boosted:
            E_s = np.mean(e_raw[:, s, :], axis=1)
            state_score[:, s] = E_s
            rej, _ = e_bh(E_s, alpha=alpha)
            alarms[:, s] = rej
        else:
            b_e = e_raw[:, s, :] * b_mat
            state_score[:, s] = np.max(b_e, axis=1)
            rej, _ = e_bh(b_e.ravel(), alpha=alpha)
            rej_mat = rej.reshape(K, n_w)
            hyp_rejections[:, s, :] = rej_mat
            alarms[:, s] = rej_mat.any(axis=1)

    return {
        "alarms": alarms,
        "state_score": state_score,
        "e_raw": e_raw,
        "boost_factors": boost_factors,
        "hyp_rejections": hyp_rejections,
    }


run_ms_deva = run_deva_v2
