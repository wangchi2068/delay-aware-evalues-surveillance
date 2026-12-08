"""Ambiguity bands for the robust e-value.

``calibrate_ambiguity_band`` (77d7f28): per-lag log-ratio quantiles of realised vs estimated
completeness pi_hat on matured development counts; the shipped SB-DEVA-R then multiplies the
whole one-step arrival sum by exp(qL[d_inc]), exp(qU[d_inc]) (``legacy_phi_band``).  Review M10:
this calibrates a cumulative quantity and applies it to the one-step increment.

``calibrate_onestep_band`` (roadmap 2.3): calibrates the band on the quantity it is applied to,
the pooled one-step predictive log ratio u_s = log((sum_i dX_i(s) + 0.5) / (sum_i mu_dX_i(s) + 0.5))
over open, non-elevated development days, either globally or per reporting weekday.
"""

from __future__ import annotations

import numpy as np

LEGACY_PHI_CLIP = (0.65, 0.98, 1.02, 1.30)
V2_PHI_CLIP = (0.65, 0.98, 1.02, 1.45)


def calibrate_ambiguity_band(
    Y: np.ndarray,
    pi_hat: np.ndarray,
    dev_end_idx: int,
    d_mature: int = 60,
    min_pooled_obs: float = 200.0,
    q_lo: float = 0.05,
    q_hi: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal ambiguity band calibrated ONLY from data observed <= dev_end_idx - 1.

    Uses counts matured strictly inside the development split (valid_t < dev_end_idx - d_mature)
    with denominator observed on or before dev_end_idx - 1, isolating systematic estimation error
    in pi_hat from single-day Binomial sampling noise (which is already inside Lemma 4.1).
    """
    K, T, D = Y.shape
    end = min(dev_end_idx, T)
    qL = np.full(D, -0.25, dtype=np.float64)
    qU = np.full(D, 0.25, dtype=np.float64)

    mature_end = max(0, end - d_mature)
    if mature_end < 10:
        return qL, qU

    ref_t = np.arange(0, mature_end)
    den_d = np.minimum(end - 1 - ref_t, D - 1)
    obs_mature = Y[:, ref_t, den_d]  # strictly observed <= dev_end_idx - 1
    pooled_obs = obs_mature.sum(axis=0)

    for d in range(D):
        valid_mask = ((end - 1 - ref_t) >= max(d + 1, d_mature)) & (pooled_obs >= min_pooled_obs)
        if np.sum(valid_mask) < 8:
            qL[d] = -0.20 if d < max(2, D // 6) else -0.10
            qU[d] = 0.20 if d < max(2, D // 6) else 0.10
            continue
        vt = ref_t[valid_mask]
        s_idx = vt + d
        den_sub = obs_mature[:, valid_mask]
        num_sub = Y[:, vt, d]
        est_sub = pi_hat[:, s_idx, d]
        realised = num_sub.sum(axis=0) / den_sub.sum(axis=0)
        est = np.sum(est_sub * den_sub, axis=0) / den_sub.sum(axis=0)
        mask = (realised > 1e-3) & (est > 1e-3)
        if np.sum(mask) < 5:
            continue
        log_ratios = np.log(realised[mask] / est[mask])
        qL[d] = float(np.quantile(log_ratios, q_lo))
        qU[d] = float(np.quantile(log_ratios, q_hi))

    def smooth_med(arr):
        out = arr.copy()
        for d in range(D):
            out[d] = np.median(arr[max(0, d - 2) : min(D, d + 3)])
        return out

    qL = np.minimum(smooth_med(qL), -0.02)
    qU = np.maximum(smooth_med(qU), 0.02)
    return qL, qU


def legacy_phi_band(band: tuple[np.ndarray, np.ndarray], d_inc: int,
                    clip: tuple[float, float, float, float] = LEGACY_PHI_CLIP) -> tuple[float, float]:
    """phi_L = clip(exp(qL[d_inc]), c0, c1), phi_U = clip(exp(qU[d_inc]), c2, c3) as shipped."""
    qL, qU = band
    p_lo = float(np.clip(np.exp(qL[d_inc]), clip[0], clip[1]))
    p_hi = float(np.clip(np.exp(qU[d_inc]), clip[2], clip[3]))
    return p_lo, p_hi


def onestep_log_ratios(dx: np.ndarray, mu_dx: np.ndarray, use_cells: np.ndarray, s_lo: int, s_hi: int,
                       open_days: np.ndarray | None = None, offset: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Daily pooled one-step log ratios u_s for s in [s_lo, s_hi) on open days.

    ``use_cells`` (K, T) bool marks the cells allowed in the pool (e.g. non-elevated cells); days
    without any usable cell are skipped.  Returns (days, u)."""
    days, us = [], []
    for s in range(max(0, s_lo), s_hi):
        if open_days is not None and not open_days[s]:
            continue
        sel = use_cells[:, s]
        if not np.any(sel):
            continue
        num = float(dx[sel, s].sum()) + offset
        den = float(mu_dx[sel, s].sum()) + offset
        days.append(s)
        us.append(np.log(num / den))
    return np.asarray(days, dtype=int), np.asarray(us, dtype=np.float64)


def calibrate_onestep_band(
    dx: np.ndarray,
    mu_dx: np.ndarray,
    s_lo: int,
    s_hi: int,
    use_cells: np.ndarray | None = None,
    open_days: np.ndarray | None = None,
    q_lo: float = 0.05,
    q_hi: float = 0.95,
    mode: str = "global",
    period: int = 7,
    min_days: int = 8,
    clip: tuple[float, float, float, float] = V2_PHI_CLIP,
    r_dx: np.ndarray | None = None,
    noise_correct: bool = False,
) -> dict:
    """One-step ratio band (roadmap 2.3).

    ``noise_correct`` (deviation D-006 candidate): the pooled log ratio u_s contains the working-model
    sampling noise of the pooled arrival sum, which the NB likelihood already accounts for.  With
    v_s = sum_i Var_i(s) / (sum_i mu_i(s) + 0.5)^2 (Var_i = mu + mu^2 / r_dX, delta method), the systematic
    component has variance max(0, Var(u) - mean(v)); the band is exp(mean(u) + z_q sd_sys) with normal
    quantiles z_q, clipped as usual.

    Only days s in [s_lo, s_hi) (development) enter.  Returns a dict with per-reporting-day
    arrays ``phi_lo``, ``phi_hi`` of length T (weekday mode: indexed by s mod period, global
    otherwise), the global values, the number of calibration days and the raw quantiles.
    """
    K, T = dx.shape
    if use_cells is None:
        use_cells = np.ones((K, T), dtype=bool)
    days, u = onestep_log_ratios(dx, mu_dx, use_cells, s_lo, s_hi, open_days)
    noise = None
    if noise_correct:
        if r_dx is None:
            raise ValueError("noise_correct needs r_dx")
        var = mu_dx + mu_dx ** 2 / np.maximum(r_dx, 1e-9)
        noise = np.array([float(var[use_cells[:, s], s].sum()) / (float(mu_dx[use_cells[:, s], s].sum()) + 0.5) ** 2
                          for s in days]) if len(days) else np.zeros(0)
    from scipy.stats import norm

    def _band(vals, sel=None):
        if noise is None:
            ql, qh = float(np.quantile(vals, q_lo)), float(np.quantile(vals, q_hi))
        else:
            nv = noise if sel is None else noise[sel]
            sd_sys = float(np.sqrt(max(0.0, np.var(vals, ddof=1) - float(np.mean(nv)))))
            m = float(np.mean(vals))
            ql, qh = m + float(norm.ppf(q_lo)) * sd_sys, m + float(norm.ppf(q_hi)) * sd_sys
        return (float(np.clip(np.exp(ql), clip[0], clip[1])), float(np.clip(np.exp(qh), clip[2], clip[3])), ql, qh)

    if len(u) < min_days:
        g = (clip[0], clip[3], float("nan"), float("nan"))   # most conservative clip band
    else:
        g = _band(u)
    phi_lo = np.full(T, g[0])
    phi_hi = np.full(T, g[1])
    per_wd = {}
    if mode == "weekday":
        for w in range(period):
            sel = (days % period) == w
            if np.sum(sel) >= min_days:
                b = _band(u[sel], sel)
                per_wd[w] = {"phi_lo": b[0], "phi_hi": b[1], "q_lo": b[2], "q_hi": b[3], "n": int(np.sum(sel))}
                idx = np.arange(T) % period == w
                phi_lo[idx], phi_hi[idx] = b[0], b[1]
            else:
                per_wd[w] = {"fallback": "global", "n": int(np.sum(sel))}
    elif mode != "global":
        raise ValueError(f"unknown band mode {mode}")
    return {
        "phi_lo": phi_lo, "phi_hi": phi_hi, "global": {"phi_lo": g[0], "phi_hi": g[1], "q_lo": g[2], "q_hi": g[3]},
        "per_weekday": per_wd, "n_days": int(len(u)), "mode": mode, "q": (q_lo, q_hi), "clip": clip,
        "noise_correct": bool(noise_correct),
        "u_mean": float(np.mean(u)) if len(u) else None, "u_var": float(np.var(u, ddof=1)) if len(u) > 1 else None,
        "noise_var_mean": float(np.mean(noise)) if noise is not None and len(noise) else None,
    }
