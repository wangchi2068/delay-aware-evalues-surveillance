"""Reporting-delay estimation.

Two estimators, both strictly F_{s-1}-measurable (at reporting time s they only read
Y[:, u, d] with u + d <= s - 1):

``estimate_pi_hat_legacy``
    The 77d7f28 lag-only completeness pi_hat[i, s, d] (empirical-Bayes shrinkage to the
    pooled ratio, mature window [s-150, s-60) daily / [s-26, s-6) weekly).

``estimate_weekday_delay_profile`` (roadmap 2.1, review M4)
    Reporting-calendar-aware completeness.  The increment probability at lag d for reference
    day t = s - d is stratified by the reporting weekday w = s mod 7, which for a fixed lag is the
    same as stratifying by the reference weekday v = (s - d) mod 7.  For every reference weekday v
    the cumulative completeness pi^(v)_d is estimated on a common set of mature reference days
    U_v = {u in [s - w_end, s - w_start): u = v mod 7} with an empirical-Bayes prior pooled over
    the K streams (strength tau).  Increments are p^(v)_d = pi^(v)_d - pi^(v)_{d-1}, so for every
    reference weekday the increments at the 7 reporting weekdays telescope exactly to the
    cumulative completeness pi^(v)_{d_max}: the reference-weekday effect is never counted twice
    (the denominator is the mature count of the reference day itself, which already carries the
    reference-day level).  Using one reference-day set per stratum is what makes the
    conservation exact; see deviations.md D-003.
"""

from __future__ import annotations

import numpy as np


def estimate_pi_hat_legacy(Y: np.ndarray, is_weekly: bool = False, baseline_mode: str = "deva_unbiased") -> np.ndarray:
    """Lag-only empirical-Bayes completeness pi_hat (K, T, D) exactly as in 77d7f28."""
    K, T, D = Y.shape
    pi_hat = np.ones((K, T, D), dtype=np.float64)

    if baseline_mode == "local7w_v1":
        w_start_lag, w_end_lag = (6, 26) if is_weekly else (35, 125)
    else:
        # Mature reference window: [s-150, s-60) daily / [s-26, s-6) weekly
        w_start_lag, w_end_lag = (6, 26) if is_weekly else (60, 150)

    prior_strength = 15.0 if is_weekly else 25.0
    early_gap = 2 if is_weekly else 14

    for s in range(T):
        u_lo = max(0, s - w_end_lag)
        u_hi = max(0, s - w_start_lag)
        if u_hi <= u_lo + (3 if is_weekly else 5):
            u_lo = 0
            u_hi = max(0, s - early_gap)
            if u_hi <= u_lo + 2:
                continue

        us = np.arange(u_lo, u_hi)
        lags = (s - 1) - us
        max_avail_d = np.minimum(lags, D - 1)
        denom_mat = Y[:, us, max_avail_d]
        tri_u = Y[:, us, :]
        ds_arr = np.arange(D)[None, :]
        valid_mask = (lags[:, None] >= ds_arr).astype(np.float64)

        num_st = np.einsum("kud,ud->kd", tri_u, valid_mask)
        den_st = denom_mat @ valid_mask
        pooled_pi = np.clip(
            num_st.sum(axis=0, keepdims=True) / np.maximum(den_st.sum(axis=0, keepdims=True), 1.0),
            1e-3,
            1.0,
        )
        st_pi = (num_st + prior_strength * pooled_pi) / (den_st + prior_strength)
        has_valid = np.any(valid_mask > 0, axis=0)
        if not np.all(has_valid):
            last_idx = max(0, int(np.sum(has_valid)) - 1)
            st_pi[:, ~has_valid] = st_pi[:, last_idx : last_idx + 1]
        pi_hat[:, s, :] = np.maximum.accumulate(np.clip(st_pi, 1e-3, 1.0), axis=1)
    return pi_hat


def increments_from_cumulative(pi_hat: np.ndarray, d_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Lag-only increment probabilities p[:, s, d] and previous completeness pprev[:, s, d]
    (= pi_hat[:, s, d-1], 0 for d = 0) for d = 0..d_max, both evaluated at reporting time s."""
    K, T, D = pi_hat.shape
    d_max = min(d_max, D - 1)
    p = np.zeros((K, T, d_max + 1))
    pprev = np.zeros((K, T, d_max + 1))
    p[:, :, 0] = pi_hat[:, :, 0]
    for d in range(1, d_max + 1):
        p[:, :, d] = np.maximum(0.0, pi_hat[:, :, d] - pi_hat[:, :, d - 1])
        pprev[:, :, d] = pi_hat[:, :, d - 1]
    return p, pprev


def estimate_weekday_delay_profile(
    Y: np.ndarray,
    d_max: int = 7,
    w_start: int = 35,
    w_end: int = 150,
    tau: float = 15.0,
    period: int = 7,
    min_days_per_stratum: int = 3,
    fallback_gap: int = 14,
    pi_fallback: np.ndarray | None = None,
) -> dict:
    """Reporting-weekday-stratified delay profile (roadmap 2.1).

    Returns a dict with arrays of shape (K, T, d_max + 1):
      ``p``      increment probability at lag d for reference day s - d, as seen at reporting day s;
      ``pprev``  completeness pi_{s-d, d-1} of that reference day before reporting day s (0 at d = 0);
      ``pi_cum`` the per-reference-weekday cumulative completeness pi^(v)_d at estimation time s,
                 indexed [:, s, d] for the reference weekday v = (s - d) mod period;
    and ``pi_v`` of shape (K, T, period, d_max + 1) with the full stratified profile per reference
    weekday (used by tests for the conservation identity).
    ``pi_fallback`` (lag-only pi_hat) is used where the causal window has too few reference days.
    """
    K, T, D = Y.shape
    d_max = min(d_max, D - 1)
    nd = d_max + 1
    pi_v = np.ones((K, T, period, nd), dtype=np.float64)
    used_fallback = np.zeros(T, dtype=bool)
    ds = np.arange(nd)

    for s in range(T):
        u_lo, u_hi = max(0, s - w_end), max(0, s - w_start)
        us = np.arange(u_lo, u_hi)
        counts = np.bincount(us % period, minlength=period) if len(us) else np.zeros(period, int)
        if len(us) == 0 or counts.min() < min_days_per_stratum:
            us = np.arange(0, max(0, s - fallback_gap))
            counts = np.bincount(us % period, minlength=period) if len(us) else np.zeros(period, int)
            used_fallback[s] = True
            if len(us) == 0 or counts.min() < 1:
                if pi_fallback is not None:
                    for v in range(period):
                        pi_v[:, s, v, :] = pi_fallback[:, s, :nd]
                continue
        lags = (s - 1) - us                                   # >= d for the lags we need
        d_av = np.minimum(lags, D - 1)
        den_u = Y[:, us, d_av]                                # (K, n_u) mature counts visible at s-1
        valid = (lags[:, None] >= ds[None, :]).astype(np.float64)  # (n_u, nd)
        num_u = Y[:, us, :nd] * valid[None, :, :]             # (K, n_u, nd)
        for v in range(period):
            sel = (us % period) == v
            if not np.any(sel):
                continue
            num = num_u[:, sel, :].sum(axis=1)                # (K, nd)
            den = (den_u[:, sel][:, :, None] * valid[None, sel, :]).sum(axis=1)  # (K, nd)
            pooled = np.clip(num.sum(axis=0) / np.maximum(den.sum(axis=0), 1.0), 1e-3, 1.0)
            st = (num + tau * pooled[None, :]) / (den + tau)
            pi_v[:, s, v, :] = np.maximum.accumulate(np.clip(st, 1e-3, 1.0), axis=1)

    p = np.zeros((K, T, nd))
    pprev = np.zeros((K, T, nd))
    pi_cum = np.zeros((K, T, nd))
    s_idx = np.arange(T)
    for d in range(nd):
        v = (s_idx - d) % period
        cur = pi_v[:, s_idx, v, d]
        pi_cum[:, :, d] = cur
        if d == 0:
            p[:, :, 0] = cur
        else:
            prev = pi_v[:, s_idx, v, d - 1]
            p[:, :, d] = cur - prev
            pprev[:, :, d] = prev
    return {"p": p, "pprev": pprev, "pi_cum": pi_cum, "pi_v": pi_v, "used_fallback": used_fallback}
