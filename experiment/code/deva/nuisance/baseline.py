"""Causal baseline mu0, day-of-week factors and dispersions r_{i,w} (77d7f28 numerics).

At reporting time s only Y[:, u, d] with u + d <= s - 1 is read.  The reference-day baseline
mu0[i, t] is the expected *final* count of reference day t (it includes the reference-weekday
factor dow[i, t, t mod 7]); r_{i,1} is the single-day NB shape and r_{i,w} the shape of
w-day sums (winsorised second-difference curvature, capped at w * r_{i,1}).
"""

from __future__ import annotations

import numpy as np

# For Z ~ N(0, 1) and q92 = Phi^{-1}(0.96) = 1.750686,
# E[clip(Z, -q92, q92)^2] = 0.92 - 2*q92*phi(q92) + 0.08*q92^2 = 0.863497
WINSOR_92_CONSISTENCY = 1.0 / 0.863497


def estimate_baseline_dispersion(
    Y: np.ndarray,
    pi_hat: np.ndarray,
    scales: tuple[int, ...] = (1, 3, 7, 14),
    is_weekly: bool = False,
    use_dow: bool = True,
    asym_up: float = 0.5,
    exp_down: float = 0.5,
    base_win_days: int = 49,
    r1_clip: tuple[float, float] = (2.0, 250.0),
) -> dict:
    """Return {"mu0", "dow", "r_scales"} given the completeness pi_hat used for nowcast inflation."""
    K, T, D = Y.shape
    mu0 = np.ones((K, T), dtype=np.float64)
    dow = np.ones((K, T, 7), dtype=np.float64)
    r_scales = {w: np.full((K, T), 20.0, dtype=np.float64) for w in scales}

    warmup = 6 if is_weekly else 35
    dow_win = 180
    idx_all = np.arange(T)

    for s in range(T):
        if s < warmup:
            mu0[:, s] = 5.0
            continue

        us_all = idx_all[:s]
        ds_all = np.minimum((s - 1) - us_all, D - 1)
        pis = np.maximum(pi_hat[:, s, ds_all], 0.05)
        zh = Y[:, us_all, ds_all] / pis

        if not is_weekly and use_dow:
            u_dw_lo, u_dw_hi = max(0, s - dow_win), max(7, s - 15)
            z_dw = zh[:, u_dw_lo:u_dw_hi]
            wd_idx = np.arange(u_dw_lo, u_dw_hi) % 7
            st_m = np.array([z_dw[:, wd_idx == wd].mean(axis=1) for wd in range(7)]).T
            pl_m = np.array([z_dw[:, wd_idx == wd].mean() for wd in range(7)])
            pl_n = pl_m / max(pl_m.mean(), 1e-6)
            st_n = st_m / np.maximum(st_m.mean(axis=1, keepdims=True), 1e-6)
            w_sh = np.clip(z_dw.mean(axis=1, keepdims=True) / 10.0, 0.2, 0.85)
            f_dw = w_sh * st_n + (1.0 - w_sh) * pl_n[None, :]
            f_dw /= np.maximum(f_dw.mean(axis=1, keepdims=True), 1e-6)
            dow[:, s, :] = np.clip(f_dw, 0.25, 2.5)
            zd = zh / dow[:, s, us_all % 7]
        else:
            zd = zh

        # Disjoint baseline windows: daily [s-49, s-15) (u <= s-16, disjoint from w<=14),
        # weekly [s-12, s-4) (u <= s-5, completely disjoint from w=4 test window [s-3, s]!)
        if not is_weekly:
            lo = max(0, s - base_win_days)
            hi = max(lo + 7, s - 15)
        else:
            lo = max(0, s - 12)
            hi = max(lo + 2, s - 4)

        seg = zd[:, lo:hi]
        mid = max(1, seg.shape[1] // 2)
        m1 = seg[:, :mid].mean(axis=1)
        m2 = seg[:, mid:].mean(axis=1)
        ratio = np.clip((m2 + 0.5) / (m1 + 0.5), 0.35, 2.5)
        eff_ratio = np.where(ratio < 1.0, ratio ** exp_down, ratio ** asym_up)
        level = seg.mean(axis=1)
        proj = level * eff_ratio
        if not is_weekly and use_dow:
            proj = proj * dow[:, s, s % 7]
        mu0[:, s] = np.maximum(proj, 0.1)

        # Single-day dispersion r_1 around 2-half trend with exact thinning+DoW Poisson variance correction
        tr = np.hstack([np.repeat(m1[:, None], mid, axis=1), np.repeat(m2[:, None], seg.shape[1] - mid, axis=1)])
        seg_pi = pis[:, lo:hi] if pis.ndim == 2 else pis[None, lo:hi]
        seg_dw = dow[:, s, us_all[lo:hi] % 7] if (not is_weekly and use_dow) else np.ones_like(seg)
        pois_var = np.mean(tr / np.maximum(seg_pi * seg_dw, 0.05), axis=1)
        tot_var = np.mean((seg - tr) ** 2, axis=1)
        m_all = np.maximum(seg.mean(axis=1), 0.2)
        r1_est = np.clip(m_all ** 2 / np.maximum(tot_var - pois_var, 1e-4), r1_clip[0], r1_clip[1])
        if 1 in r_scales:
            r_scales[1][:, s] = r1_est

        # Multiscale dispersion r_w via consistency-corrected Winsorized second-difference curvature
        lo_w = max(0, s - (32 if is_weekly else 91))
        seg_w = zd[:, lo_w:hi]
        pi_w = pis[:, lo_w:hi] if pis.ndim == 2 else pis[None, lo_w:hi]
        dw_w = dow[:, s, us_all[lo_w:hi] % 7] if (not is_weekly and use_dow) else np.ones_like(seg_w)
        cs = np.cumsum(np.pad(seg_w, ((0, 0), (1, 0))), axis=1)
        for w in scales:
            if w == 1:
                continue
            if seg_w.shape[1] > 2 * w + 4:
                ws = cs[:, w:] - cs[:, :-w]
                if ws.shape[1] > 2 * w + 4:
                    curv = ws[:, 2 * w :] - 2.0 * ws[:, w:-w] + ws[:, : -2 * w]
                    q92 = np.percentile(np.abs(curv), 92, axis=1, keepdims=True)
                    curv_w = np.clip(curv, -q92, q92)
                    vt = (np.mean(curv_w ** 2, axis=1) / 6.0) * WINSOR_92_CONSISTENCY
                else:
                    vt = 0.5 * np.mean((ws[:, w:] - ws[:, :-w]) ** 2, axis=1)
                mt = np.maximum(np.median(ws, axis=1), 0.2)
                pv = mt * np.mean(1.0 / np.maximum(pi_w * dw_w, 0.05), axis=1)
                r_raw = np.clip(mt ** 2 / np.maximum(vt - pv, 1e-4), 2.0, 250.0)
                # Conservative cap: independent sum of w NB(mu, r1) has shape <= w * r1
                r_scales[w][:, s] = np.minimum(r_raw, np.minimum(w * r1_est, 250.0))

    return {"mu0": mu0, "dow": dow, "r_scales": r_scales}
