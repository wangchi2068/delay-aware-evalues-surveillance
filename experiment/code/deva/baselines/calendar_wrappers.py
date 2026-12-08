"""Calendar-aware wrappers for classical comparators (2xN factorial front-end separation).

Replaces lag-only pi_hat with reporting-weekday-stratified completeness and suppresses alarms on
F_{s-1}-detected closed reporting days so classical rules (B4, B4-Agg, B5, B7, B8) receive the
exact same reporting-calendar front-end as the e-value detectors.
"""

from __future__ import annotations

import numpy as np

from ..calendar import closed_days
from ..ebh import benjamini_hochberg
from ..nb import nb_pmf
from ..nuisance.delay import estimate_weekday_delay_profile
from ..predictive import arrival_increments
from .classical import (
    _farrington_phi_and_p,
    compute_b5_nbexc_pvalues,
    run_b4_farrington,
    run_b5_nbexc,
)
from .nowcast import compute_b8_pvalues, run_b8_bayes_nowcast


def calendar_components(
    Y: np.ndarray,
    comp: dict,
    *,
    d_inc: int = 7,
    is_weekly: bool = False,
    omega_closed: float = 0.05,
    omega_window: int = 56,
) -> tuple[dict, np.ndarray]:
    """Return ``(comp_cal, skip_mask)`` attaching weekday-stratified completeness and closed days."""
    K, T, D = Y.shape
    if is_weekly:
        skip = np.zeros(T, dtype=bool)
        return dict(comp), skip

    arr = arrival_increments(Y, min(d_inc, D - 1), clip_neg_inc=True)
    skip, _ = closed_days(arr["dx"], omega_closed=omega_closed, window=omega_window, is_weekly=False)
    wd = estimate_weekday_delay_profile(
        Y,
        d_max=D - 1,
        w_start=35,
        w_end=150,
        tau=15.0,
        pi_fallback=comp["pi_hat"],
    )
    comp_cal = dict(comp)
    comp_cal["pi_hat"] = wd["pi_cum"]
    comp_cal["pi_v"] = wd["pi_v"]
    return comp_cal, skip


def compute_b4_pvalues_cal(
    Y: np.ndarray,
    comp_cal: dict,
    skip: np.ndarray | None = None,
    *,
    is_weekly: bool = False,
    min_pi: float = 0.05,
) -> np.ndarray:
    """B4 Farrington p-values using exact reference-weekday completeness ``pi_v`` and skip mask."""
    if "pi_v" not in comp_cal or is_weekly:
        from .classical import compute_b4_pvalues
        pv = compute_b4_pvalues(Y, comp_cal, is_weekly=is_weekly, min_pi=min_pi)
        if skip is not None:
            pv[:, skip] = 1.0
        return pv

    K, T, D = Y.shape
    pi_v = comp_cal["pi_v"]
    pi_cum = comp_cal["pi_hat"]
    mu0 = comp_cal["mu0"]
    dow = comp_cal["dow"]
    pvals = np.ones((K, T), dtype=np.float64)
    warmup, gap = 35, 15
    for s in range(warmup, T):
        if skip is not None and skip[s]:
            continue
        us_all = np.arange(0, max(0, s - gap))
        if len(us_all) < 4:
            continue
        us_w = us_all[us_all >= max(0, s - 49)]
        if len(us_w) < 6:
            continue
        ds_w = np.minimum((s - 1) - us_w, D - 1)
        pi_hist = pi_v[:, s, us_w % 7, ds_w]
        z_w = (Y[:, us_w, ds_w] / np.maximum(pi_hist, min_pi)) / dow[:, s, us_w % 7]
        pi0 = np.maximum(pi_cum[:, s, 0], min_pi)
        pvals[:, s] = _farrington_phi_and_p(z_w, us_w.astype(np.float64), Y[:, s, 0], mu0[:, s], pi0)
    return pvals


def compute_b4_agg_pvalues_cal(
    Y: np.ndarray,
    comp_cal: dict,
    skip: np.ndarray | None = None,
    *,
    w_agg: int = 7,
    is_weekly: bool = False,
    min_pi: float = 0.05,
) -> np.ndarray:
    """B4-Agg Farrington p-values on 7-period sums using ``pi_v`` and closed-day skip."""
    if "pi_v" not in comp_cal or is_weekly:
        from .classical import compute_b4_agg_pvalues
        pv = compute_b4_agg_pvalues(Y, comp_cal, w_agg=w_agg, is_weekly=is_weekly, min_pi=min_pi)
        if skip is not None:
            pv[:, skip] = 1.0
        return pv

    K, T, D = Y.shape
    pi_v = comp_cal["pi_v"]
    pi_cum = comp_cal["pi_hat"]
    mu0 = comp_cal["mu0"]
    dow = comp_cal["dow"]
    pvals = np.ones((K, T), dtype=np.float64)
    warmup, gap = 35, 15
    for s in range(warmup, T):
        if skip is not None and skip[s]:
            continue
        us_all = np.arange(0, max(0, s - gap))
        if len(us_all) < w_agg + 4:
            continue
        us_hist = us_all[us_all >= max(0, s - 49)]
        if len(us_hist) < w_agg + 4:
            continue
        ds_h = np.minimum((s - 1) - us_hist, D - 1)
        pi_hist = pi_v[:, s, us_hist % 7, ds_h]
        z_h = (Y[:, us_hist, ds_h] / np.maximum(pi_hist, min_pi)) / dow[:, s, us_hist % 7]
        cs = np.cumsum(np.pad(z_h, ((0, 0), (1, 0))), axis=1)
        z_sums = cs[:, w_agg:] - cs[:, :-w_agg]
        t_sums = us_hist[w_agg - 1 : w_agg - 1 + z_sums.shape[1]]

        ts = np.arange(max(0, s - w_agg + 1), s + 1)
        ds = np.minimum(s - ts, D - 1)
        y_agg_thin = Y[:, ts, ds].sum(axis=1)
        mu_slice = mu0[:, ts]
        mu_agg_raw = mu_slice.sum(axis=1)
        pi_slice = np.maximum(pi_cum[:, s, ds], min_pi)
        pi_bar = np.sum(pi_slice * mu_slice, axis=1) / np.maximum(mu_agg_raw, 1e-9)
        pvals[:, s] = _farrington_phi_and_p(z_sums, t_sums.astype(np.float64), y_agg_thin, mu_agg_raw, pi_bar)
    return pvals


def run_b7_cal(
    Y: np.ndarray,
    comp_cal: dict,
    skip: np.ndarray | None = None,
    *,
    alpha: float = 0.05,
    is_weekly: bool = False,
) -> dict:
    """B7 with calendar front-end: match same reporting weekday on baseline and skip closed days."""
    K, T, _ = Y.shape
    y0 = Y[:, :, 0]
    alarms = np.zeros((K, T), dtype=bool)
    start = 6 if is_weekly else 21
    win = 12 if is_weekly else 49
    gap = 4 if is_weekly else 15
    for s in range(start, T):
        if skip is not None and skip[s]:
            continue
        lo, hi = max(0, s - win), max(1, s - gap)
        us = np.arange(lo, hi)
        if not is_weekly:
            same = us[(us % 7) == (s % 7)]
            if len(same) >= 2:
                us = same
        mu_raw = np.maximum(np.mean(y0[:, us], axis=1), 0.1)
        r_1 = comp_cal["r_scales"][1][:, s]
        pvals = np.ones(K, dtype=np.float64)
        for i in range(K):
            yk = int(np.round(y0[i, s]))
            if yk > 0:
                ys = np.arange(yk, dtype=np.float64)
                pvals[i] = max(0.0, 1.0 - float(np.sum(nb_pmf(ys, mu_raw[i], r_1[i]))))
        alarms[:, s] = benjamini_hochberg(pvals, alpha)
    return {"alarms": alarms}


def compute_classical_pvalues_bundle(
    Y: np.ndarray,
    comp: dict,
    *,
    calendar: bool = False,
    is_weekly: bool = False,
    w_agg: int = 7,
    comp_cal: dict | None = None,
    skip: np.ndarray | None = None,
) -> dict:
    """Precompute p-value matrices for {B4, B4_Agg, B5, B8} with Calendar OFF or ON."""
    from .classical import compute_b4_agg_pvalues, compute_b4_pvalues

    if not calendar:
        return {
            "b4_pv": compute_b4_pvalues(Y, comp, is_weekly=is_weekly),
            "b4_agg_pv": compute_b4_agg_pvalues(Y, comp, w_agg=w_agg, is_weekly=is_weekly),
            "b5_pv": compute_b5_nbexc_pvalues(Y, comp, is_weekly=is_weekly),
            "b8_pv": compute_b8_pvalues(Y, comp, is_weekly=is_weekly)["pvals"],
            "comp": comp,
            "skip": None,
        }

    if comp_cal is None or skip is None:
        comp_cal, skip = calendar_components(Y, comp, is_weekly=is_weekly)
    b5_pv = compute_b5_nbexc_pvalues(Y, comp_cal, is_weekly=is_weekly)
    b8_pv = compute_b8_pvalues(Y, comp_cal, is_weekly=is_weekly)["pvals"]
    b5_pv[:, skip] = 1.0
    b8_pv[:, skip] = 1.0
    return {
        "b4_pv": compute_b4_pvalues_cal(Y, comp_cal, skip, is_weekly=is_weekly),
        "b4_agg_pv": compute_b4_agg_pvalues_cal(Y, comp_cal, skip, w_agg=w_agg, is_weekly=is_weekly),
        "b5_pv": b5_pv,
        "b8_pv": b8_pv,
        "comp": comp_cal,
        "skip": skip,
    }


def alarms_from_bundle(bundle: dict, method: str, setting: float, Y: np.ndarray, *, is_weekly: bool = False) -> np.ndarray:
    """Materialize boolean alarm array (K, T) for a classical method from precomputed p-values."""
    if method == "B4_farrington":
        alm = run_b4_farrington(bundle["b4_pv"], alpha=setting)["alarms"]
    elif method == "B4_Agg":
        alm = run_b4_farrington(bundle["b4_agg_pv"], alpha=setting)["alarms"]
    elif method == "B5_nbexc":
        alm = run_b5_nbexc(bundle["b5_pv"], thresh=setting)["alarms"]
    elif method == "B8_bayes_nowcast":
        alm = run_b8_bayes_nowcast(bundle["b8_pv"], alpha=setting)["alarms"]
    elif method == "B7_prov_bh":
        if bundle["skip"] is not None:
            alm = run_b7_cal(Y, bundle["comp"], bundle["skip"], alpha=setting, is_weekly=is_weekly)["alarms"]
        else:
            from .classical import run_b7_provisional_bh
            alm = run_b7_provisional_bh(Y, bundle["comp"], alpha=setting, is_weekly=is_weekly)["alarms"]
    else:
        raise ValueError(f"Unknown classical method: {method}")
    if bundle["skip"] is not None:
        alm[:, bundle["skip"]] = False
    return alm
