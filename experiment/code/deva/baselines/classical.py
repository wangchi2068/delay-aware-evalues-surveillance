"""Classical comparators B1-B7 and B4-Agg (77d7f28 numerics).

B5 is renamed "B5 NB-exceedance (2x var)" (roadmap 3.2, review M11): it is a lag-0 negative-binomial
predictive exceedance test with the shape halved (variance of the overdispersion part doubled), not
an implementation of bodaDelay.  The old function names remain as aliases for the legacy scripts.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from ..detectors.deva_1d import run_deva_v1
from ..ebh import benjamini_hochberg
from ..nb import nb_logpmf, nb_pmf

B5_LABEL = "B5 NB-exceedance (2x var)"


def run_b1_delay_naive(Y: np.ndarray, comp: dict, alpha: float = 0.05, W: int = 9) -> dict:
    """B1: Delay-naive e-detector (pi == 1)."""
    naive_comp = {
        "pi_hat": np.ones_like(comp["pi_hat"]),
        "mu0": comp["mu0"],
        "r_scales": comp["r_scales"],
    }
    return run_deva_v1(Y, naive_comp, robust=False, alpha=alpha, W=W)


def run_b2_wait_maturity(
    Y: np.ndarray,
    comp: dict,
    band: tuple[np.ndarray, np.ndarray],
    alpha: float = 0.05,
    min_delay: int = 28,
    W_after: int = 9,
) -> dict:
    """B2: Wait-for-maturity robust e-detector restricted to delays >= min_delay."""
    return run_deva_v1(
        Y, comp, robust=True, band=band, alpha=alpha, W=min_delay + W_after, min_delay=min_delay
    )


def run_b3_cusum(
    Y: np.ndarray, comp: dict, k_mult: float = 2.0, h_thresh: float = 8.0, is_weekly: bool = False
) -> dict:
    """B3: Resetting/capped one-sided NB log-likelihood-ratio CUSUM on provisional counts.

    After crossing h_thresh, the accumulator resets to 0.5 * h_thresh (standard surveillance
    resetting rule so a past large wave never locks alarms permanently).
    """
    K, T, D = Y.shape
    pi0 = np.maximum(comp["pi_hat"][:, :, 0], 0.05)
    mu0_prov = np.maximum(pi0 * comp["mu0"], 1e-4)
    r_1 = comp["r_scales"][1]
    y_prov = Y[:, :, 0]
    warmup = 6 if is_weekly else 21

    C = np.zeros((K, T), dtype=np.float64)
    alarms = np.zeros((K, T), dtype=bool)
    cur = np.zeros(K, dtype=np.float64)
    for s in range(warmup, T):
        llr = nb_logpmf(y_prov[:, s], k_mult * mu0_prov[:, s], r_1[:, s]) - nb_logpmf(
            y_prov[:, s], mu0_prov[:, s], r_1[:, s]
        )
        cur = np.maximum(0.0, cur + llr)
        hit = cur >= h_thresh
        alarms[:, s] = hit
        C[:, s] = cur
        cur = np.where(hit, 0.5 * h_thresh, cur)
    return {"alarms": alarms, "score": C}


def _farrington_phi_and_p(
    z_ref: np.ndarray,
    t_ref: np.ndarray,
    y_thin: np.ndarray,
    mu_raw_pred: np.ndarray,
    pi_eff: np.ndarray,
) -> np.ndarray:
    """Compute Farrington quasi-Poisson exceedance p-values with exact thinning variance.

    Under latent quasi-Poisson Var(N) = phi_mature * mu_raw and Binomial(N, pi_eff) thinning,
    Var(Y_thin) = pi_eff * mu_raw * (1 + pi_eff * (phi_mature - 1)).
    Estimating phi_mature around a detrended/seasonal reference window and scaling properly
    prevents both S4 (1/pi_0 variance omission) and weekly seasonal phi explosion.
    """
    K, n_ref = z_ref.shape
    pvals = np.ones(K, dtype=np.float64)
    if n_ref < 4:
        return pvals

    # Fit simple WLS log-linear or two-half local mean on z_ref so seasonal slope doesn't inflate phi
    span = max(float(t_ref[-1] - t_ref[0]), 1.0)
    x = (t_ref - t_ref.mean()) / span
    mu_ref_hat = np.empty_like(z_ref)
    for i in range(K):
        yi = z_ref[i]
        m_i = max(float(np.mean(yi)), 0.25)
        if n_ref >= 8 and np.sum(yi > 0) >= 4:
            # Mildly regularized log-linear fit to remove within-window trend before computing residuals
            slope, intercept = np.polyfit(x, np.log(np.maximum(yi, 0.25)), 1)
            slope = float(np.clip(slope, -1.5, 1.5))
            mu_fit = np.exp(np.clip(intercept + slope * x, -3.0, 9.0))
            # Scale fitted curve to match weighted mean
            mu_fit *= m_i / max(float(np.mean(mu_fit)), 0.25)
            mu_ref_hat[i] = np.maximum(mu_fit, 0.25)
        else:
            mu_ref_hat[i] = m_i

    # Farrington Anscombe outlier reweighting
    ans = 1.5 * (
        np.power(np.maximum(z_ref, 0.0), 2.0 / 3.0) - np.power(mu_ref_hat, 2.0 / 3.0)
    ) / np.power(mu_ref_hat, 1.0 / 6.0)
    w = np.where(ans > 2.58, 1.0 / np.maximum(ans ** 2, 1.0), 1.0)
    w = w * (n_ref / np.maximum(np.sum(w, axis=1, keepdims=True), 1.0))

    phi_mature = np.maximum(
        1.0,
        np.sum(w * ((z_ref - mu_ref_hat) ** 2 / mu_ref_hat), axis=1) / max(n_ref - 2, 1),
    )

    mu_thin = np.maximum(pi_eff * mu_raw_pred, 0.15)
    # Exact variance of Binomial(N, pi_eff) when Var(N) = phi_mature * mu_raw, plus prediction SE factor
    var_thin = mu_thin * (1.0 + pi_eff * (phi_mature - 1.0)) * (1.0 + 1.0 / max(n_ref, 1))
    var_thin = np.maximum(var_thin, 0.15)

    # 2/3-power skewness-corrected normal exceedance probability on raw thinned count y_thin
    z_sc = (np.power(np.maximum(y_thin, 0.0), 2.0 / 3.0) - np.power(mu_thin, 2.0 / 3.0)) / np.maximum(
        np.sqrt((4.0 / 9.0) * np.power(mu_thin, 1.0 / 3.0) * (var_thin / mu_thin)), 1e-6
    )
    pvals = 1.0 - stats.norm.cdf(z_sc)
    return pvals


def compute_b4_pvalues(
    Y: np.ndarray, comp: dict, is_weekly: bool = False, min_pi: float = 0.05
) -> np.ndarray:
    """Faithful Farrington quasi-Poisson exceedance p-values on single-period provisional counts."""
    K, T, D = Y.shape
    pi_hat = comp["pi_hat"]
    mu0 = comp["mu0"]
    dow = comp["dow"]
    pvals = np.ones((K, T), dtype=np.float64)
    warmup = 6 if is_weekly else 35
    gap = 4 if is_weekly else 15

    for s in range(warmup, T):
        us_all = np.arange(0, max(0, s - gap))
        if len(us_all) < 4:
            continue
        if not is_weekly:
            us_w = us_all[us_all >= max(0, s - 49)]
            if len(us_w) < 6:
                continue
            ds_w = np.minimum((s - 1) - us_w, D - 1)
            z_w = (Y[:, us_w, ds_w] / np.maximum(pi_hat[:, s, ds_w], min_pi)) / dow[:, s, us_w % 7]
            # Evaluate on natural thinned count scale (mu0 already incorporates dow)
            pi0 = np.maximum(pi_hat[:, s, 0], min_pi)
            y_thin = Y[:, s, 0]
            mu_raw = mu0[:, s]
            pvals[:, s] = _farrington_phi_and_p(z_w, us_w.astype(np.float64), y_thin, mu_raw, pi0)
        else:
            # Use local detrended 8-week quiet window [s-12, s-4) matched to mu0[:, s]
            # so cross-season epidemic shifts do not explode phi_mature
            us_w = us_all[us_all >= max(0, s - 12)]
            if len(us_w) < 4:
                continue
            ds_w = np.minimum((s - 1) - us_w, D - 1)
            z_w = Y[:, us_w, ds_w] / np.maximum(pi_hat[:, s, ds_w], min_pi)
            pi0 = np.maximum(pi_hat[:, s, 0], min_pi)
            y_thin = Y[:, s, 0]
            mu_raw = mu0[:, s]
            pvals[:, s] = _farrington_phi_and_p(z_w, us_w.astype(np.float64), y_thin, mu_raw, pi0)

    return pvals


def compute_b4_agg_pvalues(
    Y: np.ndarray, comp: dict, w_agg: int = 7, is_weekly: bool = False, min_pi: float = 0.05
) -> np.ndarray:
    """B4-Agg: Farrington quasi-Poisson exceedance on w_agg-aggregated provisional counts S_{i,w}(s).

    Crucial ablation comparator isolating multiscale aggregation from the e-value / boosted e-BH rule.
    """
    K, T, D = Y.shape
    pi_hat = comp["pi_hat"]
    mu0 = comp["mu0"]
    dow = comp["dow"]
    pvals = np.ones((K, T), dtype=np.float64)
    warmup = 6 if is_weekly else 35
    gap = 4 if is_weekly else 15

    for s in range(warmup, T):
        us_all = np.arange(0, max(0, s - gap))
        if len(us_all) < w_agg + 4:
            continue
        if not is_weekly:
            us_hist = us_all[us_all >= max(0, s - 49)]
        else:
            us_hist = us_all[us_all >= max(0, s - 12)]
        if len(us_hist) < w_agg + 4:
            continue
        ds_h = np.minimum((s - 1) - us_hist, D - 1)
        z_h = Y[:, us_hist, ds_h] / np.maximum(pi_hat[:, s, ds_h], min_pi)
        if not is_weekly:
            z_h = z_h / dow[:, s, us_hist % 7]
        # Rolling w_agg-period sums on the same baseline window as B4
        cs = np.cumsum(np.pad(z_h, ((0, 0), (1, 0))), axis=1)
        z_sums = cs[:, w_agg:] - cs[:, :-w_agg]
        t_sums = us_hist[w_agg - 1 : w_agg - 1 + z_sums.shape[1]]

        # Target aggregated provisional count S_{i, w_agg}(s) on natural count scale
        t_lo = max(0, s - w_agg + 1)
        ts = np.arange(t_lo, s + 1)
        ds = np.minimum(s - ts, D - 1)
        y_slice = Y[:, ts, ds]
        mu_slice = mu0[:, ts]
        y_agg_thin = y_slice.sum(axis=1)
        mu_agg_raw = mu_slice.sum(axis=1)
        pi_slice = np.maximum(pi_hat[:, s, ds], min_pi)
        pi_bar = np.sum(pi_slice * mu_slice, axis=1) / np.maximum(mu_agg_raw, 1e-9)

        pvals[:, s] = _farrington_phi_and_p(
            z_sums, t_sums.astype(np.float64), y_agg_thin, mu_agg_raw, pi_bar
        )
    return pvals


def run_b4_farrington(pvals: np.ndarray, alpha: float = 0.001) -> dict:
    """Apply per-time BH across states at nominal alpha to Farrington p-values."""
    K, T = pvals.shape
    alarms = np.zeros((K, T), dtype=bool)
    for s in range(T):
        alarms[:, s] = benjamini_hochberg(pvals[:, s], alpha)
    return {"alarms": alarms}


def compute_b5_nbexc_pvalues(
    Y: np.ndarray, comp: dict, post_inflation: float = 2.0, is_weekly: bool = False
) -> np.ndarray:
    """B5 NB-exceedance (2x var): lag-0 NB predictive exceedance p-values, shape r1 / post_inflation."""
    K, T, D = Y.shape
    pi0 = np.maximum(comp["pi_hat"][:, :, 0], 0.05)
    mu_prov = np.maximum(pi0 * comp["mu0"], 1e-4)
    r_post = np.maximum(comp["r_scales"][1] / post_inflation, 1.5)
    y0 = Y[:, :, 0]
    pvals = np.ones((K, T), dtype=np.float64)
    warmup = 6 if is_weekly else 21
    for s in range(warmup, T):
        for i in range(K):
            yk = int(np.round(y0[i, s]))
            if yk <= 0:
                pvals[i, s] = 1.0
            else:
                ys = np.arange(yk, dtype=np.float64)
                cdf_below = float(np.sum(nb_pmf(ys, mu_prov[i, s], r_post[i, s])))
                pvals[i, s] = max(0.0, 1.0 - cdf_below)
    return pvals


def run_b5_nbexc(pvals: np.ndarray, thresh: float = 0.01) -> dict:
    return {"alarms": pvals <= thresh}


def run_b6_nowcast_cusum(
    Y: np.ndarray, comp: dict, h_thresh: float = 10.0, is_weekly: bool = False
) -> dict:
    """B6: Resetting smoothed IPW nowcast CUSUM with exact 1/pi_d thinning variance."""
    K, T, D = Y.shape
    pi0 = np.maximum(comp["pi_hat"][:, :, 0], 0.05)
    mu0 = np.maximum(comp["mu0"], 0.2)
    r_1 = comp["r_scales"][1]
    nowcast = Y[:, :, 0] / pi0
    if not is_weekly:
        sm = np.copy(nowcast)
        pi_eff = np.copy(pi0)
        for s in range(2, T):
            p1 = np.maximum(comp["pi_hat"][:, s, min(1, D - 1)], 0.05)
            p2 = np.maximum(comp["pi_hat"][:, s, min(2, D - 1)], 0.05)
            sm[:, s] = (Y[:, s, 0] / pi0[:, s] + Y[:, s - 1, min(1, D - 1)] / p1 + Y[:, s - 2, min(2, D - 1)] / p2) / 3.0
            # Effective harmonic mean of retention fractions for 3-day IPW variance
            pi_eff[:, s] = 3.0 / (1.0 / pi0[:, s] + 1.0 / p1 + 1.0 / p2)
    else:
        sm = nowcast
        pi_eff = pi0

    alarms = np.zeros((K, T), dtype=bool)
    C = np.zeros((K, T), dtype=np.float64)
    cur = np.zeros(K, dtype=np.float64)
    start = 6 if is_weekly else 21
    for s in range(start, T):
        # Exact variance of Y_t/pi_t under NB(mu, r) thinned by pi_t is mu/pi_t + mu^2/r
        var_ipw = mu0[:, s] / np.maximum(pi_eff[:, s], 0.05) + (mu0[:, s] ** 2) / r_1[:, s]
        if not is_weekly:
            var_ipw = var_ipw / 3.0 + (2.0 / 3.0) * (mu0[:, s] ** 2) / r_1[:, s]
        sd = np.sqrt(np.maximum(var_ipw, 0.25))
        z = (sm[:, s] - mu0[:, s]) / sd - 0.5
        cur = np.maximum(0.0, cur + z)
        hit = cur >= h_thresh
        alarms[:, s] = hit
        C[:, s] = cur
        cur = np.where(hit, 0.5 * h_thresh, cur)
    return {"alarms": alarms, "score": C}


def run_b7_provisional_bh(
    Y: np.ndarray, comp: dict, alpha: float = 0.05, is_weekly: bool = False
) -> dict:
    """B7: Provisional count vs provisional (unadjusted) baseline via NB p-value + BH."""
    K, T, D = Y.shape
    y0 = Y[:, :, 0]
    alarms = np.zeros((K, T), dtype=bool)
    start = 6 if is_weekly else 21
    win = 12 if is_weekly else 49
    gap = 4 if is_weekly else 15
    for s in range(start, T):
        mu_raw = np.maximum(np.mean(y0[:, max(0, s - win) : max(1, s - gap)], axis=1), 0.1)
        r_1 = comp["r_scales"][1][:, s]
        pvals = np.ones(K, dtype=np.float64)
        for i in range(K):
            yk = int(np.round(y0[i, s]))
            if yk > 0:
                ys = np.arange(yk, dtype=np.float64)
                pvals[i] = max(0.0, 1.0 - float(np.sum(nb_pmf(ys, mu_raw[i], r_1[i]))))
        alarms[:, s] = benjamini_hochberg(pvals, alpha)
    return {"alarms": alarms}


# Legacy names (77d7f28) kept for the archived scripts.
compute_b5_boda_pvalues = compute_b5_nbexc_pvalues
run_b5_boda = run_b5_nbexc
