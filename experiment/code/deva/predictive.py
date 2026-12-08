"""One-step predictive law of the arrival sum dX_i(s) = sum_{d=0}^{d_inc} [Y_{i,s-d}(s) - Y_{i,s-d}(s-1)].

Kernels (selected by ``kernel``):

``legacy_065_035``  77d7f28: mu = sum_d p_d mu0_{s-d} with lag-only increments, shape
                    r = min(r1 * (0.65 * eff + 0.35), 120), eff = (sum m)^2 / sum m^2 in [1, 4].
``uncond_r1``       mu = sum_d p_d mu0_{s-d}; shared shape r = r_{i,1}  (roadmap V2-UncondR1).
``cond_prop``       reference-date Gamma-Poisson conditional law (roadmap 2.2, new Lemma 4.1(a)):
                    given F_{s-1}, dY_{s-d}(s) ~ NB(m_d, r_d) independently over d with
                        r_d = r1 + Y_{s-d}(s-1),
                        m_d = (r1 + Y_{s-d}(s-1)) / (r1 + mu0_{s-d} pi_{d-1}) * mu0_{s-d} p_d,
                    mean mu = sum m_d, Var = sum (m_d + m_d^2 / r_d), r_eff = mu^2 / (Var - mu), and the
                    baseline-estimation variance is propagated as a shared multiplicative frailty:
                        r_pred = (1 / r_eff + c_win / r1)^(-1)        (roadmap V2-CondProp).
``exact_conv``      same conditional means/shapes, but the e-value and boost use the exact discrete
                    convolution of the per-lag NB laws mixed over the shared baseline frailty
                    Gamma(r1 / c_win) (roadmap V2-ExactConv; see ``exact_conv_pmf``).

Delay modes (roadmap 3.1 in-architecture ablations): ``estimated`` (default), ``pi1`` (pi_hat == 1:
everything expected at lag 0, nothing later), ``same_lag`` (null mean = local mean of the same arrival
statistic over [s-49, s-15), weekday-matched on daily panels; B7-style implicit delay adjustment).
"""

from __future__ import annotations

import numpy as np

R_FLOOR = 1.5   # same floor as the boost


def arrival_increments(Y: np.ndarray, d_inc: int, clip_neg_inc: bool = True) -> dict:
    """dx (K, T); per-lag increments inc (K, T, d_inc+1); previously reported Y_{s-d}(s-1) yprev.

    Reporting days s < d_inc are left at zero (as in 77d7f28)."""
    K, T, D = Y.shape
    d_inc = min(d_inc, D - 1)
    inc = np.zeros((K, T, d_inc + 1))
    yprev = np.zeros((K, T, d_inc + 1))
    s = np.arange(d_inc, T)
    inc[:, s, 0] = Y[:, s, 0]
    for d in range(1, d_inc + 1):
        raw = Y[:, s - d, d] - Y[:, s - d, d - 1]
        inc[:, s, d] = np.maximum(0.0, raw) if clip_neg_inc else raw
        yprev[:, s, d] = Y[:, s - d, d - 1]
    dx = np.zeros((K, T))
    acc = inc[:, s, 0].copy()
    for d in range(1, d_inc + 1):
        acc += inc[:, s, d]
    n_floor = 0
    if not clip_neg_inc:
        # Net (untruncated) per-lag increments can make the arrival sum negative, which lies outside the NB support
        # (the e-value would be NaN and poison the recursion).  The sensitivity analysis therefore keeps every
        # per-lag revision and floors only the d_inc-lag total at zero.
        n_floor = int((acc < 0).sum())
        acc = np.maximum(acc, 0.0)
    dx[:, s] = acc
    return {"dx": dx, "inc": inc, "yprev": yprev, "d_inc": d_inc, "n_negative_sum_floored": n_floor}


def legacy_moments(Y: np.ndarray, comp: dict, d_inc: int) -> dict:
    """77d7f28 dX / mu_dX / r_dX construction (bit-identical loop)."""
    K, T, D = Y.shape
    pi_hat, mu0, r1 = comp["pi_hat"], comp["mu0"], comp["r_scales"][1]
    d_inc = min(d_inc, D - 1)
    dx = np.zeros((K, T), dtype=np.float64)
    mu_dx = np.ones((K, T), dtype=np.float64)
    r_dx = np.full((K, T), 20.0, dtype=np.float64)
    eff = np.ones((K, T), dtype=np.float64)
    for s in range(d_inc, T):
        tot_y = Y[:, s, 0].copy()
        tot_m = pi_hat[:, s, 0] * mu0[:, s]
        sum_m2 = tot_m ** 2
        for d in range(1, d_inc + 1):
            inc_y = np.maximum(0.0, Y[:, s - d, d] - Y[:, s - d, d - 1])
            p_d = np.maximum(0.0, pi_hat[:, s, d] - pi_hat[:, s, d - 1])
            m_d = p_d * mu0[:, s - d]
            tot_y += inc_y
            tot_m += m_d
            sum_m2 += m_d ** 2
        dx[:, s] = tot_y
        mu_dx[:, s] = np.maximum(tot_m, 0.05)
        eff_mult = np.clip((tot_m ** 2) / np.maximum(sum_m2, 1e-6), 1.0, 4.0)
        eff[:, s] = eff_mult
        r_dx[:, s] = np.minimum(r1[:, s] * (0.65 * eff_mult + 0.35), 120.0)
    return {"dx": dx, "mu": mu_dx, "r": r_dx, "eff_mult": eff}


def delay_arrays(comp: dict, d_inc: int, delay_model: str, delay_mode: str = "estimated") -> tuple[np.ndarray, np.ndarray]:
    """(p, pprev) of shape (K, T, d_inc+1) at reporting time s for reference days s - d."""
    from .nuisance.delay import increments_from_cumulative

    if delay_model == "weekday" and "weekday_delay" in comp:
        p = comp["weekday_delay"]["p"][:, :, : d_inc + 1]
        pprev = comp["weekday_delay"]["pprev"][:, :, : d_inc + 1]
    else:
        p, pprev = increments_from_cumulative(comp["pi_hat"], d_inc)
    if delay_mode == "pi1":
        p = np.zeros_like(p)
        p[:, :, 0] = 1.0
        pprev = np.ones_like(pprev)
        pprev[:, :, 0] = 0.0
    return p, pprev


def _lagged(arr2d: np.ndarray, T: int, d: int) -> np.ndarray:
    """arr2d[:, s - d] for s = 0..T-1 (zeros where s - d < 0)."""
    out = np.zeros_like(arr2d)
    out[:, d:] = arr2d[:, : T - d] if d > 0 else arr2d
    return out


def v2_moments(
    Y: np.ndarray,
    comp: dict,
    d_inc: int = 7,
    kernel: str = "cond_prop",
    c_win: float = 1.0,
    delay_model: str = "weekday",
    delay_mode: str = "estimated",
    clip_neg_inc: bool = True,
    mu_floor: float = 0.05,
    same_lag_window: tuple[int, int] = (49, 15),
    is_weekly: bool = False,
) -> dict:
    """Predictive mean and NB shape of dX for the v2 kernels (see module doc).  Arrays (K, T)."""
    K, T, D = Y.shape
    d_inc = min(d_inc, D - 1)
    arr = arrival_increments(Y, d_inc, clip_neg_inc=clip_neg_inc)
    dx, yprev = arr["dx"], arr["yprev"]
    mu0, r1 = comp["mu0"], comp["r_scales"][1]
    p, pprev = delay_arrays(comp, d_inc, delay_model, delay_mode)
    p = np.maximum(p, 0.0)

    m_unc = np.zeros((K, T))
    sum_m2_unc = np.zeros((K, T))
    m_cond = np.zeros((K, T, d_inc + 1))
    r_cond = np.zeros((K, T, d_inc + 1))
    for d in range(d_inc + 1):
        mu0_ref = _lagged(mu0, T, d)
        md_unc = p[:, :, d] * mu0_ref
        m_unc += md_unc
        sum_m2_unc += md_unc ** 2
        if d == 0:
            m_cond[:, :, 0] = p[:, :, 0] * mu0_ref
            r_cond[:, :, 0] = r1
        else:
            y_prev = yprev[:, :, d]
            post = (r1 + y_prev) / np.maximum(r1 + mu0_ref * pprev[:, :, d], 1e-9)
            m_cond[:, :, d] = post * mu0_ref * p[:, :, d]
            r_cond[:, :, d] = r1 + y_prev
    mu_cond = m_cond.sum(axis=2)
    var_cond = np.sum(m_cond + m_cond ** 2 / np.maximum(r_cond, 1e-9), axis=2)
    excess = np.maximum(var_cond - mu_cond, 1e-12)
    r_eff = np.where(mu_cond > 0, mu_cond ** 2 / excess, 1e6)
    r_eff = np.clip(r_eff, 1e-6, 1e8)

    if delay_mode == "same_lag":
        lo_lag, hi_lag = same_lag_window if not is_weekly else (12, 4)
        mu = np.full((K, T), mu_floor)
        for s in range(T):
            lo, hi = max(0, s - lo_lag), max(0, s - hi_lag)
            idx = np.arange(lo, hi)
            if not is_weekly and delay_model == "weekday":
                idx = idx[(idx % 7) == (s % 7)]
            idx = idx[idx >= d_inc]
            if len(idx) >= 2:
                mu[:, s] = dx[:, idx].mean(axis=1)
        mu = np.maximum(mu, mu_floor)
        r = r1.copy()
    elif delay_mode == "lag0_local":
        # Roadmap 3.1 "SB-DEVA-R (same-lag)": the lag-0 count of reference date s (what B7 tests) against the mean
        # of past lag-0 counts over B7's window [s - 49, s - 15) ([s - 12, s - 4) weekly); no delay model.
        lo_lag, hi_lag = (12, 4) if is_weekly else (49, 15)
        dx = np.maximum(Y[:, :, 0], 0.0)
        mu = np.full((K, T), mu_floor)
        for s in range(T):
            lo, hi = max(0, s - lo_lag), max(0, s - hi_lag)
            if hi - lo >= 2:
                mu[:, s] = dx[:, lo:hi].mean(axis=1)
        mu = np.maximum(mu, mu_floor)
        r = r1.copy()
    elif kernel == "uncond_r1":
        mu = np.maximum(m_unc, mu_floor)
        r = r1.copy()
    elif kernel == "legacy_065_035":
        mu = np.maximum(m_unc, mu_floor)
        eff = np.clip((m_unc ** 2) / np.maximum(sum_m2_unc, 1e-6), 1.0, 4.0)
        r = np.minimum(r1 * (0.65 * eff + 0.35), 120.0)
    elif kernel in ("cond_prop", "exact_conv"):
        mu = np.maximum(mu_cond, mu_floor)
        r = 1.0 / (1.0 / r_eff + c_win / r1)
    else:
        raise ValueError(f"unknown kernel {kernel}")
    mu[:, :d_inc] = 1.0
    r = np.where(np.isfinite(r), r, 20.0)
    # The boost (deva.boost) floors the shape at 1.5; use the same law for the e-value so that the boosted
    # constraint is solved for the law actually used (code review F1, gate0/code_review.md).
    r = np.maximum(r, R_FLOOR)
    r[:, :d_inc] = 20.0
    return {"dx": dx, "mu": mu, "r": r, "mu_uncond": m_unc, "mu_cond": mu_cond, "r_eff_cond": r_eff,
            "m_cond": m_cond, "r_cond": r_cond, "p": p, "pprev": pprev}


# ----------------------------------------------------------------------------------------------
# Exact convolution (V2-ExactConv, theory check C11)
# ----------------------------------------------------------------------------------------------
def nb_pgf_fft_pmf(means: np.ndarray, shapes: np.ndarray, n: int, scale: float = 1.0) -> np.ndarray:
    """pmf on {0..n-1} of the sum of independent NB(scale * means[d], shapes[d]) via the PGF on the
    unit circle (exact up to aliasing of mass beyond n, which the caller keeps below 1e-12)."""
    z = np.exp(2j * np.pi * np.arange(n) / n)
    log_g = np.zeros(n, dtype=np.complex128)
    for m, rr in zip(means, shapes):
        if m <= 0:
            continue
        log_g += rr * (np.log(rr) - np.log(rr + scale * m * (1.0 - z)))
    pmf = np.real(np.fft.fft(np.exp(log_g))) / n
    pmf = np.maximum(pmf, 0.0)
    return pmf


def exact_conv_pmf(means: np.ndarray, shapes: np.ndarray, n: int, frailty_shape: float | None = None,
                   n_quad: int = 24) -> np.ndarray:
    """pmf of sum_d NB(delta * m_d, r_d) with delta ~ Gamma(a, 1/a) (a = frailty_shape) mixed by
    generalised Gauss-Laguerre quadrature; delta == 1 when ``frailty_shape`` is None."""
    if frailty_shape is None or not np.isfinite(frailty_shape):
        return nb_pgf_fft_pmf(means, shapes, n)
    from scipy.special import gammaln, roots_genlaguerre

    a = float(frailty_shape)
    x, w = roots_genlaguerre(n_quad, a - 1.0)
    w = w / np.exp(gammaln(a))
    out = np.zeros(n)
    for xj, wj in zip(x, w):
        out += wj * nb_pgf_fft_pmf(means, shapes, n, scale=xj / a)
    return out / max(w.sum(), 1e-300)
