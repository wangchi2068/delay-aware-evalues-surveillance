"""SB-DEVA: conditionally boosted sequential delay-aware e-BH (legacy and v2, roadmap Algorithm 1).

Per reporting time s (Algorithm 1 steps 3-11):
  3-4  closed reporting day (omega_s < omega_closed, F_{s-1}-measurable): skip-step invariance
       E^(lam)_i(s) = E^(lam)_i(s-1), e_rob = 1, no alarm;
  5    arrival sum dX_i(s) over lags 0..d_inc;
  6    predictive mean mu_dX and NB shape (``predictive``);
  7    robust step e-value e_rob = g(dX) / sup_{phi in [phi_L, phi_U]} NB(dX; phi mu, r);
  8    predictable multiplier A_i(s-1) = mean_lam [(1 - lam) + lam min(E^(lam)_i(s-1), C_max)];
  9    E^(lam)_i(s) = e_rob * [(1 - lam) + lam min(E^(lam)_i(s-1), C_max)];
  10   conditional boost b_i(s) (``boost``), 18-step bisection, target A (1 - 1e-8);
  11   e-BH at level alpha on {b_i(s) A_i(s-1) e_rob_i(s)}.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..boost import _boost_core, boost_violation
from ..calendar import closed_days
from ..config import SBDevaConfig
from ..ebh import e_bh, truncation_map
from ..evalues import RHO_GRID, e_plugin, e_robust
from ..nuisance.band import calibrate_ambiguity_band, calibrate_onestep_band, legacy_phi_band
from ..predictive import exact_conv_pmf, legacy_moments, v2_moments


@dataclass
class CalibSpec:
    """Where the band may be calibrated: development reporting days [s_lo, s_hi) and allowed cells."""
    s_lo: int
    s_hi: int
    use_cells: np.ndarray | None = None   # (K, T) bool, e.g. ~truth on the development split


# ----------------------------------------------------------------------------------------------
# Sequential engine (shared by all kernels except exact_conv's e-value/boost evaluation)
# ----------------------------------------------------------------------------------------------
def run_engine(
    dx: np.ndarray,
    mu: np.ndarray,
    r: np.ndarray,
    phi_lo: np.ndarray | None,
    phi_hi: np.ndarray | None,
    *,
    alpha: float = 0.05,
    lambdas=(0.0, 0.70, 0.88),
    cap: float = 5000.0,
    robust: bool = True,
    boosted: bool = True,
    start: int = 35,
    closed: np.ndarray | None = None,
    b_max: float = 80.0,
    n_bisect: int = 18,
    rho_grid: np.ndarray = RHO_GRID,
    track_boost: bool = True,
    cell_fn=None,
) -> dict:
    """Run the recursion on precomputed predictive arrays (K, T).

    ``cell_fn(i, s, A_prev, y)`` -> (e, b, constraint, status), if given, replaces the NB e-value and
    boost (used by the exact-convolution kernel).
    """
    K, T = dx.shape
    if robust and (phi_lo is None or phi_hi is None):
        raise ValueError("band required for robust SB-DEVA")
    if np.any(dx < 0):
        raise ValueError("negative arrival sum: outside the NB support (floor the sum, see predictive.arrival_increments)")
    alarms = np.zeros((K, T), dtype=bool)
    e_step = np.ones((K, T), dtype=np.float64)
    A_prev_arr = np.ones((K, T), dtype=np.float64)
    boost_arr = np.ones((K, T), dtype=np.float64)
    state_score = np.ones((K, T), dtype=np.float64)
    viol = np.full((K, T), -np.inf) if track_boost else None
    status_counts: dict = {}
    E_lam = np.ones((len(lambdas), K), dtype=np.float64)
    is_closed = np.zeros(T, dtype=bool) if closed is None else np.asarray(closed, dtype=bool)

    for s in range(start, T):
        A_prev = np.mean(
            [(1.0 - lam) + lam * np.minimum(E_lam[li], cap) for li in range(len(lambdas)) for lam in [lambdas[li]]],
            axis=0,
        )
        A_prev_arr[:, s] = A_prev
        if is_closed[s]:
            # Skip-step invariance: no test, state carried over unchanged, no alarm.
            state_score[:, s] = 0.0
            continue

        if cell_fn is not None:
            e_s = np.empty(K)
            b_vec = np.ones(K)
            for i in range(K):
                e_i, b_i, c_i, st = cell_fn(i, s, float(A_prev[i]), float(dx[i, s]))
                e_s[i], b_vec[i] = e_i, (b_i if boosted else 1.0)
                if track_boost and boosted:
                    viol[i, s] = (c_i - A_prev[i]) / A_prev[i]
                    status_counts[st] = status_counts.get(st, 0) + 1
        else:
            if not robust:
                e_s = e_plugin(dx[:, s], mu[:, s], r[:, s], rho_grid=rho_grid)
            else:
                e_s = e_robust(dx[:, s], mu[:, s], np.full(K, phi_lo[s]), np.full(K, phi_hi[s]),
                               np.ones(K), r[:, s], rho_grid=rho_grid)
        e_step[:, s] = e_s

        for li, lam in enumerate(lambdas):
            E_lam[li] = e_s * ((1.0 - lam) + lam * np.minimum(E_lam[li], cap))

        if cell_fn is None:
            if boosted:
                rat = (float(phi_lo[s]), float(phi_hi[s])) if robust else None
                b_vec = np.empty(K, dtype=np.float64)
                for i in range(K):
                    res = _boost_core(A_prev[i], mu[i, s], r[i, s], K, alpha, rho_grid, rat, b_max, n_bisect)
                    b_vec[i] = res.b
                    if track_boost:
                        Ai = max(float(A_prev[i]), 1e-6)
                        viol[i, s] = (res.constraint - Ai) / Ai
                        status_counts[res.status] = status_counts.get(res.status, 0) + 1
            else:
                b_vec = np.ones(K, dtype=np.float64)

        boost_arr[:, s] = b_vec
        E_final = b_vec * A_prev * e_s
        state_score[:, s] = E_final
        rej, _ = e_bh(E_final, alpha=alpha)
        alarms[:, s] = rej

    out = {"alarms": alarms, "state_score": state_score, "e_step": e_step, "A_prev": A_prev_arr,
           "boost_factors": boost_arr, "closed": is_closed}
    if track_boost:
        finite = viol[np.isfinite(viol)]
        out["boost_violation"] = {
            "max_rel_violation": float(finite.max()) if finite.size else None,
            "n_cells": int(finite.size),
            "n_positive": int(np.sum(finite > 0)),
            "status_counts": status_counts,
        }
        out["boost_rel_violation"] = viol
    return out


# ----------------------------------------------------------------------------------------------
# Legacy (77d7f28) interface
# ----------------------------------------------------------------------------------------------
def run_sb_deva(
    Y: np.ndarray,
    comp: dict,
    band: tuple[np.ndarray, np.ndarray] | None = None,
    robust: bool = True,
    boosted: bool = True,
    alpha: float = 0.05,
    lambdas: tuple[float, ...] = (0.0, 0.70, 0.88),
    cap: float = 5000.0,
    d_inc: int = 7,
    is_weekly: bool = False,
    fast_boost_cache: bool = False,
    rho_grid: np.ndarray = RHO_GRID,
) -> dict:
    """The shipped SB-DEVA-R / SB-DEVA-P / Seq-DEVA (77d7f28 signature and numerics)."""
    del fast_boost_cache  # accepted for backwards compatibility; never used
    K, T, D = Y.shape
    if robust and band is None:
        raise ValueError("band required for robust SB-DEVA-R")
    d_inc = min(d_inc, D - 1)
    mom = legacy_moments(Y, comp, d_inc)
    if robust:
        p_lo_r, p_hi_r = legacy_phi_band(band, d_inc)
        phi_lo, phi_hi = np.full(T, p_lo_r), np.full(T, p_hi_r)
    else:
        phi_lo = phi_hi = None
    out = run_engine(mom["dx"], mom["mu"], mom["r"], phi_lo, phi_hi, alpha=alpha, lambdas=lambdas, cap=cap,
                     robust=robust, boosted=boosted, start=6 if is_weekly else 35, rho_grid=rho_grid,
                     track_boost=False)
    return out


# ----------------------------------------------------------------------------------------------
# Configurable runner (legacy and v2)
# ----------------------------------------------------------------------------------------------
def prepare_inputs(Y: np.ndarray, comp: dict, cfg: SBDevaConfig, calib: CalibSpec, is_weekly: bool = False) -> dict:
    """Predictive arrays, closed days and the phi band for configuration ``cfg`` (all F_{s-1}-measurable;
    the band uses only development days of ``calib``)."""
    K, T, D = Y.shape
    d_inc = min(cfg.d_inc, D - 1)
    if cfg.kernel == "legacy_065_035" and cfg.delay_mode == "estimated" and cfg.delay_model == "legacy":
        mom = legacy_moments(Y, comp, d_inc)
        if not cfg.clip_neg_inc:
            from ..predictive import arrival_increments
            mom["dx"] = arrival_increments(Y, d_inc, clip_neg_inc=False)["dx"]
    else:
        if cfg.delay_model == "weekday" and "weekday_delay" not in comp and not is_weekly:
            from ..nuisance.components import add_weekday_delay_profile
            add_weekday_delay_profile(Y, comp, d_max=d_inc, w_start=cfg.wd_w_start, w_end=cfg.wd_w_end, tau=cfg.wd_tau)
        mom = v2_moments(Y, comp, d_inc=d_inc, kernel=cfg.kernel, c_win=cfg.c_win,
                         delay_model=("legacy" if is_weekly else cfg.delay_model), delay_mode=cfg.delay_mode,
                         clip_neg_inc=cfg.clip_neg_inc, is_weekly=is_weekly)
    dx = mom["dx"]
    if cfg.closed_day_skip and not is_weekly:
        closed, omega = closed_days(dx, cfg.omega_closed, cfg.omega_window)
    else:
        closed, omega = np.zeros(T, dtype=bool), np.ones(T)

    band_info: dict = {"mode": cfg.band_mode}
    if not cfg.robust:
        phi_lo = phi_hi = None
    elif cfg.band_mode == "legacy_pi":
        band = calibrate_ambiguity_band(Y, comp["pi_hat"], dev_end_idx=calib.s_hi,
                                        d_mature=cfg.band_d_mature, min_pooled_obs=cfg.band_min_pooled)
        lo, hi = legacy_phi_band(band, d_inc, cfg.phi_clip)
        phi_lo, phi_hi = np.full(T, lo), np.full(T, hi)
        band_info.update({"phi_lo": lo, "phi_hi": hi})
    else:
        mode = "weekday" if (cfg.band_mode == "onestep_weekday" and not is_weekly) else "global"
        start = cfg.start_weekly if is_weekly else cfg.start_daily
        b = calibrate_onestep_band(dx, mom["mu"], s_lo=max(calib.s_lo, start), s_hi=calib.s_hi,
                                   use_cells=calib.use_cells, open_days=~closed,
                                   q_lo=cfg.band_q[0], q_hi=cfg.band_q[1], mode=mode, clip=cfg.phi_clip,
                                   r_dx=mom["r"], noise_correct=cfg.band_noise_correct)
        phi_lo, phi_hi = b["phi_lo"], b["phi_hi"]
        band_info.update({k: v for k, v in b.items() if k not in ("phi_lo", "phi_hi")})
    return {"mom": mom, "closed": closed, "omega": omega, "phi_lo": phi_lo, "phi_hi": phi_hi, "band": band_info}


def _exact_conv_cell_fn(mom: dict, phi_lo, phi_hi, cfg: SBDevaConfig, K: int, rho_grid=RHO_GRID, n_phi: int = 17,
                        n_quad: int = 8):
    """Cell function for the exact-convolution kernel: e-value and boost from the exact pmf of
    sum_d NB(phi delta m_d, r_d), delta ~ Gamma(r1 / c_win) (baseline-uncertainty frailty)."""
    m_cond, r_cond = mom["m_cond"], mom["r_cond"]
    r1 = mom["r1"]
    alpha = cfg.alpha
    from scipy.stats import nbinom

    def fn(i, s, A, y):
        md, rd = m_cond[i, s], r_cond[i, s]
        mu = max(float(md.sum()), 1e-4)
        a = float(r1[i, s]) / max(cfg.c_win, 1e-9)
        hi = float(phi_hi[s]) if phi_hi is not None else 1.0
        lo = float(phi_lo[s]) if phi_lo is not None else 1.0
        # support: cover the rho_max alternative and the observation
        r_tot = 1.0 / (1.0 / max(mom["r_eff"][i, s], 1e-6) + 1.0 / a)
        q = int(nbinom.isf(1e-13, r_tot, r_tot / (r_tot + rho_grid.max() * hi * mu))) + 2
        n = 1 << int(np.ceil(np.log2(max(64, q, int(y) + 2))))
        alt = np.mean([exact_conv_pmf(rho * md, rd, n, a, n_quad) for rho in rho_grid], axis=0)
        phis = np.linspace(lo, hi, n_phi) if cfg.robust else np.array([1.0])
        nulls = np.vstack([exact_conv_pmf(ph * md, rd, n, a, n_quad) for ph in phis])
        sup_null = np.maximum(nulls.max(axis=0), 1e-300)
        e_y = np.exp(np.clip(np.log(np.maximum(alt, 1e-300)) - np.log(sup_null), -50.0, 500.0))
        e_obs = float(e_y[int(y)]) if int(y) < n else float(e_y[-1])
        tail_bound = np.maximum(0.0, 1.0 - nulls.sum(axis=1)) * (K / alpha)
        target = A * (1.0 - 1e-8)

        def ev(b):
            return float(np.max(nulls @ truncation_map(b * A * e_y, K, alpha) + tail_bound))

        if np.max(tail_bound) > target:
            return e_obs, 1.0, float(np.max(tail_bound)), "tail"
        v1 = ev(1.0)
        if v1 > target:
            return e_obs, 1.0, v1, "b_one"
        vmax = ev(cfg.b_max)
        if vmax <= target:
            return e_obs, cfg.b_max, vmax, "b_max"
        lo_b, hi_b, v_lo = 1.0, cfg.b_max, v1
        for _ in range(cfg.n_bisect):
            mid = 0.5 * (lo_b + hi_b)
            vm = ev(mid)
            if vm <= target:
                lo_b, v_lo = mid, vm
            else:
                hi_b = mid
        return e_obs, lo_b, v_lo, "bisect"

    return fn


def run_sbdeva_config(Y: np.ndarray, comp: dict, cfg: SBDevaConfig, calib: CalibSpec, is_weekly: bool = False,
                      prepared: dict | None = None) -> dict:
    """Run SB-DEVA with configuration ``cfg``.  ``prepared`` (from ``prepare_inputs``) may be reused."""
    K, T, D = Y.shape
    prep = prepared if prepared is not None else prepare_inputs(Y, comp, cfg, calib, is_weekly)
    mom = prep["mom"]
    start = cfg.start_weekly if is_weekly else cfg.start_daily
    cell_fn = None
    if cfg.kernel == "exact_conv":
        mom = dict(mom)
        mom["r1"] = comp["r_scales"][1]
        mom["r_eff"] = mom["r_eff_cond"]
        cell_fn = _exact_conv_cell_fn(mom, prep["phi_lo"], prep["phi_hi"], cfg, K)
    out = run_engine(mom["dx"], mom["mu"], mom["r"], prep["phi_lo"], prep["phi_hi"], alpha=cfg.alpha,
                     lambdas=cfg.lambdas, cap=cfg.cap, robust=cfg.robust, boosted=cfg.boosted, start=start,
                     closed=prep["closed"], b_max=cfg.b_max, n_bisect=cfg.n_bisect, track_boost=cfg.track_boost,
                     cell_fn=cell_fn)
    out.update({"dx": mom["dx"], "mu_dx": mom["mu"], "r_dx": mom["r"], "omega": prep["omega"],
                "band": prep["band"], "phi_lo": prep["phi_lo"], "phi_hi": prep["phi_hi"], "config": cfg.to_dict()})
    return out


def dense_violation_sample(out: dict, K: int, alpha: float, n_cells: int = 200, seed: int = 0,
                           rho_grid: np.ndarray = RHO_GRID) -> dict:
    """Independent dense-grid check (``boost.boost_violation``) on a random sample of boosted cells."""
    rng = np.random.default_rng(seed)
    b, A = out["boost_factors"], out["A_prev"]
    tested = (out["state_score"] > 0) & np.isfinite(out.get("boost_rel_violation", np.zeros_like(b)))
    idx = np.argwhere(tested)
    if len(idx) == 0:
        return {"n": 0, "max_rel_violation": None}
    pick = idx[rng.choice(len(idx), size=min(n_cells, len(idx)), replace=False)]
    vals = []
    for i, s in pick:
        rat = (float(out["phi_lo"][s]), float(out["phi_hi"][s])) if out.get("phi_lo") is not None else None
        vals.append(boost_violation(float(b[i, s]), float(A[i, s]), float(out["mu_dx"][i, s]),
                                    float(out["r_dx"][i, s]), K, alpha, rho_grid, rat))
    return {"n": len(vals), "max_rel_violation": float(np.max(vals))}
