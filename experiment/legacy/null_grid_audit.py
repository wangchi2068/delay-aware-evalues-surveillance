#!/usr/bin/env python
"""Independent global-null audit of SB-DEVA-R under wave-free panels.

Purpose
-------
Re-run the paper's own pipeline (`run_simulation.generate_triangle`,
`deva_core.estimate_causal_components`, `deva_core.calibrate_ambiguity_band`,
`deva_core.run_sb_deva`) on a wave-free global-null grid with estimated nuisances,
and quantify per-day panel FWER, nuisance error, and oracle-nuisance behaviour.

Nothing in this file modifies shared code; all truth arrays are obtained from a
verbatim copy of `generate_triangle` with `n_waves=0` that additionally returns
the true mean level and the true delay profile.  The copy is asserted to produce
the same triangle as the shipped generator, seed by seed.

Run (from anywhere, isolated interpreter):
    python experiment/legacy/null_grid_audit.py

Outputs: experiment/results/null_grid_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np


from run_simulation import generate_triangle, _delay_profile  # noqa: E402
from deva_core import (  # noqa: E402
    estimate_causal_components,
    calibrate_ambiguity_band,
    run_sb_deva,
    _compute_rob_e_vec,
    _truncation_map,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DEFAULT = ROOT / "results" / "null_grid_audit.json"

EVAL_START = 110
D_INC = 7
ALPHA = 0.05
B_MAX = 80.0
RKI_LO, RKI_HI = 0.842, 1.138
LEVEL_RANGE = (3.0, 150.0)
T_DEFAULT = 420
D_DEFAULT = 41


# --------------------------------------------------------------------------------------
# Truth generator: verbatim copy of run_simulation.generate_triangle with n_waves = 0
# --------------------------------------------------------------------------------------
def generate_triangle_with_truth(
    seed: int,
    K: int = 16,
    T: int = T_DEFAULT,
    D: int = D_DEFAULT,
    level_range: tuple[float, float] = LEVEL_RANGE,
    r_true: float = 20.0,
    delay_kind: str = "ref",
    shift_at_60: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wave-free triangle plus true reporting-reference mean and true delay profile.

    The random call order is identical to `generate_triangle(..., n_waves=0)`, so the
    returned Y is bit-identical to the shipped generator (asserted in the worker).
    `base_mu[i, t]` is E[final count] before gamma frailty; `pi_true[i, t, d]` is the
    true cumulative reporting fraction at delay d for reference day t (after the
    per-state log-normal jitter, [0.02, 1] clipping and cumulative maximum).
    """
    rng = np.random.default_rng(seed)
    levels = np.exp(rng.uniform(np.log(level_range[0]), np.log(level_range[1]), size=K))
    ts = np.arange(T, dtype=np.float64)
    phase = rng.uniform(0, 2 * np.pi)
    season = 1.0 + 0.25 * np.sin(2.0 * np.pi * ts / 365.0 + phase)
    dow_true = np.array([1.15, 1.10, 1.08, 1.05, 1.02, 0.82, 0.78])
    base_mu = levels[:, None] * season[None, :] * dow_true[None, np.arange(T) % 7]
    mu = base_mu.copy()  # n_waves = 0 -> no wave multiplier

    lam = rng.gamma(shape=r_true, scale=mu / r_true)
    final_counts = rng.poisson(lam).astype(np.float64)

    base_pi = _delay_profile(delay_kind, D)
    jitter = np.exp(rng.normal(0.0, 0.05, size=(K, 1)))
    Y = np.zeros((K, T, D), dtype=np.float64)
    pi_true = np.zeros((K, T, D), dtype=np.float64)

    for t in range(T):
        pi_t = np.clip(base_pi[None, :] * jitter, 0.02, 1.0)
        if shift_at_60 != 1.0 and t >= int(0.6 * T):
            pi_t = np.clip(pi_t * shift_at_60, 0.02, 1.0)
        pi_t = np.maximum.accumulate(pi_t, axis=1)
        pi_true[:, t, :] = pi_t
        if delay_kind == "none":
            Y[:, t, :] = final_counts[:, t : t + 1]
            continue
        rem = final_counts[:, t].astype(np.int64)
        cum = np.zeros(K, dtype=np.int64)
        prev_p = np.zeros(K, dtype=np.float64)
        for d in range(D):
            p_cond = (pi_t[:, d] - prev_p) / np.maximum(1.0 - prev_p, 1e-9)
            p_cond = np.clip(p_cond, 0.0, 1.0)
            inc = rng.binomial(rem, p_cond)
            cum += inc
            rem -= inc
            Y[:, t, d] = cum.astype(np.float64)
            prev_p = pi_t[:, d]

    return Y, base_mu, pi_true


def model_dx_moments(comp: dict, K: int, T: int) -> tuple[np.ndarray, np.ndarray]:
    """Replicate the mu_dx / r_dx construction of deva_core.run_sb_deva (d_inc=7)."""
    pi_hat, mu0, r1 = comp["pi_hat"], comp["mu0"], comp["r_scales"][1]
    mu_dx = np.zeros((K, T), dtype=np.float64)
    r_dx = np.full((K, T), 20.0, dtype=np.float64)
    for s in range(D_INC, T):
        tot_m = pi_hat[:, s, 0] * mu0[:, s]
        sum_m2 = tot_m**2
        for d in range(1, D_INC + 1):
            p_d = np.maximum(0.0, pi_hat[:, s, d] - pi_hat[:, s, d - 1])
            m_d = p_d * mu0[:, s - d]
            tot_m = tot_m + m_d
            sum_m2 = sum_m2 + m_d**2
        mu_dx[:, s] = np.maximum(tot_m, 0.05)
        eff_mult = np.clip((tot_m**2) / np.maximum(sum_m2, 1e-6), 1.0, 4.0)
        r_dx[:, s] = np.minimum(r1[:, s] * (0.65 * eff_mult + 0.35), 120.0)
    return mu_dx, r_dx


def true_dx_moments(base_mu: np.ndarray, pi_true: np.ndarray, K: int, T: int):
    """True E[Delta X] and the variance-matched NB shape multiplier.

    For reference day u the increment at delay d has probability q_d = pi[d]-pi[d-1]
    and, conditional on the Poisson-Gamma frailty, is Poisson(q_d * lambda_u) with
    lambda_u ~ Gamma(r, mu_u/r).  Independent frailties across reference days give
    E[dx] = sum_d q_d mu_u and Var(dx) = E[dx] + (1/r) sum_d (q_d mu_u)^2, so the
    variance-matched NB shape of dx is r * eff_true with
    eff_true = (sum_d q_d mu_u)^2 / sum_d (q_d mu_u)^2.
    """
    M = base_mu * pi_true[:, :, 0]
    S2 = (base_mu * pi_true[:, :, 0]) ** 2
    for d in range(1, D_INC + 1):
        q = pi_true[:, :, d] - pi_true[:, :, d - 1]
        contrib = base_mu[:, : T - d] * q[:, : T - d]
        M[:, d:] += contrib
        S2[:, d:] += contrib**2
    eff = (M**2) / np.maximum(S2, 1e-12)
    return M, eff


def conditional_e_check(
    rng: np.random.Generator,
    Y: np.ndarray,
    base_mu: np.ndarray,
    pi_true: np.ndarray,
    mu_dx: np.ndarray,
    r_dx: np.ndarray,
    A_prev: np.ndarray,
    boost: np.ndarray,
    p_lo: float,
    p_hi: float,
    r_true: float,
    K: int,
    T: int,
    n_cells: int = 160,
    n_draws: int = 800,
    alpha: float = ALPHA,
) -> dict:
    """Exact-DGP conditional check of E[e | F_{s-1}] and E[T(b A e) | F_{s-1}] / A.

    Given F_{s-1}, for reference day u = s-d the previous cumulative x = Y[i,u,d-1]
    is known, so the posterior frailty is Gamma(r + x, r/mu_u + pi_{d-1}); remaining
    delays arrive as independent Poisson(dq_d * lambda).  d=0 has no past
    observation, so lambda ~ Gamma(r, mu_u/r).  draw dx from that exact predictive
    law, evaluate the shipped robust e-value and truncation map at the model's
    F_{s-1}-measurable parameters.
    """
    s_choices = rng.integers(EVAL_START, T, size=n_cells)
    i_choices = rng.integers(0, K, size=n_cells)
    mean_e, mean_t_ratio, mean_a = [], [], []
    for i, s in zip(i_choices, s_choices):
        tot = np.zeros(n_draws, dtype=np.float64)
        for d in range(D_INC + 1):
            u = s - d
            if u < 0:
                continue
            mu_u = float(base_mu[i, u])
            if d == 0:
                lam = rng.gamma(shape=r_true, scale=mu_u / r_true, size=n_draws)
                tot += rng.poisson(float(pi_true[i, u, 0]) * lam, size=n_draws)
            else:
                x_prev = float(Y[i, u, d - 1])
                q_prev = float(pi_true[i, u, d - 1])
                dq = float(pi_true[i, u, d] - pi_true[i, u, d - 1])
                rate = r_true / max(mu_u, 1e-9) + q_prev
                lam = rng.gamma(shape=r_true + x_prev, scale=1.0 / max(rate, 1e-9), size=n_draws)
                if dq > 0:
                    tot += rng.poisson(dq * lam, size=n_draws)
        e = _compute_rob_e_vec(
            tot,
            np.full(n_draws, mu_dx[i, s]),
            np.full(n_draws, p_lo),
            np.full(n_draws, p_hi),
            np.ones(n_draws),
            np.full(n_draws, r_dx[i, s]),
        )
        a = max(float(A_prev[i, s]), 1e-6)
        t_vals = _truncation_map(np.maximum(boost[i, s] * a * e, 0.0), K, alpha)
        mean_e.append(float(np.mean(e)))
        mean_t_ratio.append(float(np.mean(t_vals)) / a)
        mean_a.append(a)
    me = np.asarray(mean_e)
    mt = np.asarray(mean_t_ratio)
    ma = np.asarray(mean_a)
    top = ma >= np.quantile(ma, 0.9)
    return {
        "n_cells": int(len(me)),
        "n_draws": int(n_draws),
        "mean_e": float(np.mean(me)),
        "median_e": float(np.median(me)),
        "q95_e": float(np.quantile(me, 0.95)),
        "max_e": float(np.max(me)),
        "share_e_gt1": float(np.mean(me > 1.0)),
        "mean_T_ratio": float(np.mean(mt)),
        "median_T_ratio": float(np.median(mt)),
        "q95_T_ratio": float(np.quantile(mt, 0.95)),
        "max_T_ratio": float(np.max(mt)),
        "share_T_gt1": float(np.mean(mt > 1.0 + 1e-6)),
        "mean_T_ratio_top10_A": float(np.mean(mt[top])),
        "mean_T_ratio_bottom90_A": float(np.mean(mt[~top])),
    }


# --------------------------------------------------------------------------------------
# One replication
# --------------------------------------------------------------------------------------
def run_one(task: dict) -> dict:
    t_start = time.perf_counter()
    seed = int(task["seed"])
    K = int(task["K"])
    T = int(task["T"])
    r_true = float(task["r"])
    mode = str(task["mode"])
    run_p = bool(task.get("run_p", True))
    do_cond = bool(task.get("cond", True))
    n_cells = int(task.get("cond_cells", 160))
    n_draws = int(task.get("cond_draws", 800))

    gen_kwargs = dict(
        K=K,
        T=T,
        D=D_DEFAULT,
        level_range=LEVEL_RANGE,
        r_true=r_true,
        n_waves=0,
        delay_kind="ref",
        shift_at_60=1.0,
    )
    Y, _, _, _, _ = generate_triangle(np.random.default_rng(seed), **gen_kwargs)
    truth_kwargs = {k: v for k, v in gen_kwargs.items() if k != "n_waves"}
    Y_chk, base_mu, pi_true = generate_triangle_with_truth(seed, **truth_kwargs)
    if not np.array_equal(Y, Y_chk):
        raise RuntimeError(f"truth-copy generator diverged from shipped generator at seed {seed}")

    comp = estimate_causal_components(
        Y, scales=(1, 3, 7, 14), baseline_mode="deva_unbiased", is_weekly=False
    )
    band = calibrate_ambiguity_band(
        Y, comp["pi_hat"], dev_end_idx=EVAL_START, d_mature=35, min_pooled_obs=100.0
    )

    if mode in ("oracle_all", "oracle_pi"):
        comp["pi_hat"] = pi_true.copy()
        band = (np.zeros(D_DEFAULT), np.zeros(D_DEFAULT))
    if mode in ("oracle_all", "oracle_mur"):
        comp["mu0"] = base_mu.copy()
        comp["r_scales"] = {w: np.full((K, T), r_true, dtype=np.float64) for w in (1, 3, 7, 14)}

    out_r = run_sb_deva(
        Y, comp, band=band, robust=True, boosted=True, alpha=ALPHA,
        lambdas=(0.0, 0.70, 0.88), d_inc=D_INC,
    )
    out_p = None
    if run_p:
        out_p = run_sb_deva(
            Y, comp, band=band, robust=False, boosted=True, alpha=ALPHA,
            lambdas=(0.0, 0.70, 0.88), d_inc=D_INC,
        )

    p_lo = float(np.clip(np.exp(band[0][D_INC]), 0.65, 0.98))
    p_hi = float(np.clip(np.exp(band[1][D_INC]), 1.02, 1.30))

    mu_dx, r_dx = model_dx_moments(comp, K, T)
    true_mean, eff_true = true_dx_moments(base_mu, pi_true, K, T)
    r_var_true = r_true * eff_true

    sl = (slice(None), slice(EVAL_START, T))
    r1 = comp["r_scales"][1][sl]
    phi = mu_dx[sl] / np.maximum(true_mean[sl], 1e-9)
    mu_ratio = comp["mu0"][sl] / np.maximum(base_mu[sl], 1e-9)
    pi_ratio = comp["pi_hat"][:, EVAL_START:, D_INC] / np.maximum(
        pi_true[:, EVAL_START:, D_INC], 1e-9
    )
    rdx = r_dx[sl]
    eff = eff_true[sl]
    rdx_ratio = rdx / np.maximum(r_var_true[sl], 1e-9)
    A_prev = out_r["A_prev"][sl]
    boost = out_r["boost_factors"][sl]

    day_r = out_r["alarms"][:, EVAL_START:T].any(axis=0)
    n_alarm_r = int(out_r["alarms"][:, EVAL_START:T].sum())
    day_p = np.zeros_like(day_r)
    n_alarm_p = 0
    if out_p is not None:
        day_p = out_p["alarms"][:, EVAL_START:T].any(axis=0)
        n_alarm_p = int(out_p["alarms"][:, EVAL_START:T].sum())

    n_eval = T - EVAL_START
    res = {
        "seed": seed,
        "K": K,
        "T": T,
        "r_true": r_true,
        "mode": mode,
        "day_r": day_r.astype(np.int8),
        "day_p": day_p.astype(np.int8),
        "n_alarm_r": n_alarm_r,
        "n_alarm_p": n_alarm_p,
        "n_cells_eval": int(K * n_eval),
        "day_rate_r": float(day_r.mean()),
        "cell_rate_r": float(n_alarm_r / (K * n_eval)),
        "band": {
            "p_lo_used": p_lo,
            "p_hi_used": p_hi,
            "exp_qL_dinc": float(np.exp(band[0][D_INC])),
            "exp_qU_dinc": float(np.exp(band[1][D_INC])),
        },
        "arr": {
            "r1": r1.ravel(),
            "phi": phi.ravel(),
            "mu_ratio": mu_ratio.ravel(),
            "pi_ratio": pi_ratio.ravel(),
            "r_dx": rdx.ravel(),
            "eff_true": eff.ravel(),
            "r_dx_ratio": rdx_ratio.ravel(),
            "A_prev": A_prev.ravel(),
            "boost": boost.ravel(),
        },
        "own_band": {
            "share_below_p_lo": float(np.mean(phi < p_lo)),
            "share_above_p_hi": float(np.mean(phi > p_hi)),
            "share_outside": float(np.mean((phi < p_lo) | (phi > p_hi))),
        },
        "cond": None,
        "seconds": 0.0,
    }
    if do_cond:
        rng_c = np.random.default_rng(seed + 777_777)
        res["cond"] = conditional_e_check(
            rng_c, Y, base_mu, pi_true, mu_dx, r_dx,
            out_r["A_prev"], out_r["boost_factors"], p_lo, p_hi, r_true,
            K, T, n_cells=n_cells, n_draws=n_draws,
        )
    res["seconds"] = float(time.perf_counter() - t_start)
    return res


# --------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------
def _q(arr: np.ndarray, qs) -> dict:
    v = np.quantile(arr, qs)
    return {f"q{int(round(q*100)):02d}": float(x) for q, x in zip(qs, v)}


def aggregate(rows: list[dict], K: int, T: int) -> dict:
    n_eval = T - EVAL_START
    out: dict = {"n_reps": len(rows), "n_days_evaluated": int(n_eval), "n_cells_eval": int(K * n_eval)}

    for key, name in (("day_r", "SB-DEVA-R"), ("day_p", "SB-DEVA-P")):
        day = np.stack([np.asarray(r[key], dtype=np.float64) for r in rows])  # (n, n_eval)
        per_rep = day.mean(axis=1)
        curve = day.mean(axis=0)
        if key == "day_p" and not np.any(day):
            out[name] = None
            continue
        cur5 = np.convolve(curve, np.ones(5) / 5.0, mode="valid")
        entry = {
            "per_day_rate_mean": float(per_rep.mean()),
            "per_day_rate_se": float(per_rep.std(ddof=1) / np.sqrt(len(per_rep))),
            "per_day_rate_median": float(np.median(per_rep)),
            "per_day_rate_q": _q(per_rep, [0.05, 0.25, 0.5, 0.75, 0.95]),
            "per_day_rate_min": float(per_rep.min()),
            "per_day_rate_max": float(per_rep.max()),
            "reps_any_alarm": int(np.sum(per_rep > 0)),
            "share_reps_above_0.05": float(np.mean(per_rep > 0.05)),
            "share_reps_above_0.10": float(np.mean(per_rep > 0.10)),
            "max_over_s": float(curve.max()),
            "argmax_s": int(EVAL_START + int(curve.argmax())),
            "max_over_s_5day_mean": float(cur5.max()),
            "per_day_curve": curve.tolist(),
            "per_day_curve_pointwise_se": (
                day.std(axis=0, ddof=1) / np.sqrt(len(rows))
            ).tolist(),
        }
        if key == "day_r":
            n_alarm = np.array([r["n_alarm_r"] for r in rows], dtype=np.float64)
        else:
            n_alarm = np.array([r["n_alarm_p"] for r in rows], dtype=np.float64)
        cell_rate = n_alarm / (K * n_eval)
        entry["alarm_cell_rate_mean"] = float(cell_rate.mean())
        entry["alarm_cell_rate_se"] = float(cell_rate.std(ddof=1) / np.sqrt(len(rows)))
        out[name] = entry

    pooled = {k: np.concatenate([np.asarray(r["arr"][k]) for r in rows]) for k in rows[0]["arr"]}
    diag = {
        "r1": {
            **_q(pooled["r1"], [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]),
            "mean": float(pooled["r1"].mean()),
            "share_at_lower_clip_2": float(np.mean(pooled["r1"] <= 2.0 + 1e-9)),
            "share_at_upper_clip_250": float(np.mean(pooled["r1"] >= 250.0 - 1e-9)),
            "share_le_3": float(np.mean(pooled["r1"] <= 3.0 + 1e-9)),
            "share_le_6": float(np.mean(pooled["r1"] <= 6.0 + 1e-9)),
        },
        "phi_eff": {
            **_q(pooled["phi"], [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]),
            "mean": float(pooled["phi"].mean()),
            "max": float(pooled["phi"].max()),
            "share_below_0.842": float(np.mean(pooled["phi"] < RKI_LO)),
            "share_above_1.138": float(np.mean(pooled["phi"] > RKI_HI)),
            "share_outside_rki_band": float(np.mean((pooled["phi"] < RKI_LO) | (pooled["phi"] > RKI_HI))),
            "share_above_1.30": float(np.mean(pooled["phi"] > 1.30)),
            "share_above_1.50": float(np.mean(pooled["phi"] > 1.50)),
        },
        "mu0_ratio": {
            **_q(pooled["mu_ratio"], [0.05, 0.25, 0.5, 0.75, 0.95]),
            "mean": float(pooled["mu_ratio"].mean()),
        },
        "pi_ratio_d7": {
            **_q(pooled["pi_ratio"], [0.05, 0.25, 0.5, 0.75, 0.95]),
            "mean": float(pooled["pi_ratio"].mean()),
        },
        "r_dx": {**_q(pooled["r_dx"], [0.05, 0.25, 0.5, 0.75, 0.95]), "mean": float(pooled["r_dx"].mean())},
        "eff_true": {**_q(pooled["eff_true"], [0.05, 0.5, 0.95]), "mean": float(pooled["eff_true"].mean())},
        "r_dx_over_varmatched_true_shape": {
            **_q(pooled["r_dx_ratio"], [0.05, 0.25, 0.5, 0.75, 0.95]),
            "mean": float(pooled["r_dx_ratio"].mean()),
            "share_below_1": float(np.mean(pooled["r_dx_ratio"] < 1.0)),
        },
        "A_prev": {
            **_q(pooled["A_prev"], [0.25, 0.5, 0.75, 0.9, 0.95, 0.99]),
            "mean": float(pooled["A_prev"].mean()),
            "max": float(pooled["A_prev"].max()),
            "share_above_1": float(np.mean(pooled["A_prev"] > 1.0)),
            "share_above_5": float(np.mean(pooled["A_prev"] > 5.0)),
            "share_above_20": float(np.mean(pooled["A_prev"] > 20.0)),
        },
        "boost": {
            **_q(pooled["boost"], [0.05, 0.25, 0.5, 0.75, 0.95]),
            "mean": float(pooled["boost"].mean()),
            "share_at_bmax_80": float(np.mean(pooled["boost"] >= B_MAX - 1e-9)),
            "share_equal_1": float(np.mean(pooled["boost"] <= 1.0 + 1e-12)),
        },
        "own_band": {
            "share_below_p_lo_mean": float(np.mean([r["own_band"]["share_below_p_lo"] for r in rows])),
            "share_above_p_hi_mean": float(np.mean([r["own_band"]["share_above_p_hi"] for r in rows])),
            "share_outside_mean": float(np.mean([r["own_band"]["share_outside"] for r in rows])),
        },
    }
    out["diagnostics"] = diag

    cond_rows = [r["cond"] for r in rows if r.get("cond")]
    if cond_rows:
        out["conditional_check"] = {
            k: {
                "mean": float(np.mean([c[k] for c in cond_rows])),
                "se": float(np.std([c[k] for c in cond_rows], ddof=1) / np.sqrt(len(cond_rows)))
                if len(cond_rows) > 1 else 0.0,
            }
            for k in (
                "mean_e", "median_e", "share_e_gt1", "mean_T_ratio",
                "median_T_ratio", "share_T_gt1", "mean_T_ratio_top10_A",
                "mean_T_ratio_bottom90_A",
            )
        }
        out["conditional_check"]["share_reps_mean_T_ratio_gt1"] = float(
            np.mean([c["mean_T_ratio"] > 1.0 + 1e-6 for c in cond_rows])
        )
        out["conditional_check"]["share_reps_share_T_gt1_above_0.5"] = float(
            np.mean([c["share_T_gt1"] > 0.5 for c in cond_rows])
        )

    out["band_values"] = {
        "p_lo_used_median": float(np.median([r["band"]["p_lo_used"] for r in rows])),
        "p_hi_used_median": float(np.median([r["band"]["p_hi_used"] for r in rows])),
        "p_lo_used_range": [
            float(np.min([r["band"]["p_lo_used"] for r in rows])),
            float(np.max([r["band"]["p_lo_used"] for r in rows])),
        ],
        "p_hi_used_range": [
            float(np.min([r["band"]["p_hi_used"] for r in rows])),
            float(np.max([r["band"]["p_hi_used"] for r in rows])),
        ],
    }
    out["seconds_per_rep_mean"] = float(np.mean([r["seconds"] for r in rows]))
    return out


def _strip_rows(rows: list[dict]) -> list[dict]:
    keep = []
    for r in rows:
        keep.append(
            {
                "seed": r["seed"],
                "r_true": r["r_true"],
                "K": r["K"],
                "mode": r["mode"],
                "day_rate_r": r["day_rate_r"],
                "cell_rate_r": r["cell_rate_r"],
                "n_alarm_r": r["n_alarm_r"],
                "n_alarm_p": r["n_alarm_p"],
                "band": r["band"],
                "own_band": r["own_band"],
                "cond": r["cond"],
                "seconds": r["seconds"],
            }
        )
    return keep


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
MAIN_SETTINGS = [
    {"name": "r20_K16", "r": 20.0, "K": 16, "mode": "estimated", "run_p": True},
    {"name": "r10_K16", "r": 10.0, "K": 16, "mode": "estimated", "run_p": True},
    {"name": "r5_K16", "r": 5.0, "K": 16, "mode": "estimated", "run_p": True},
    {"name": "r2_K16", "r": 2.0, "K": 16, "mode": "estimated", "run_p": True},
    {"name": "r20_K50", "r": 20.0, "K": 50, "mode": "estimated", "run_p": True},
]

ORACLE_SETTINGS = [
    {"name": "r20_K16_oracle_all", "r": 20.0, "K": 16, "mode": "oracle_all", "run_p": False},
    {"name": "r10_K16_oracle_all", "r": 10.0, "K": 16, "mode": "oracle_all", "run_p": False},
    {"name": "r5_K16_oracle_all", "r": 5.0, "K": 16, "mode": "oracle_all", "run_p": False},
    {"name": "r2_K16_oracle_all", "r": 2.0, "K": 16, "mode": "oracle_all", "run_p": False},
    {"name": "r5_K16_oracle_pi", "r": 5.0, "K": 16, "mode": "oracle_pi", "run_p": False},
    {"name": "r2_K16_oracle_pi", "r": 2.0, "K": 16, "mode": "oracle_pi", "run_p": False},
    {"name": "r5_K16_oracle_mur", "r": 5.0, "K": 16, "mode": "oracle_mur", "run_p": False},
    {"name": "r2_K16_oracle_mur", "r": 2.0, "K": 16, "mode": "oracle_mur", "run_p": False},
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--workers", type=int, default=max(1, min(18, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--oracle-reps", type=int, default=30)
    ap.add_argument("--only", default="", help="comma-separated setting names")
    ap.add_argument("--skip-oracle", action="store_true")
    ap.add_argument("--skip-main", action="store_true")
    ap.add_argument("--cond-cells", type=int, default=160)
    ap.add_argument("--cond-draws", type=int, default=800)
    ap.add_argument("--no-cond", action="store_true")
    args = ap.parse_args()

    main_settings = MAIN_SETTINGS
    oracle_settings = ORACLE_SETTINGS
    if args.only:
        names = {x.strip() for x in args.only.split(",") if x.strip()}
        main_settings = [s for s in MAIN_SETTINGS if s["name"] in names]
        oracle_settings = [s for s in ORACLE_SETTINGS if s["name"] in names]

    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, check=False
        ).stdout.strip()
    except Exception:
        git_commit = "unknown"

    payload = {
        "meta": {
            "description": "Wave-free global-null audit of SB-DEVA-R with the paper's own code path",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "command": " ".join([sys.executable, "-I", str(Path(__file__).resolve())] + sys.argv[1:]),
            "git_commit": git_commit,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "seed_range": [1000, 1000 + args.reps - 1],
            "eval_start": EVAL_START,
            "alpha": ALPHA,
            "d_inc": D_INC,
            "K_T": "K in {16,50}; T=420; D=41; n_waves=0; levels=(3,150); delay=ref; shift=1.0",
            "reps_main": args.reps,
            "reps_oracle": args.oracle_reps,
            "cond_cells": args.cond_cells,
            "cond_draws": args.cond_draws,
            "sha256": {
                "null_grid_audit.py": _sha256(Path(__file__).resolve()),
                "run_simulation.py": _sha256(Path(__file__).resolve().parent / "run_simulation.py"),
                "deva_core.py (shim)": _sha256(Path(__file__).resolve().parent / "deva_core.py"),
            },
        },
        "main": {},
        "oracle": {},
    }
    out_path = Path(args.out)

    def run_group(settings, reps, group_key):
        for cfg in settings:
            t0 = time.perf_counter()
            tasks = [
                {
                    "seed": 1000 + i,
                    "K": cfg["K"],
                    "T": T_DEFAULT,
                    "r": cfg["r"],
                    "mode": cfg["mode"],
                    "run_p": cfg.get("run_p", True),
                    "cond": not args.no_cond,
                    "cond_cells": args.cond_cells,
                    "cond_draws": args.cond_draws,
                }
                for i in range(reps)
            ]
            with Pool(processes=args.workers) as pool:
                rows = pool.map(run_one, tasks, chunksize=1)
            agg = aggregate(rows, cfg["K"], T_DEFAULT)
            entry = {"name": cfg["name"], **cfg, "aggregate": agg, "reps": _strip_rows(rows)}
            payload[group_key][cfg["name"]] = entry
            payload["meta"]["wall_seconds_" + cfg["name"]] = float(time.perf_counter() - t0)
            r_m = agg["SB-DEVA-R"]["per_day_rate_mean"]
            r_se = agg["SB-DEVA-R"]["per_day_rate_se"]
            print(
                f"[{cfg['name']}] reps={len(rows)} FWER={100*r_m:.2f}% (SE {100*r_se:.2f}) "
                f"max_s={100*agg['SB-DEVA-R']['max_over_s']:.2f}% "
                f"time={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(_jsonable(payload), indent=1), encoding="utf-8")

    if not args.skip_main:
        run_group(main_settings, args.reps, "main")
    if not args.skip_oracle:
        run_group(oracle_settings, args.oracle_reps, "oracle")

    print(f"Saved {out_path}", flush=True)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


if __name__ == "__main__":
    main()
