"""Pre-registered evaluation of RC-e-d-BH (renewal-certified restarted e-d-BH; revision r3 method innovation).

Protocol: ``.work/deva-revision/audit/innovation_prereg.md`` (SHA-256 d79383917cbf...).  Stages:

``tune``       tuning block 700000 + 1000 c + rep (c: r2=0, r5=1, r20=2; 60 reps; waves seed + 500000).  Fine
               setting grids of every comparator are scored; RC-e-d-BH itself uses no tuning.
``calibrate``  per cell and comparator, the setting with mean tuning-block FDR_s = 4.00% (monotone envelope,
               log-linear interpolation; grid end-points flagged).  Written before any test replicate is run.
``test``       test block 800000 + 1000 c + rep (200 reps in the three main cells; secondary cells c = 3..10 with
               100 reps).  Every arm runs on the same step e-values and panels.
``audit``      (H1-bar) audit block 860000 + 1000 c + rep (30 reps): K = 16 wave-free panels (r = 2, 5, 20) and
               the semi-synthetic AR(1)-drift / shared-frailty nulls; exact conditional means
               c_i(s) = E[e_i(s) | G_{s-1}] for every null stream-day, drift excess Delta_i(n).
``real``       RKI and SurvStat influenza validation periods: RC-e-d-BH (beta = 0.05, no tuning) vs SB-DEVA-R
               (alpha = 0.05, locked) and the published defaults; per-event detection indicators and per-step
               false-alarm counts for paired resampling; renewal ledger trajectories.
Per-replicate rows are appended to ``results/raw/innovation_rc_<tag>_<stage>.jsonl`` (resumable by key).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from ..baselines.calendar_wrappers import alarms_from_bundle, calendar_components, compute_classical_pvalues_bundle
from ..config import config_from_dict, load_primary_config, weekly_variant
from ..detectors.online import restarted_ed_bh, sr_e_detector
from ..detectors.renewal import budget_threshold, drift_excess, rc_ed_bh, renewal_cap, time_averaged_fdp
from ..detectors.sb_deva import CalibSpec, run_sbdeva_config
from ..evalues import RHO_GRID, e_robust
from ..nuisance.components import estimate_causal_components
from ..paths import RESULTS_DIR, results_path
from ..predictive import exact_conv_pmf
from ..simulation.dgp import DOW_TRUE, EVAL_START, delay_profile, generate_triangle
from ..utils.jsonio import clean, dump_json
from ..utils.parallel import _init_worker, read_jsonl
from ..utils.provenance import provenance, require_clean_tree

TUNE_BASE, TEST_BASE, AUDIT_BASE = 700000, 800000, 860000
T_SIM, D_SIM = 420, 41
BETA_RC = 0.05            # a-priori level (prereg sec. 2): beta = alpha
ALPHA_SB = 0.05           # SB-DEVA-R at its theorem level (locked configuration)
BETA_DEFAULT = 0.01       # manuscript default of restarted e-d-BH
SR_ARL_DEFAULT = 20.0     # manuscript default SR threshold c = 2 K ARL
TARGET_FDR = 0.04         # alpha K0 / K
DC_BUDGET = 5.0           # DC-e-d-BH: Prop R2 budget, null false alarms per panel-year

MAIN_CELLS = (("r2_k0_80", {"kind": "mixed", "r": 2.0, "k0": 0.80}),
              ("r5_k0_80", {"kind": "mixed", "r": 5.0, "k0": 0.80}),
              ("r20_k0_80", {"kind": "mixed", "r": 20.0, "k0": 0.80}))
SECONDARY_CELLS = (("r1_k0_80", {"kind": "mixed", "r": 1.0, "k0": 0.80}),
                   ("r5_k0_50", {"kind": "mixed", "r": 5.0, "k0": 0.50}),
                   ("r5_k0_95", {"kind": "mixed", "r": 5.0, "k0": 0.95}),
                   ("S10_closure_r5_k0_80", {"kind": "mixed", "r": 5.0, "k0": 0.80, "closed": (6, 0)}),
                   ("ar1_drift_K16", {"kind": "semisyn", "mode": "ar1_drift", "K": 16, "r": 5.0}),
                   ("ar1_drift_K50", {"kind": "semisyn", "mode": "ar1_drift", "K": 50, "r": 5.0}),
                   ("shared_frailty_K16", {"kind": "semisyn", "mode": "shared_frailty", "K": 16, "r": 5.0}),
                   ("shared_frailty_K50", {"kind": "semisyn", "mode": "shared_frailty", "K": 50, "r": 5.0}))
TEST_CELL_INDEX = {name: c for c, (name, _) in enumerate(MAIN_CELLS + SECONDARY_CELLS)}
AUDIT_CELLS = (("audit_r2", {"mode": "nowave", "r": 2.0}), ("audit_r5", {"mode": "nowave", "r": 5.0}),
               ("audit_r20", {"mode": "nowave", "r": 20.0}), ("audit_ar1_drift", {"mode": "ar1_drift", "r": 5.0}),
               ("audit_shared_frailty", {"mode": "shared_frailty", "r": 5.0}),
               ("audit_ar1_drift_k50_r1", {"mode": "ar1_drift", "r": 1.0, "K": 50}),
               ("audit_ar1_drift_k50_r1_clip05", {"mode": "ar1_drift", "r": 1.0, "K": 50, "r1_clip": (0.5, 250.0)}))
AUDIT_K = 16

SB_ALPHA_GRID = (0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40)
BETA_FINE = tuple(float(x) for x in np.geomspace(1e-3, 1.0, 37))
ARL_FINE = tuple(float(x) for x in np.geomspace(0.05, 400.0, 37))
P_FINE = tuple(float(x) for x in np.geomspace(1e-7, 0.5, 36))
B5_FINE = tuple(float(x) for x in np.geomspace(1e-5, 0.5, 36))
CLASSICAL = (("B4_cal", "B4_farrington", P_FINE), ("B5_cal", "B5_nbexc", B5_FINE), ("B8_cal", "B8_bayes_nowcast", P_FINE))
CALIBRATED = ("SB", "edbh", "SR", "B4_cal", "B5_cal", "B8_cal")
DECREASING = ("SR",)      # SR: a larger ARL (threshold) is more conservative; all other settings are levels
SEED_FORMULA = ("tuning 700000+1000c+rep, test 800000+1000c+rep, audit 860000+1000c+rep; wave streams seed+500000; "
                "test c: " + ", ".join(f"{n}={c}" for n, c in TEST_CELL_INDEX.items()) +
                "; tuning c: r2=0, r5=1, r20=2; audit c: " + ", ".join(f"{n}={c}" for c, (n, _) in enumerate(AUDIT_CELLS)))


# ----------------------------------------------------------------------------------------------
# panels
# ----------------------------------------------------------------------------------------------
def gen_mixed(seed: int, K: int, k_null: int, r_true: float, closed_wd=None):
    from .factorial_frontier import _gen_mixed_panel
    return _gen_mixed_panel(seed, K, k_null, r_true, closed_wd=closed_wd, T=T_SIM)


def gen_semisyn_null_truth(rng: np.random.Generator, K: int, T: int, D: int, r_true: float, mode: str):
    """Replica of ``conditional_audit._gen_semisyn_null`` (identical random stream, identical Y) that also returns
    the latent mean of the final count (drift / shared frailty included) and the cumulative delay distribution
    (K, T, D), so that exact conditional means can be computed (tested against the original)."""
    levels = np.exp(rng.uniform(np.log(3.0), np.log(150.0), size=K))
    ts = np.arange(T, dtype=np.float64)
    phase = rng.uniform(0, 2 * np.pi)
    season = 1.0 + 0.25 * np.sin(2.0 * np.pi * ts / 365.0 + phase)
    mu = levels[:, None] * season[None, :] * DOW_TRUE[None, np.arange(T) % 7]
    if mode == "ar1_drift":
        z = np.zeros((K, T), dtype=np.float64)
        rho, sig_eps = 0.95, 0.08
        for t in range(1, T):
            z[:, t] = rho * z[:, t - 1] + rng.normal(0.0, sig_eps, size=K)
        mu = mu * np.exp(z - 0.5 * (sig_eps ** 2) / (1.0 - rho ** 2))
    lam = rng.gamma(shape=r_true, scale=mu / r_true)
    mu_eff = mu.copy()
    if mode == "shared_frailty":
        g_shared = rng.gamma(shape=5.0, scale=1.0 / 5.0, size=(1, T))
        lam = lam * g_shared
        mu_eff = mu * g_shared
    final_counts = rng.poisson(lam).astype(np.float64)
    base_pi = delay_profile("ref", D)
    jitter = np.exp(rng.normal(0.0, 0.05, size=(K, 1)))
    Y = np.zeros((K, T, D), dtype=np.float64)
    pi_row = np.maximum.accumulate(np.clip(base_pi[None, :] * jitter, 0.05, 1.0), axis=1)
    for t in range(T):
        probs = np.empty((K, D + 1), dtype=np.float64)
        probs[:, 0] = pi_row[:, 0]
        probs[:, 1:D] = np.maximum(0.0, pi_row[:, 1:] - pi_row[:, :-1])
        probs[:, D] = np.maximum(0.0, 1.0 - pi_row[:, -1])
        probs = probs / probs.sum(axis=1, keepdims=True)
        for i in range(K):
            n_tot = int(final_counts[i, t])
            if n_tot > 0:
                draws = rng.multinomial(n_tot, probs[i])
                Y[i, t, :] = np.cumsum(draws[:D])
    # cumulative reporting probabilities implied by the normalised multinomial
    probs = np.empty((K, D + 1), dtype=np.float64)
    probs[:, 0] = pi_row[:, 0]
    probs[:, 1:D] = np.maximum(0.0, pi_row[:, 1:] - pi_row[:, :-1])
    probs[:, D] = np.maximum(0.0, 1.0 - pi_row[:, -1])
    probs = probs / probs.sum(axis=1, keepdims=True)
    pi_cum = np.cumsum(probs[:, :D], axis=1)
    return Y, mu_eff, np.repeat(pi_cum[:, None, :], T, axis=1)


def exact_cond_mean_e(Y: np.ndarray, mu_true: np.ndarray, pi_cum: np.ndarray, r_true: float, mu_hat: np.ndarray,
                      r_hat: np.ndarray, phi_lo: np.ndarray, phi_hi: np.ndarray, d_inc: int, steps,
                      streams=None, y_mult: float = 1.5) -> np.ndarray:
    """Exact c_i(s) = E[e_i(s) | G_{s-1}] of the robust step e-value under the Gamma-Poisson-thinning DGP, with the
    support truncated at y_mult x (6.5 m + 12 sd).  See ``exact_cond_means`` (this is its ``c`` entry)."""
    return exact_cond_means(Y, mu_true, pi_cum, r_true, mu_hat, r_hat, phi_lo, phi_hi, d_inc, steps, streams,
                            y_mults=(y_mult,))["c"][0]


def exact_cond_means(Y: np.ndarray, mu_true: np.ndarray, pi_cum: np.ndarray, r_true: float, mu_hat: np.ndarray,
                     r_hat: np.ndarray, phi_lo: np.ndarray, phi_hi: np.ndarray, d_inc: int, steps,
                     streams=None, y_mults=(1.5, 3.0), cap: np.ndarray | None = None) -> dict:
    """Exact conditional means of the robust step e-value under the Gamma-Poisson-thinning DGP.

    G_{s-1} = reports up to s-1 plus the latent mean of every reference date.  This is a refinement of the
    observed filtration, while the theorem is stated for G = F; the refinement is admissible here because
    the carried state M^+ is F-measurable, so E[(1+M^+)(c-1)] is the same under both filtrations.  Given the reports Y_{s-d}(d-1), the
    lag-d increment of reference date s-d is NB(mean (r + y) mu p_d / (r + mu P_{d-1}), shape r + y), independent
    over d, so the arrival sum has the exact pmf of a sum of NBs (``exact_conv_pmf``).

    Returns ``c``: list of (K, T) arrays, E[e | G] with the support truncated at y_mult x (6.5 m + 12 sd) for each
    entry of ``y_mults`` (when the working NB shape r_hat exceeds the true one the robust e-value can diverge, and
    the truncated mean then grows with the truncation point -- reporting two truncations exposes this; a larger
    working shape is necessary but not sufficient for divergence, and the implemented e-value clips log e at
    [-50, 500]), and, if ``cap`` (K, T) is given, ``c_capped`` = E[min(e, cap) | G] on the largest support
    (finite; Proposition 4.7).  NaN outside
    ``steps`` x ``streams``."""
    K, T, _ = Y.shape
    outs = [np.full((K, T), np.nan) for _ in y_mults]
    out_cap = np.full((K, T), np.nan) if cap is not None else None
    tail = np.full((K, T), np.nan)
    streams = range(K) if streams is None else streams
    p_inc = np.zeros(pi_cum.shape[:2] + (d_inc + 1,))
    p_inc[:, :, 0] = pi_cum[:, :, 0]
    p_inc[:, :, 1:] = np.maximum(0.0, pi_cum[:, :, 1:d_inc + 1] - pi_cum[:, :, :d_inc])
    p_prev = np.zeros_like(p_inc)
    p_prev[:, :, 1:] = pi_cum[:, :, :d_inc]
    y_big = max(y_mults)
    for s in steps:
        lo, hi = float(phi_lo[s]), float(phi_hi[s])
        for i in streams:
            rd = np.empty(d_inc + 1)
            md = np.empty(d_inc + 1)
            rd[0] = r_true
            md[0] = mu_true[i, s] * p_inc[i, s, 0]
            for d in range(1, d_inc + 1):
                y_p = Y[i, s - d, d - 1]
                rd[d] = r_true + y_p
                m_ref = mu_true[i, s - d]
                md[d] = rd[d] * (m_ref * p_inc[i, s - d, d]) / (r_true + m_ref * p_prev[i, s - d, d])
            m_tot = float(md.sum())
            base = max(160.0, np.ceil(m_tot * 6.5 + 12.0 * np.sqrt(max(m_tot, 1.0) + m_tot ** 2 / r_true)))
            n_big = int(y_big * base)
            pmf = exact_conv_pmf(md, rd, n_big, frailty_shape=None)
            pmf = np.where(pmf > 1e-15, pmf, 0.0)
            ys = np.arange(n_big, dtype=np.float64)
            e_vec = e_robust(ys, np.full(n_big, mu_hat[i, s]), np.full(n_big, lo), np.full(n_big, hi),
                             np.ones(n_big), np.full(n_big, r_hat[i, s]), rho_grid=RHO_GRID)
            for k, ym in enumerate(y_mults):
                n_k = int(ym * base)
                outs[k][i, s] = float(pmf[:n_k] @ e_vec[:n_k])
            tail[i, s] = float(max(0.0, 1.0 - pmf.sum()))
            if cap is not None:
                out_cap[i, s] = float(pmf @ np.minimum(e_vec, cap[i, s]))
    return {"c": outs, "c_capped": out_cap, "y_mults": list(y_mults), "pmf_tail_mass": tail}


# ----------------------------------------------------------------------------------------------
# scoring helpers
# ----------------------------------------------------------------------------------------------
def score_mixed(alm, null_mask, events, truth, es, skip_cal):
    from .factorial_frontier import _score_mixed
    return _score_mixed(alm, null_mask, events, truth, es, T_SIM, skip_cal)


def score_null(alm, es, open_mask, steps_per_year):
    a = np.asarray(alm, dtype=bool)[:, es:T_SIM][:, open_mask[es:T_SIM]]
    any_fa = a.any(axis=0)
    n = a.shape[1]
    return {"fdr_open": float(any_fa.mean()) if n else 0.0, "fwer_open": float(any_fa.mean()) if n else 0.0,
            "eop": float(a.sum() / max(n, 1)), "fa_per_year": float(a.sum() / max(n, 1) * steps_per_year),
            "n_open": int(n)}


def steps_per_year(closed: np.ndarray, lo: int, hi: int, days_per_year: float = 365.25) -> float:
    """Open reporting steps per year, from the share of open steps in a label-free window [lo, hi)."""
    c = np.asarray(closed, dtype=bool)[lo:hi]
    return float(days_per_year * (1.0 - c.mean())) if c.size else float(days_per_year)


def null_ledger_stats(rc: dict, null_mask: np.ndarray, K: int, beta: float) -> dict:
    n = max(rc["n_open"], 1)
    lg = rc["ledger"][null_mask]
    mp = np.nan_to_num(rc["m_prev"][null_mask], nan=0.0)
    return {"ledger_per_step_mean": float(lg.mean() / n), "ledger_identity_maxabs": float(np.max(np.abs(rc["ledger"] - rc["ledger_rhs"]))),
            "max_unrejected_state_over_K_beta": float(mp.max() / (K / beta)) if mp.size else 0.0,
            "m_plus_final_mean": float(rc["m_plus_final"][null_mask].mean())}


def _curve(fn, settings, scorer):
    return [[float(s)] + list(_pick(scorer(fn(s)))) for s in settings]


_CURVE_KEYS = ("fdr_open", "det_14", "eop", "fwer_open", "fdr")


def _pick(sc: dict):
    return [float(sc.get(k, float("nan"))) for k in _CURVE_KEYS]


# ----------------------------------------------------------------------------------------------
# tuning / test replicates (mixed panels)
# ----------------------------------------------------------------------------------------------
def _setup_mixed(task):
    spec = task["spec"]
    K = task.get("K", 50)
    k_null = int(round(K * spec["k0"]))
    cwd = tuple(spec["closed"]) if spec.get("closed") else None
    Y, fc, dates, events, truth, null_mask = gen_mixed(task["seed"], K, k_null, spec["r"], closed_wd=cwd)
    cfg = config_from_dict(task["v2_cfg"])
    comp = estimate_causal_components(Y)
    _, skip_cal = calendar_components(Y, comp, d_inc=cfg.d_inc, is_weekly=False)
    return Y, events, truth, null_mask, cfg, comp, skip_cal, K


def eval_tune_rep(task: dict) -> dict:
    es = EVAL_START
    Y, events, truth, null_mask, cfg, comp, skip_cal, K = _setup_mixed(task)
    sc = lambda alm: score_mixed(alm, null_mask, events, truth, es, skip_cal)  # noqa: E731
    curves = {}
    sb_runs = {}
    for a in SB_ALPHA_GRID:
        sb_runs[a] = run_sbdeva_config(Y, comp, cfg.with_(alpha=a, track_boost=False), CalibSpec(35, es))
    e, skip = sb_runs[ALPHA_SB]["e_step"], sb_runs[ALPHA_SB]["closed"]
    curves["SB"] = [[a] + _pick(sc(sb_runs[a]["alarms"])) for a in SB_ALPHA_GRID]
    curves["edbh"] = _curve(lambda b: restarted_ed_bh(e, beta=b, start_idx=es, skip=skip)["alarms"], BETA_FINE, sc)
    curves["SR"] = _curve(lambda arl: sr_e_detector(e, threshold=2.0 * K * arl, start_idx=es, skip=skip)["alarms"],
                          ARL_FINE, sc)
    comp_cal, skip_c = calendar_components(Y, comp, d_inc=cfg.d_inc, is_weekly=False)
    bun = compute_classical_pvalues_bundle(Y, comp, calendar=True, is_weekly=False, w_agg=7, comp_cal=comp_cal, skip=skip_c)
    for lbl, m, grid in CLASSICAL:
        curves[lbl] = _curve(lambda v, m=m: alarms_from_bundle(bun, m, v, Y), grid, sc)
    return {"key": task["key"], "stage": "tune", "cell": task["cell"], "rep": task["rep"], "seed": task["seed"],
            "curve_keys": list(_CURVE_KEYS), "curves": curves}


def calibrate_from_rows(rows: list, target: float = TARGET_FDR, key: str = "fdr_open") -> dict:
    """Per cell and comparator: setting whose mean tuning FDR equals ``target`` (running-max envelope of the
    mean curve ordered from conservative to liberal settings, log-linear interpolation between the bracketing grid
    points).  ``grid_min_above_target`` = even the most conservative grid setting exceeds the target;
    ``grid_max_below_target`` = even the most liberal one stays below it (grid end-point used)."""
    ki = 1 + list(_CURVE_KEYS).index(key)
    out = {}
    for cell in sorted({r["cell"] for r in rows}):
        sub = [r for r in rows if r["cell"] == cell]
        out[cell] = {"reps": len(sub)}
        for m in sub[0]["curves"]:
            arr = np.array([r["curves"][m] for r in sub], dtype=np.float64)   # reps x settings x (1+keys)
            if m in DECREASING:              # order settings from conservative to liberal
                arr = arr[:, ::-1, :]
            s = arr[0, :, 0]
            f = arr[:, :, ki].mean(axis=0)
            det = arr[:, :, 2].mean(axis=0)
            env = np.maximum.accumulate(f)
            hit = np.flatnonzero(env >= target - 1e-15)
            if hit.size == 0:
                sel, flag = float(s[-1]), "grid_max_below_target"
            elif hit[0] == 0:
                sel, flag = float(s[0]), "grid_min_above_target"
            else:
                j = int(hit[0])
                w = (target - env[j - 1]) / max(env[j] - env[j - 1], 1e-15)
                sel = float(np.exp(np.log(s[j - 1]) + w * (np.log(s[j]) - np.log(s[j - 1]))))
                flag = "interpolated"
            out[cell][m] = {"setting": sel, "flag": flag, "grid": s.tolist(), "mean_fdr": f.tolist(),
                            "mean_det14": det.tolist()}
    return out


def eval_test_rep(task: dict) -> dict:
    es = EVAL_START
    spec = task["spec"]
    if spec["kind"] == "semisyn":
        return _eval_test_semisyn(task)
    Y, events, truth, null_mask, cfg, comp, skip_cal, K = _setup_mixed(task)
    sc = lambda alm: score_mixed(alm, null_mask, events, truth, es, skip_cal)  # noqa: E731
    sb = run_sbdeva_config(Y, comp, cfg.with_(track_boost=False), CalibSpec(35, es))     # alpha = 0.05 locked
    e, skip = sb["e_step"], sb["closed"]
    spy = steps_per_year(skip, 35, es)
    c_dc = budget_threshold(K, spy, DC_BUDGET)
    rc = rc_ed_bh(e, beta=BETA_RC, start_idx=es, skip=skip)
    arms = {
        "RC-e-d-BH": sc(rc["alarms"]),
        "DC-e-d-BH": sc(rc_ed_bh(e, beta=BETA_RC, start_idx=es, skip=skip, c_floor=c_dc)["alarms"]),
        "e-d-BH (beta=0.01)": sc(restarted_ed_bh(e, beta=BETA_DEFAULT, start_idx=es, skip=skip)["alarms"]),
        "SB-DEVA-R (alpha=0.05)": sc(sb["alarms"]),
        "SR (ARL=20)": sc(sr_e_detector(e, threshold=2.0 * K * SR_ARL_DEFAULT, start_idx=es, skip=skip)["alarms"]),
    }
    if task.get("beta_guard") is not None:
        arms["RC-e-d-BH (guard)"] = sc(rc_ed_bh(e, beta=float(task["beta_guard"]), start_idx=es, skip=skip)["alarms"])
    out = {"key": task["key"], "stage": "test", "cell": task["cell"], "rep": task["rep"], "seed": task["seed"],
           "K": K, "k_null": int(null_mask.sum()), "dc_floor": c_dc, "steps_per_year": spy,
           "ledger": null_ledger_stats(rc, null_mask, K, BETA_RC), "arms": arms}
    cal = task.get("calibration")
    if cal:
        cc = cal[task["cell"]]
        a_star = cc["SB"]["setting"]
        arms["SB-DEVA-R (alpha*)"] = sc(run_sbdeva_config(Y, comp, cfg.with_(alpha=a_star, track_boost=False),
                                                          CalibSpec(35, es))["alarms"])
        arms["e-d-BH (beta*)"] = sc(restarted_ed_bh(e, beta=cc["edbh"]["setting"], start_idx=es, skip=skip)["alarms"])
        arms["SR (ARL*)"] = sc(sr_e_detector(e, threshold=2.0 * K * cc["SR"]["setting"], start_idx=es, skip=skip)["alarms"])
        comp_cal, skip_c = calendar_components(Y, comp, d_inc=cfg.d_inc, is_weekly=False)
        bun = compute_classical_pvalues_bundle(Y, comp, calendar=True, is_weekly=False, w_agg=7, comp_cal=comp_cal,
                                               skip=skip_c)
        for lbl, m, _ in CLASSICAL:
            arms[f"{lbl} (cal*)"] = sc(alarms_from_bundle(bun, m, cc[lbl]["setting"], Y))
        out["settings_star"] = {m: cc[m]["setting"] for m in CALIBRATED}
        # descriptive frontier of restarted e-d-BH on the test panels (figure only; nothing is selected here)
        out["edbh_curve"] = _curve(lambda b: restarted_ed_bh(e, beta=b, start_idx=es, skip=skip)["alarms"], BETA_FINE, sc)
    if task.get("audit_null_streams") and not spec.get("closed"):
        # exploratory: exact drift excess of the null streams of a mixed panel under RC-e-d-BH
        out["drift"] = _mixed_null_drift(task, Y, sb, rc, null_mask, es)
    if "drift" in out:
        # oracle in-sample guard: lower the level by the capped excess and re-run the same recursion
        a_guard = max(0.0, float(out["drift"]["excess_per_step_capped"]))
        beta_guard = BETA_RC / (1.0 + a_guard)
        rc_guard = rc_ed_bh(e, beta=beta_guard, start_idx=es, skip=skip)
        arms["RC-guard"] = sc(rc_guard["alarms"])
        out["beta_guard"] = beta_guard
    return out


def _mixed_null_drift(task, Y, sb, rc, null_mask, es):
    spec = task["spec"]
    K = Y.shape[0]
    rng_null = np.random.default_rng(task["seed"])
    Y0, _, _, _, _, tr = generate_triangle(rng_null, K=K, T=T_SIM, D=D_SIM, r_true=spec["r"], n_waves=0,
                                           delay_kind="ref", closed_weekdays=None, return_truth=True)
    k_null = int(null_mask.sum())
    assert np.array_equal(Y0[:k_null], Y[:k_null])
    steps = [s for s in range(es, T_SIM) if rc["open"][s]]
    cap = renewal_cap(rc["m_prev"], K, BETA_RC)
    cm = exact_cond_means(Y, tr["mu_nowave"], tr["pi_true"], spec["r"], sb["mu_dx"], sb["r_dx"], sb["phi_lo"],
                          sb["phi_hi"], 7, steps, streams=range(k_null), cap=cap)
    n = rc["n_open"]
    out = {}
    for lbl, c in (("", cm["c"][0]), ("_ytrunc3", cm["c"][1]), ("_capped", cm["c_capped"])):
        A = drift_excess(rc["m_prev"][:k_null], c[:k_null], rc["open"])
        cc = c[:k_null][:, rc["open"]]
        out.update({f"excess_per_step{lbl}": float(A.mean() / n), f"unweighted_mean_c_minus_1{lbl}": float(np.nanmean(cc - 1.0)),
                    f"share_c_gt1{lbl}": float(np.nanmean(cc > 1.0)), f"c_q95{lbl}": float(np.nanquantile(cc, 0.95))})
    return out


def _eval_test_semisyn(task: dict) -> dict:
    es = EVAL_START
    spec = task["spec"]
    K = spec["K"]
    cfg = config_from_dict(task["v2_cfg"])
    Y, _, _ = gen_semisyn_null_truth(np.random.default_rng(task["seed"]), K, T_SIM, D_SIM, spec["r"], spec["mode"])
    comp = estimate_causal_components(Y)
    sb = run_sbdeva_config(Y, comp, cfg.with_(track_boost=False), CalibSpec(35, es))
    e, skip = sb["e_step"], sb["closed"]
    _, skip_cal = calendar_components(Y, comp, d_inc=cfg.d_inc, is_weekly=False)
    open_mask = ~np.asarray(skip_cal, dtype=bool)
    spy = steps_per_year(skip, 35, es)
    c_dc = budget_threshold(K, spy, DC_BUDGET)
    rc = rc_ed_bh(e, beta=BETA_RC, start_idx=es, skip=skip)
    sn = lambda alm: score_null(alm, es, open_mask, spy)  # noqa: E731
    arms = {
        "RC-e-d-BH": sn(rc["alarms"]),
        "DC-e-d-BH": sn(rc_ed_bh(e, beta=BETA_RC, start_idx=es, skip=skip, c_floor=c_dc)["alarms"]),
        "e-d-BH (beta=0.01)": sn(restarted_ed_bh(e, beta=BETA_DEFAULT, start_idx=es, skip=skip)["alarms"]),
        "SB-DEVA-R (alpha=0.05)": sn(sb["alarms"]),
        "SR (ARL=20)": sn(sr_e_detector(e, threshold=2.0 * K * SR_ARL_DEFAULT, start_idx=es, skip=skip)["alarms"]),
    }
    nm = np.ones(K, dtype=bool)
    return {"key": task["key"], "stage": "test", "cell": task["cell"], "rep": task["rep"], "seed": task["seed"],
            "K": K, "k_null": K, "dc_floor": c_dc, "steps_per_year": spy,
            "ledger": null_ledger_stats(rc, nm, K, BETA_RC), "arms": arms}


# ----------------------------------------------------------------------------------------------
# (H1-bar) audit
# ----------------------------------------------------------------------------------------------
def eval_audit_rep(task: dict) -> dict:
    from .ablation_reset_boost import front_end
    es = EVAL_START
    spec = task["spec"]
    K = int(spec.get("K", AUDIT_K))
    cfg = config_from_dict(task["v2_cfg"])
    rng = np.random.default_rng(task["seed"])
    if spec["mode"] == "nowave":
        Y, _, _, _, _, tr = generate_triangle(rng, K=K, T=T_SIM, D=D_SIM, r_true=spec["r"], n_waves=0,
                                              delay_kind="ref", return_truth=True)
        mu_true, pi_cum = tr["mu_nowave"], tr["pi_true"]
    else:
        Y, mu_true, pi_cum = gen_semisyn_null_truth(rng, K, T_SIM, D_SIM, spec["r"], spec["mode"])
    comp = estimate_causal_components(Y, r1_clip=tuple(spec.get("r1_clip", (2.0, 250.0))))
    fe = front_end(Y, comp, cfg, CalibSpec(35, es))
    rc = rc_ed_bh(fe["e"], beta=BETA_RC, start_idx=es, skip=fe["closed"])
    steps = [s for s in range(es, T_SIM) if rc["open"][s]]
    t0 = time.perf_counter()
    cap = renewal_cap(rc["m_prev"], K, BETA_RC)
    cm = exact_cond_means(Y, mu_true, pi_cum, spec["r"], fe["mu"], fe["r"], fe["phi_lo"], fe["phi_hi"], cfg.d_inc,
                          steps, cap=cap)
    n = rc["n_open"]
    fdr = time_averaged_fdp(rc["alarms"], np.ones(K, dtype=bool), rc["open"])
    e_edbh01 = restarted_ed_bh(fe["e"], beta=BETA_DEFAULT, start_idx=es, skip=fe["closed"])["alarms"]
    row = {"key": task["key"], "stage": "audit", "cell": task["cell"], "rep": task["rep"], "seed": task["seed"],
           "K": K, "r_true": spec["r"], "mode": spec["mode"],
           "n_open": n, "y_mults": cm["y_mults"],
           "pmf_tail_mass_max": float(np.nanmax(cm["pmf_tail_mass"][:, rc["open"]]))}
    # "" = pre-registered Delta (E[e|G], support truncated at 1.5 x); "_ytrunc3" = same at 3 x (truncation check);
    # "_capped" = Prop R1' capped ledger E[min(e, K/(beta(1+M+)))|G] (revision of the audit rule, see report)
    for lbl, c in (("", cm["c"][0]), ("_ytrunc3", cm["c"][1]), ("_capped", cm["c_capped"])):
        A = drift_excess(rc["m_prev"], c, rc["open"])
        cc = c[:, rc["open"]]
        row.update({f"excess_per_step{lbl}": float(A.mean() / n), f"excess_per_step_by_stream{lbl}": (A / n).tolist(),
                    f"unweighted_mean_c_minus_1{lbl}": float(np.nanmean(cc - 1.0)), f"share_c_gt1{lbl}": float(np.nanmean(cc > 1.0)),
                    f"c_q50{lbl}": float(np.nanquantile(cc, 0.5)), f"c_q95{lbl}": float(np.nanquantile(cc, 0.95)),
                    f"c_max{lbl}": float(np.nanmax(cc)), f"rc_bound_realised{lbl}": float(BETA_RC * (1.0 + A.mean() / n))})
    # oracle in-sample guard: lower the level by the capped excess and re-run the same recursion
    a_guard = max(0.0, float(A.mean() / n))
    beta_guard = BETA_RC / (1.0 + a_guard)
    rc_guard = rc_ed_bh(fe["e"], beta=beta_guard, start_idx=es, skip=fe["closed"])
    row.update({"beta_guard": beta_guard, "rc_guard_fdr": time_averaged_fdp(rc_guard["alarms"], np.ones(K, dtype=bool),
                                                                          rc_guard["open"]),
                "rc_guard_alarms": int(rc_guard["alarms"].sum())})
    for b in (0.05, 0.02, 0.01, 0.005, 0.002, 0.001):
        rcb = rc_ed_bh(fe["e"], beta=b, start_idx=es, skip=fe["closed"])
        row[f"fdr_beta_{b:g}"] = time_averaged_fdp(rcb["alarms"], np.ones(K, dtype=bool), rcb["open"])
        row[f"alarms_beta_{b:g}"] = int(rcb["alarms"].sum())
    # share of stream-days on which the working NB shape is larger than the true one (necessary, not sufficient,
    # for divergence of the untruncated e-value)
    rr = fe["r"][:, rc["open"]]
    row["share_rhat_gt_rtrue"] = float(np.mean(rr > spec["r"]))
    row.update({
            "rc_fdr": fdr,
            "ledger_per_step_mean": float(rc["ledger"].mean() / n),
            "rc_null_alarms": int(rc["alarms"].sum()), "edbh01_fdr": time_averaged_fdp(e_edbh01, np.ones(K, bool), rc["open"]),
            "seconds_exact": time.perf_counter() - t0})
    return row


# ----------------------------------------------------------------------------------------------
# real data
# ----------------------------------------------------------------------------------------------
def run_real() -> dict:
    from .common import load_influenza, load_rki, weekday_index
    from .empirical import QUIET_L, _panel_setup, quiet_steps
    from .factorial_frontier import _summarize_real
    from ..evaluation.metrics import evaluate_detector
    from ..evaluation.surveillance import quiet_cells
    res = {}
    for pname, weekly in (("RKI", False), ("Influenza", True)):
        P = load_rki() if not weekly else load_influenza()
        S = _panel_setup(P, weekly)
        Y, K, T = P["Y"], S["K"], S["T"]
        ds, de, he, oe = P["dev_start"], P["dev_end"], P["ho_end"], P["onset_end"]
        prim = weekly_variant(load_primary_config()) if weekly else load_primary_config()
        calib = CalibSpec(ds, de, use_cells=~S["truth_dev"])
        start = 6 if weekly else 35
        comp = estimate_causal_components(Y, scales=S["scales"], is_weekly=weekly)
        sb = run_sbdeva_config(Y, comp, prim, calib, is_weekly=weekly)
        e, skip = sb["e_step"], sb["closed"]
        wd = weekday_index(P["dates"]) if not weekly else np.zeros(T, dtype=int)
        truth_all = S["truth_dev"] | S["truth_ho"]
        quiet = {L: quiet_cells(truth_all, quiet_steps(L, weekly), de, he) for L in QUIET_L}
        spy = steps_per_year(skip, ds, de, S["days_per_year"])
        c_dc = budget_threshold(K, spy, DC_BUDGET)
        rc = rc_ed_bh(e, beta=BETA_RC, start_idx=start, skip=skip)
        alms = {
            "RC-e-d-BH": rc["alarms"],
            "DC-e-d-BH": rc_ed_bh(e, beta=BETA_RC, start_idx=start, skip=skip, c_floor=c_dc)["alarms"],
            "e-d-BH (beta=0.01)": restarted_ed_bh(e, beta=BETA_DEFAULT, start_idx=start, skip=skip)["alarms"],
            "SB-DEVA-R (alpha=0.05)": sb["alarms"],
            "SR (ARL default)": sr_e_detector(e, threshold=2.0 * K * (52.0 if weekly else 20.0), start_idx=start,
                                              skip=skip)["alarms"],
        }
        h = S["primary_h"]
        pr = {"weekly": weekly, "K": K, "primary_h": h, "dc_floor": c_dc, "steps_per_year": spy, "arms": {},
              "events": None}
        for m, alm in alms.items():
            sm = _summarize_real(alm, S, P, wd, weekly, quiet, truth_all)
            ev = evaluate_detector(alm, S["ev_ho"], S["truth_ho"], de, he, onset_start=de, onset_end=oe,
                                   horizons=S["horizons"], max_horizon=S["max_h"], n_boot=0)
            sm["event_ind"] = [bool(x) for x in ev[f"ind_{h}"]]
            pr["arms"][m] = sm
            if pr["events"] is None:
                pr["events"] = {"onsets": [int(x) for x in ev["ev_onsets"]], "states": [int(x) for x in ev["ev_states"]],
                                "dates": [str(P["dates"][int(x)]) for x in ev["ev_onsets"]]}
        # renewal ledger trajectory (label-free): L_i(n) / n_open along the validation period
        lg_path = np.zeros((K, T))
        removed_cum = np.cumsum(rc["removed"], axis=1)
        n_open_cum = np.cumsum(rc["open"])
        m_plus = np.where(rc["alarms"], 0.0, rc["score"])
        lg_path = m_plus + removed_cum - n_open_cum[None, :]
        pr["ledger"] = {"per_stream_final_per_step": (rc["ledger"] / max(rc["n_open"], 1)).tolist(),
                        "panel_mean_path_ho": (lg_path[:, de:he].mean(axis=0) / np.maximum(n_open_cum[de:he], 1)).tolist(),
                        "identity_maxabs": float(np.max(np.abs(rc["ledger"] - rc["ledger_rhs"])))}
        res[pname] = pr
        print(f"[innovation] real {pname}: " + ", ".join(
            f"{m} det{h}={d['heldout'][f'det_{h}']:.2f} FA/yr={d['fa_per_year']:.1f}" for m, d in pr["arms"].items()),
            flush=True)
    return res


# ----------------------------------------------------------------------------------------------
# drivers
# ----------------------------------------------------------------------------------------------
def _pool(fn, tasks: list, jp, workers: int, label: str) -> list:
    jp.parent.mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in read_jsonl(jp) if "key" in r}
    todo = [t for t in tasks if t["key"] not in done]
    todo.sort(key=lambda t: (t["rep"], t["cell"]))     # interleave cells: a truncated run covers every cell
    print(f"[innovation] {label}: tasks={len(tasks)} done={len(done)} todo={len(todo)} workers={workers}", flush=True)
    if todo:
        w = max(1, min(workers, os.cpu_count() or 1, len(todo)))
        with open(jp, "a", encoding="utf-8") as fh:
            def emit(k, row):
                fh.write(json.dumps(clean(row)) + chr(10))
                fh.flush()
                if (k + 1) % max(1, len(todo) // 20) == 0 or k + 1 == len(todo):
                    print(f"[innovation] {label} {k + 1}/{len(todo)} done ({time.strftime('%H:%M:%S')})", flush=True)
            if w == 1:
                for k, t in enumerate(todo):
                    emit(k, fn(t))
            else:
                ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
                with ctx.Pool(w, initializer=_init_worker) as pool:
                    for k, row in enumerate(pool.imap_unordered(fn, todo)):
                        emit(k, row)
    keys = {t["key"] for t in tasks}
    return [r for r in read_jsonl(jp) if r.get("key") in keys]


def _raw(tag: str, stage: str):
    return RESULTS_DIR / "raw" / f"innovation_rc_{tag}_{stage}.jsonl"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "test", "secondary", "audit", "real"], required=True)
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--drift-reps", type=int, default=30, help="test stage: exploratory exact drift audit on reps < n")
    ap.add_argument("--cell", default="", help="audit stage: run only this cell name")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)
    require_clean_tree(args.allow_dirty)
    t0 = time.perf_counter()
    v2 = load_primary_config().to_dict()
    cmd = (f"python experiment/code/run_innovation_rc.py --stage {args.stage} --workers {args.workers} --tag {args.tag}"
           + (f" --reps {args.reps}" if args.reps is not None else "")
           + (f" --cell {args.cell}" if args.cell else ""))
    meta = lambda extra=None: provenance(cmd, extra={"seed_formula": SEED_FORMULA, "prereg_sha256":  # noqa: E731
                                                     "d79383917cbf45c8df38749ef3f1da3d922a61b79b9e20353e23141e0a632596",
                                                     **(extra or {})})
    out_path = results_path(f"innovation_rc_{args.tag}_{args.stage}.json")
    if args.stage == "tune":
        reps = args.reps or 60
        tasks = [{"key": f"TUNE|{cell}|{rep}", "cell": cell, "rep": rep, "spec": spec, "v2_cfg": v2,
                  "seed": TUNE_BASE + 1000 * c + rep} for c, (cell, spec) in enumerate(MAIN_CELLS) for rep in range(reps)]
        rows = _pool(eval_tune_rep, tasks, _raw(args.tag, "tune"), args.workers, "tune")
        cal = calibrate_from_rows(rows)
        payload = {"meta": meta({"target_fdr_open": TARGET_FDR, "rule": "running-max envelope of the mean tuning "
                                 "FDR_s curve, log-linear interpolation at 4.00%"}), "calibration": cal, "rows": rows}
    elif args.stage in ("test", "secondary"):
        cal_p = results_path(f"innovation_rc_{args.tag}_tune.json")
        cal = json.loads(cal_p.read_text(encoding="utf-8"))["calibration"] if args.stage == "test" else None
        cells = MAIN_CELLS if args.stage == "test" else SECONDARY_CELLS
        reps = args.reps or (200 if args.stage == "test" else 100)
        tasks = [{"key": f"TEST|{cell}|{rep}", "cell": cell, "rep": rep, "spec": spec, "v2_cfg": v2,
                  "seed": TEST_BASE + 1000 * TEST_CELL_INDEX[cell] + rep, "calibration": cal,
                  "audit_null_streams": args.stage == "test" and rep < args.drift_reps}
                 for cell, spec in cells for rep in range(reps)]
        rows = _pool(eval_test_rep, tasks, _raw(args.tag, args.stage), args.workers, args.stage)
        payload = {"meta": meta({"calibration_file": cal_p.name if cal else None}), "n_rows": len(rows),
                   "raw_jsonl": _raw(args.tag, args.stage).name, "rows": rows}
    elif args.stage == "audit":
        reps = args.reps or 30
        tasks = [{"key": f"AUDIT|{cell}|{rep}", "cell": cell, "rep": rep, "spec": spec, "v2_cfg": v2,
                  "seed": AUDIT_BASE + 1000 * c + rep} for c, (cell, spec) in enumerate(AUDIT_CELLS) for rep in range(reps)
                 if not args.cell or cell == args.cell]
        rows = _pool(eval_audit_rep, tasks, _raw(args.tag, "audit"), args.workers, "audit")
        payload = {"meta": meta(), "n_rows": len(rows), "raw_jsonl": _raw(args.tag, "audit").name, "rows": rows}
    else:
        payload = {"meta": meta(), "real": run_real()}
    payload["seconds"] = time.perf_counter() - t0
    dump_json(payload, out_path)
    print(f"Saved {out_path} in {payload['seconds']:.1f}s", flush=True)
    return 0
