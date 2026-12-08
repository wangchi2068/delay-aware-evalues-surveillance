"""Complete ADEMP simulation study (S1-S9) with true-DGP truth, causal S6 band, B4-Agg, and misspecification sweep."""

from __future__ import annotations
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from deva_core import (
    estimate_causal_components,
    calibrate_ambiguity_band,
    run_deva_v1,
    run_deva_v2,
    run_sb_deva,
    nb_pmf,
    _compute_rob_e_vec,
    compute_exact_boost_factor,
    _truncation_map,
    e_bh,
)
from baselines import (
    run_b1_delay_naive,
    run_b3_cusum,
    compute_b4_pvalues,
    compute_b4_agg_pvalues,
    run_b4_farrington,
    compute_b5_boda_pvalues,
    run_b5_boda,
    run_b6_nowcast_cusum,
)
from eval_metrics import evaluate_detector


ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"

BASE_PI = np.array([
    0.281, 0.494, 0.588, 0.653, 0.702, 0.742, 0.774, 0.800,
    0.822, 0.840, 0.855, 0.867, 0.877, 0.885, 0.891, 0.897,
    0.903, 0.908, 0.913, 0.918, 0.922, 0.926, 0.929, 0.932,
    0.935, 0.937, 0.939, 0.941, 0.943, 0.945, 0.947, 0.949,
    0.950, 0.952, 0.953, 0.955, 0.956, 0.957, 0.958, 0.959,
    0.960,
], dtype=np.float64)


def _delay_profile(kind: str, D: int = 41) -> np.ndarray:
    if kind == "none":
        return np.ones(D, dtype=np.float64)
    p = BASE_PI[:D].copy()
    if kind == "fast":
        p = np.power(p, 0.55)
    elif kind == "slow":
        p = np.power(p, 1.85)
    return np.maximum.accumulate(np.clip(p, 0.05, 1.0))


def generate_triangle(
    rng: np.random.Generator,
    K: int = 16,
    T: int = 420,
    D: int = 41,
    level_range: tuple[float, float] = (3.0, 150.0),
    r_true: float = 20.0,
    n_waves: int = 4,
    delay_kind: str = "ref",
    shift_at_60: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list, np.ndarray]:
    """Generate synthetic reporting triangle AND exact true-DGP elevated events & truth mask."""
    levels = np.exp(rng.uniform(np.log(level_range[0]), np.log(level_range[1]), size=K))
    ts = np.arange(T, dtype=np.float64)
    phase = rng.uniform(0, 2 * np.pi)
    season = 1.0 + 0.25 * np.sin(2.0 * np.pi * ts / 365.0 + phase)
    dow_true = np.array([1.15, 1.10, 1.08, 1.05, 1.02, 0.82, 0.78])
    base_mu = levels[:, None] * season[None, :] * dow_true[None, np.arange(T) % 7]
    mu = base_mu.copy()

    wave_mult = np.ones((K, T), dtype=np.float64)
    if n_waves > 0:
        wave_centers = np.linspace(155, T - 45, n_waves) + rng.uniform(-10, 10, size=n_waves)
        for wc in wave_centers:
            is_nat = rng.random() < 0.60
            if is_nat:
                affected = np.ones(K, dtype=bool)
            else:
                affected = rng.random(K) < 0.50
                if not np.any(affected):
                    affected[rng.integers(0, K)] = True
            amp_base = 2.6 * np.exp(rng.normal(0.0, 0.22, size=K))
            sd_w = 20.0
            gauss = np.exp(-0.5 * ((ts - wc) / sd_w) ** 2)
            for i in range(K):
                if affected[i]:
                    m_add = 1.0 + amp_base[i] * gauss
                    mu[i] *= m_add
                    wave_mult[i] *= m_add

    # Exact DGP ground-truth elevated periods (wave multiplier >= 1.5) & events
    true_elev = wave_mult >= 1.5
    true_events = []
    for i in range(K):
        t = 110
        while t < T:
            if true_elev[i, t]:
                onset = t
                while t < T and true_elev[i, t]:
                    t += 1
                end = t
                if end - onset >= 5:
                    true_events.append({"state_idx": i, "onset_idx": int(onset), "end_idx": int(end)})
            else:
                t += 1

    lam = rng.gamma(shape=r_true, scale=mu / r_true)
    final_counts = rng.poisson(lam).astype(np.float64)

    base_pi = _delay_profile(delay_kind, D)
    jitter = np.exp(rng.normal(0.0, 0.05, size=(K, 1)))
    Y = np.zeros((K, T, D), dtype=np.float64)

    for t in range(T):
        pi_t = np.clip(base_pi[None, :] * jitter, 0.02, 1.0)
        if shift_at_60 != 1.0 and t >= int(0.6 * T):
            pi_t = np.clip(pi_t * shift_at_60, 0.02, 1.0)
        pi_t = np.maximum.accumulate(pi_t, axis=1)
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

    dates = np.array([f"day_{t:04d}" for t in range(T)])
    return Y, final_counts, dates, true_events, true_elev


def _eval_one_rep(args):
    scen_cfg, seed, cal_params = args
    rng = np.random.default_rng(seed)
    K, T = scen_cfg["K"], scen_cfg["T"]
    eval_start = 110
    eval_end = T
    onset_end = T - 25

    Y, fc, dates, true_events, true_elev = generate_triangle(
        rng,
        K=K,
        T=T,
        D=41,
        level_range=scen_cfg["levels"],
        r_true=scen_cfg["r"],
        n_waves=scen_cfg["n_waves"],
        delay_kind=scen_cfg["delay"],
        shift_at_60=scen_cfg["shift"],
    )

    scales = (1, 3, 7, 14)
    comp = estimate_causal_components(Y, scales=scales, baseline_mode="deva_unbiased", is_weekly=False)
    # Strictly causal band calibrated ONLY prior to evaluation start (110 < 0.6*T = 252 shift)
    band_end = eval_start
    band = calibrate_ambiguity_band(Y, comp["pi_hat"], dev_end_idx=band_end, d_mature=35, min_pooled_obs=100.0)

    t_sb0 = time.perf_counter()
    sb_r_out = run_sb_deva(Y, comp, band=band, robust=True, boosted=True, alpha=0.05, lambdas=(0.0, 0.70, 0.88), d_inc=7)
    sb_r_sec = time.perf_counter() - t_sb0
    sb_p_out = run_sb_deva(Y, comp, robust=False, boosted=True, alpha=0.05, lambdas=(0.0, 0.70, 0.88), d_inc=7)
    seq_r_out = run_sb_deva(Y, comp, band=band, robust=True, boosted=False, alpha=0.05, lambdas=(0.0, 0.70, 0.88), d_inc=7)
    ms_r_out = run_deva_v2(Y, comp, variant="MS-DEVA-R", scales=scales, alpha=0.05, band=band)

    det_outputs = {
        "SB-DEVA-R": sb_r_out["alarms"],
        "SB-DEVA-P": sb_p_out["alarms"],
        "Seq-DEVA-R": seq_r_out["alarms"],
        "MS-DEVA-R": ms_r_out["alarms"],
        "DEVA-1d-R": run_deva_v1(Y, comp, robust=True, band=band, alpha=0.05, W=9)["alarms"],
        "DEVA-1d-P": run_deva_v1(Y, comp, robust=False, alpha=0.05, W=9)["alarms"],
        "B1_naive": run_b1_delay_naive(Y, comp, alpha=0.05, W=9)["alarms"],
    }

    b4_pv = compute_b4_pvalues(Y, comp, is_weekly=False)
    b4_agg_pv = compute_b4_agg_pvalues(Y, comp, w_agg=7, is_weekly=False)
    b5_pv = compute_b5_boda_pvalues(Y, comp)

    if cal_params is None:
        return {
            "Y": Y,
            "comp": comp,
            "true_events": true_events,
            "true_elev": true_elev,
            "b4_pv": b4_pv,
            "b4_agg_pv": b4_agg_pv,
            "b5_pv": b5_pv,
        }

    det_outputs["B4_farrington"] = run_b4_farrington(b4_pv, alpha=cal_params["b4_alpha"])["alarms"]
    det_outputs["B4_Agg"] = run_b4_farrington(b4_agg_pv, alpha=cal_params["b4_agg_alpha"])["alarms"]
    det_outputs["B3_cusum"] = run_b3_cusum(Y, comp, k_mult=2.0, h_thresh=cal_params["b3_h"])["alarms"]
    det_outputs["B5_bodaDelay"] = run_b5_boda(b5_pv, thresh=cal_params["b5_thr"])["alarms"]
    det_outputs["B6_nowcast_cusum"] = run_b6_nowcast_cusum(Y, comp, h_thresh=cal_params["b6_h"])["alarms"]

    if scen_cfg["n_waves"] == 0:
        res = {}
        n_cells = K * (eval_end - eval_start)
        for nm, alm in det_outputs.items():
            sub_a = alm[:, eval_start:eval_end]
            panel_fwer = float(sub_a.any(axis=0).mean())
            stream_rate = float(sub_a.sum() / n_cells)
            res[nm] = {"alarm_rate": stream_rate, "panel_fwer": panel_fwer, "per_day_fdr": panel_fwer}
        return res

    res = {}
    for nm, alm in det_outputs.items():
        ev = evaluate_detector(
            alm, true_events, true_elev, eval_start, eval_end,
            onset_start=eval_start, onset_end=onset_end,
            horizons=(7, 14, 21), n_boot=0,
        )
        alm_w = alm[:, eval_start:eval_end]
        tru_w = true_elev[:, eval_start:eval_end]
        fp_s = (alm_w & ~tru_w).sum(axis=0)
        r_s = alm_w.sum(axis=0)
        per_day_fdr = float(np.mean(np.where(r_s > 0, fp_s / np.maximum(r_s, 1), 0.0)))
        non_elev_fwer = float((fp_s > 0).mean())
        res[nm] = {
            "det_7": ev["det_7"],
            "det_14": ev["det_14"],
            "det_21": ev["det_21"],
            "fdp": ev["fdp"],
            "far": ev["far_outside"],
            "panel_fwer": non_elev_fwer,
            "per_day_fdr": per_day_fdr,
            "delay": ev["median_delay"],
            "alarms": ev["total_alarms"],
            "n_events": ev["n_events"],
        }
    res["_meta"] = {"sb_deva_r_sec": float(sb_r_sec)}
    return res


def calibrate_scenario(scen_cfg: dict, n_cal: int = 12) -> dict:
    """Calibrate free classical thresholds on a separate calibration set targeting FDP <= 5%."""
    if scen_cfg["n_waves"] == 0:
        return {"b4_alpha": 0.001, "b4_agg_alpha": 0.001, "b3_h": 8.0, "b5_thr": 0.005, "b6_h": 12.0}

    cal_data = [_eval_one_rep((scen_cfg, 90000 + r, None)) for r in range(n_cal)]
    K, T = scen_cfg["K"], scen_cfg["T"]
    eval_start, eval_end, onset_end = 110, T, T - 25

    def pick(grid_vals, fn_maker):
        best_ok = None
        best_fb = None
        for val in grid_vals:
            dets, fdps = [], []
            for d in cal_data:
                alm = fn_maker(d, val)
                out = evaluate_detector(
                    alm, d["true_events"], d["true_elev"], eval_start, eval_end, eval_start, onset_end, n_boot=0
                )
                if out["n_events"] > 0:
                    dets.append(out["det_14"])
                    fdps.append(out["fdp"])
            m_det, m_fdp = float(np.mean(dets)), float(np.mean(fdps))
            cand = (m_det, m_fdp, val)
            if m_fdp <= 0.050:
                if best_ok is None or m_det > best_ok[0]:
                    best_ok = cand
            if best_fb is None or (m_fdp < best_fb[1] - 0.015) or (abs(m_fdp - best_fb[1]) <= 0.015 and m_det > best_fb[0]):
                best_fb = cand
        chosen = best_ok if best_ok is not None else best_fb
        return chosen[2]

    b4_a = pick([1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2.5e-2], lambda d, v: run_b4_farrington(d["b4_pv"], alpha=v)["alarms"])
    b4_agg_a = pick([1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2.5e-2], lambda d, v: run_b4_farrington(d["b4_agg_pv"], alpha=v)["alarms"])
    b3_h = pick([4.0, 6.0, 8.0, 12.0, 16.0], lambda d, v: run_b3_cusum(d["Y"], d["comp"], k_mult=2.0, h_thresh=v)["alarms"])
    b5_t = pick([1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 2.5e-2], lambda d, v: run_b5_boda(d["b5_pv"], thresh=v)["alarms"])
    b6_h = pick([6.0, 10.0, 14.0, 18.0, 24.0], lambda d, v: run_b6_nowcast_cusum(d["Y"], d["comp"], h_thresh=v)["alarms"])
    return {"b4_alpha": b4_a, "b4_agg_alpha": b4_agg_a, "b3_h": b3_h, "b5_thr": b5_t, "b6_h": b6_h}


def run_misspecification_sweep() -> list:
    """Empirical dependent-panel FDR (K=16 shared frailty) vs Prop 4.3 gamma_boost_max * alpha."""
    rng = np.random.default_rng(77777)
    K, alpha = 16, 0.05
    mu_raw, r = 10.0, 12.0
    pi_hat = 0.50
    pi_lo, pi_hi = 0.425, 0.575  # +/-15% band
    b_val = compute_exact_boost_factor(pi_hat * mu_raw, r, K, alpha, pi_band_ratio=(0.85, 1.15))

    y_max = 350
    ys = np.arange(y_max + 1, dtype=np.float64)
    e_grid = _compute_rob_e_vec(
        ys, np.full_like(ys, mu_raw), np.full_like(ys, pi_lo), np.full_like(ys, pi_hi),
        np.full_like(ys, pi_hat), np.full_like(ys, r),
    )
    t_grid = _truncation_map(b_val * e_grid, K, alpha)

    # Sequential SB-DEVA-R template under shared-frailty dependence (d_inc=0, exact NB marginal)
    T_seq, s_eval = 45, 35
    comp_seq = {
        "pi_hat": np.full((K, T_seq, 2), pi_hat, dtype=np.float64),
        "mu0": np.full((K, T_seq), mu_raw, dtype=np.float64),
        "dow": np.ones((K, T_seq, 7), dtype=np.float64),
        "r_scales": {1: np.full((K, T_seq), r, dtype=np.float64)},
    }
    band_seq = (np.full(2, np.log(0.85)), np.full(2, np.log(1.15)))

    ratios = [0.85, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30]
    n_fam = 4000
    n_seq = 400
    rows = []
    for rat in ratios:
        pi_true = rat * pi_hat
        mu_true = pi_true * mu_raw
        p_true = nb_pmf(ys, mu_true, r)
        gamma_unb = float(p_true @ e_grid)
        gamma_boo = float(p_true @ t_grid)

        # True dependent K=16 panel via shared gamma frailty across all K states (exact marginal NB(mu_true, r))
        frailty = rng.gamma(shape=r, scale=mu_true / r, size=(n_fam, 1))
        y_sim = rng.poisson(np.broadcast_to(frailty, (n_fam, K))).astype(np.float64)
        e_sim = _compute_rob_e_vec(
            y_sim.ravel(), np.full(n_fam * K, mu_raw), np.full(n_fam * K, pi_lo), np.full(n_fam * K, pi_hi),
            np.full(n_fam * K, pi_hat), np.full(n_fam * K, r),
        ).reshape(n_fam, K)
        rej_cnt = 0
        for j in range(n_fam):
            mask, _ = e_bh(b_val * e_sim[j], alpha=alpha)
            if mask.any():
                rej_cnt += 1
        emp_fdr = rej_cnt / n_fam

        # Sequential conditional-boosting SB-DEVA-R empirical max marginal FDR under shared frailty
        seq_fdr_t = np.zeros(T_seq - s_eval, dtype=np.float64)
        for _ in range(n_seq):
            fr_s = rng.gamma(shape=r, scale=mu_true / r, size=(1, T_seq))
            y_seq = rng.poisson(np.broadcast_to(fr_s, (K, T_seq))).astype(np.float64)
            Y_seq = np.stack([y_seq, y_seq], axis=2)
            out_s = run_sb_deva(
                Y_seq, comp_seq, band=band_seq, robust=True, boosted=True,
                alpha=alpha, lambdas=(0.0, 0.70, 0.88), d_inc=0,
            )
            seq_fdr_t += out_s["alarms"][:, s_eval:].any(axis=0).astype(np.float64)
        seq_emp_fdr = float(np.max(seq_fdr_t / n_seq))

        rows.append({
            "ratio": rat,
            "pi_true": pi_true,
            "gamma_unboosted": gamma_unb,
            "gamma_boosted": gamma_boo,
            "bound_alpha": min(1.0, gamma_boo * alpha),
            "empirical_fdr": emp_fdr,
            "sequential_fdr": seq_emp_fdr,
        })
    return rows


def run_r_misspec_sensitivity() -> list:
    """Sensitivity of K=16 SB-DEVA-R marginal FDR to dispersion misspecification (r_true != r_model)."""
    rng = np.random.default_rng(88888)
    K, T_seq, s_eval, alpha = 16, 45, 35, 0.05
    mu_raw, pi_hat, r_model = 10.0, 0.50, 12.0
    mu_true = pi_hat * mu_raw
    comp_seq = {
        "pi_hat": np.full((K, T_seq, 2), pi_hat, dtype=np.float64),
        "mu0": np.full((K, T_seq), mu_raw, dtype=np.float64),
        "dow": np.ones((K, T_seq, 7), dtype=np.float64),
        "r_scales": {1: np.full((K, T_seq), r_model, dtype=np.float64)},
    }
    band_seq = (np.full(2, np.log(0.85)), np.full(2, np.log(1.15)))
    n_rep = 400
    rows = []
    for mult in (0.5, 0.75, 1.0, 1.5, 2.0):
        r_true = mult * r_model
        seq_fdr_t = np.zeros(T_seq - s_eval, dtype=np.float64)
        for _ in range(n_rep):
            fr_s = rng.gamma(shape=r_true, scale=mu_true / r_true, size=(1, T_seq))
            y_seq = rng.poisson(np.broadcast_to(fr_s, (K, T_seq))).astype(np.float64)
            Y_seq = np.stack([y_seq, y_seq], axis=2)
            out_s = run_sb_deva(
                Y_seq, comp_seq, band=band_seq, robust=True, boosted=True,
                alpha=alpha, lambdas=(0.0, 0.70, 0.88), d_inc=0,
            )
            seq_fdr_t += out_s["alarms"][:, s_eval:].any(axis=0).astype(np.float64)
        rows.append({
            "r_mult": mult,
            "r_true": r_true,
            "r_model": r_model,
            "seq_max_fdr": float(np.max(seq_fdr_t / n_rep)),
            "seq_mean_fdr": float(np.mean(seq_fdr_t / n_rep)),
        })
    return rows


SCENARIOS = {
    "S1": {"desc": "No outbreaks (global null)", "K": 16, "T": 420, "levels": (3.0, 150.0), "r": 20.0, "n_waves": 0, "delay": "ref", "shift": 1.0, "reps": 60},
    "S2": {"desc": "Reference (empirical RKI delay)", "K": 16, "T": 420, "levels": (3.0, 150.0), "r": 20.0, "n_waves": 4, "delay": "ref", "shift": 1.0, "reps": 60},
    "S3": {"desc": "Fast reporting (~50% d0)", "K": 16, "T": 420, "levels": (3.0, 150.0), "r": 20.0, "n_waves": 4, "delay": "fast", "shift": 1.0, "reps": 40},
    "S4": {"desc": "Slow reporting (~10% d0)", "K": 16, "T": 420, "levels": (3.0, 150.0), "r": 20.0, "n_waves": 4, "delay": "slow", "shift": 1.0, "reps": 40},
    "S5": {"desc": "No reporting delay (pi=1)", "K": 16, "T": 420, "levels": (3.0, 150.0), "r": 20.0, "n_waves": 4, "delay": "none", "shift": 1.0, "reps": 40},
    "S6": {"desc": "+20% reporting shift at 60%", "K": 16, "T": 420, "levels": (3.0, 150.0), "r": 20.0, "n_waves": 4, "delay": "ref", "shift": 1.2, "reps": 40},
    "S7": {"desc": "50-stream panel", "K": 50, "T": 420, "levels": (3.0, 150.0), "r": 20.0, "n_waves": 4, "delay": "ref", "shift": 1.0, "reps": 30},
    "S8": {"desc": "Small counts (2-20/day)", "K": 16, "T": 420, "levels": (2.0, 20.0), "r": 20.0, "n_waves": 4, "delay": "ref", "shift": 1.0, "reps": 60},
    "S9": {"desc": "Strong overdispersion (r=2)", "K": 16, "T": 420, "levels": (3.0, 150.0), "r": 2.0, "n_waves": 4, "delay": "ref", "shift": 1.0, "reps": 40},
}


def run_all_simulations():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(6, (os.cpu_count() or 4) - 1))
    summary = {}
    t_all = time.perf_counter()

    with Pool(processes=n_workers) as pool:
        for sname, cfg in SCENARIOS.items():
            t0 = time.perf_counter()
            cal = calibrate_scenario(cfg, n_cal=12)
            tasks = [(cfg, 1000 * (list(SCENARIOS).index(sname) + 1) + r, cal) for r in range(cfg["reps"])]
            rep_outs = pool.map(_eval_one_rep, tasks)

            methods = [k for k in rep_outs[0].keys() if k != "_meta"]
            scen_sum = {"desc": cfg["desc"], "reps": cfg["reps"], "calibrated": cal, "methods": {}}
            if "_meta" in rep_outs[0]:
                scen_sum["sb_deva_r_sec_per_rep"] = float(np.mean([x["_meta"]["sb_deva_r_sec"] for x in rep_outs]))
            for nm in methods:
                if cfg["n_waves"] == 0:
                    vals = [x[nm]["alarm_rate"] for x in rep_outs]
                    fwers = [x[nm]["panel_fwer"] for x in rep_outs]
                    fdrs = [x[nm]["per_day_fdr"] for x in rep_outs]
                    scen_sum["methods"][nm] = {
                        "alarm_rate": float(np.mean(vals)),
                        "panel_fwer": float(np.mean(fwers)),
                        "panel_fwer_se": float(np.std(fwers, ddof=1) / np.sqrt(len(fwers))),
                        "per_day_fdr": float(np.mean(fdrs)),
                        "per_day_fdr_se": float(np.std(fdrs, ddof=1) / np.sqrt(len(fdrs))),
                    }
                else:
                    d7 = [x[nm]["det_7"] for x in rep_outs if x[nm]["n_events"] > 0]
                    d14 = [x[nm]["det_14"] for x in rep_outs if x[nm]["n_events"] > 0]
                    d21 = [x[nm]["det_21"] for x in rep_outs if x[nm]["n_events"] > 0]
                    fdp = [x[nm]["fdp"] for x in rep_outs if x[nm]["n_events"] > 0]
                    far = [x[nm]["far"] for x in rep_outs if x[nm]["n_events"] > 0]
                    pfw = [x[nm]["panel_fwer"] for x in rep_outs if x[nm]["n_events"] > 0]
                    pdfdr = [x[nm]["per_day_fdr"] for x in rep_outs if x[nm]["n_events"] > 0]
                    dly = [x[nm]["delay"] for x in rep_outs if x[nm]["delay"] is not None]
                    alm = [x[nm]["alarms"] for x in rep_outs]
                    scen_sum["methods"][nm] = {
                        "det_7": float(np.mean(d7)),
                        "det_14": float(np.mean(d14)),
                        "det_14_se": float(np.std(d14, ddof=1) / np.sqrt(len(d14))),
                        "det_21": float(np.mean(d21)),
                        "fdp": float(np.mean(fdp)),
                        "fdp_se": float(np.std(fdp, ddof=1) / np.sqrt(len(fdp))),
                        "far": float(np.mean(far)),
                        "panel_fwer": float(np.mean(pfw)),
                        "panel_fwer_se": float(np.std(pfw, ddof=1) / np.sqrt(len(pfw))),
                        "per_day_fdr": float(np.mean(pdfdr)),
                        "per_day_fdr_se": float(np.std(pdfdr, ddof=1) / np.sqrt(len(pdfdr))),
                        "median_delay": float(np.median(dly)) if dly else None,
                        "alarms": float(np.mean(alm)),
                    }
            scen_sum["wall_seconds"] = float(time.perf_counter() - t0)
            summary[sname] = scen_sum

            # Also evaluate S1 global null under S2-calibrated outbreak thresholds using common random numbers (seed 1000+r)
            if sname == "S2":
                s1_cal_tasks = [(SCENARIOS["S1"], 1000 + r, cal) for r in range(SCENARIOS["S1"]["reps"])]
                s1_cal_outs = pool.map(_eval_one_rep, s1_cal_tasks)
                s1_cal_sum = {"calibrated": cal, "methods": {}}
                for nm in methods:
                    vals = [x[nm]["alarm_rate"] for x in s1_cal_outs]
                    fwers = [x[nm]["panel_fwer"] for x in s1_cal_outs]
                    s1_cal_sum["methods"][nm] = {
                        "alarm_rate": float(np.mean(vals)),
                        "panel_fwer": float(np.mean(fwers)),
                        "panel_fwer_se": float(np.std(fwers, ddof=1) / np.sqrt(len(fwers))),
                    }
                summary["S1_at_S2_cal"] = s1_cal_sum
            dt = time.perf_counter() - t0
            if cfg["n_waves"] == 0:
                sr, sp, mr, b4 = (scen_sum["methods"][k] for k in ("SB-DEVA-R", "SB-DEVA-P", "MS-DEVA-R", "B4_farrington"))
                print(
                    f"[{sname}] ({dt:.1f}s) Panel FWER -> SB-DEVA-R={sr['panel_fwer']*100:.2f}%, "
                    f"MS-DEVA-R={mr['panel_fwer']*100:.2f}%, SB-DEVA-P={sp['panel_fwer']*100:.2f}%, B4={b4['panel_fwer']*100:.2f}%",
                    flush=True,
                )
            else:
                sr, sp, v1, b4, b4a = (scen_sum["methods"][k] for k in ("SB-DEVA-R", "SB-DEVA-P", "DEVA-1d-P", "B4_farrington", "B4_Agg"))
                print(
                    f"[{sname}] ({dt:.1f}s) SB-DEVA-R={sr['det_14']:.3f}(fdp={sr['fdp']:.3f},far={sr['far']*100:.2f}%) | "
                    f"SB-DEVA-P={sp['det_14']:.3f}({sp['fdp']:.3f}) | "
                    f"B4={b4['det_14']:.3f}({b4['fdp']:.3f}) | B4-Agg={b4a['det_14']:.3f}({b4a['fdp']:.3f})",
                    flush=True,
                )

    summary["R_misspec"] = run_r_misspec_sensitivity()
    with open(RES_DIR / "simulation_s1_s9.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    sweep = run_misspecification_sweep()
    with open(RES_DIR / "misspec_sweep.json", "w", encoding="utf-8") as f:
        json.dump(sweep, f, indent=2)
    print(f"All S1-S9 + misspecification sweep finished in {time.perf_counter() - t_all:.1f}s", flush=True)


def augment_per_day_fdr():
    """Fast 6-worker pass computing exact per-day FDR_s & SEs for S2-S9 reusing calibrated thresholds."""
    p = RES_DIR / "simulation_s1_s9.json"
    sim = json.loads(p.read_text(encoding="utf-8"))
    for k in ("S1", "S1_at_S2_cal"):
        for nm, v in sim[k]["methods"].items():
            v["per_day_fdr"] = v["panel_fwer"]
            v["per_day_fdr_se"] = v["panel_fwer_se"]
    n_workers = max(1, min(6, (os.cpu_count() or 4) - 1))
    t_all = time.perf_counter()
    with Pool(processes=n_workers) as pool:
        for idx, sname in enumerate(list(SCENARIOS.keys())):
            if sname == "S1":
                continue
            cfg = SCENARIOS[sname]
            cal = sim[sname]["calibrated"]
            tasks = [(cfg, 1000 * (idx + 1) + r, cal) for r in range(cfg["reps"])]
            t0 = time.perf_counter()
            rep_outs = pool.map(_eval_one_rep, tasks)
            for nm in [k for k in rep_outs[0].keys() if k != "_meta"]:
                pfw = [x[nm]["panel_fwer"] for x in rep_outs if x[nm]["n_events"] > 0]
                pdfdr = [x[nm]["per_day_fdr"] for x in rep_outs if x[nm]["n_events"] > 0]
                sim[sname]["methods"][nm]["panel_fwer"] = float(np.mean(pfw))
                sim[sname]["methods"][nm]["panel_fwer_se"] = float(np.std(pfw, ddof=1) / np.sqrt(len(pfw)))
                sim[sname]["methods"][nm]["per_day_fdr"] = float(np.mean(pdfdr))
                sim[sname]["methods"][nm]["per_day_fdr_se"] = float(np.std(pdfdr, ddof=1) / np.sqrt(len(pdfdr)))
            sr = sim[sname]["methods"]["SB-DEVA-R"]
            print(
                f"[{sname}] ({time.perf_counter()-t0:.1f}s) per_day_fdr={sr['per_day_fdr']*100:.2f}% "
                f"(se={sr['per_day_fdr_se']*100:.2f}%) | fwer={sr['panel_fwer']*100:.2f}% (se={sr['panel_fwer_se']*100:.2f}%)",
                flush=True,
            )
    p.write_text(json.dumps(sim, indent=2), encoding="utf-8")
    print(f"Augmented per_day_fdr across S1-S9 in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    import sys as _sys
    if "--augment-per-day-fdr" in _sys.argv:
        augment_per_day_fdr()
    else:
        run_all_simulations()
