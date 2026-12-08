"""Realised Conditional (H1)/(H2) Audit (M2) & Semi-Synthetic / Shared-Frailty Nulls (M3)."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from ..baselines.calendar_wrappers import alarms_from_bundle, compute_classical_pvalues_bundle
from ..baselines.classical import run_b7_provisional_bh
from ..config import config_from_dict, load_primary_config
from ..detectors.online import restarted_ed_bh, sr_e_detector
from ..detectors.sb_deva import CalibSpec, prepare_inputs, run_engine, run_sbdeva_config
from ..ebh import truncation_map
from ..evalues import RHO_GRID, e_robust
from ..nuisance.components import estimate_causal_components
from ..paths import RESULTS_DIR, results_path
from ..predictive import exact_conv_pmf
from ..simulation.dgp import DOW_TRUE, EVAL_START, apply_reporting_closures, delay_profile, generate_triangle
from ..simulation.runner import calibrate_classical
from ..simulation.scenarios import SCENARIOS
from ..utils.jsonio import clean, dump_json
from ..utils.parallel import _init_worker, read_jsonl
from ..utils.provenance import provenance


def _eval_realised_rep(task: dict) -> dict:
    """Measure realised phi_{i,s} = mu_true / mu_hat and exact conditional E[e|F_{s-1}] & E[T(bAe)/A|F_{s-1}]."""
    seed = task["seed"]
    K = task["K"]
    r_true = task["r_true"]
    T = 420
    es = EVAL_START
    v2_cfg = config_from_dict(task["v2_cfg"])
    rng = np.random.default_rng(seed)

    Y, fc, dates, _, _, truth_dgp = generate_triangle(rng, K=K, T=T, D=41, r_true=r_true, n_waves=0,
                                                      delay_kind="ref", return_truth=True)
    comp = estimate_causal_components(Y)
    prep = prepare_inputs(Y, comp, v2_cfg, CalibSpec(35, es), is_weekly=False)
    mom = prep["mom"]
    out = run_engine(mom["dx"], mom["mu"], mom["r"], prep["phi_lo"], prep["phi_hi"],
                     alpha=v2_cfg.alpha, lambdas=v2_cfg.lambdas, cap=v2_cfg.cap,
                     robust=True, boosted=True, start=v2_cfg.start_daily, closed=prep["closed"],
                     b_max=v2_cfg.b_max, n_bisect=v2_cfg.n_bisect, track_boost=False)

    mu_nowave = truth_dgp["mu_nowave"]  # (K, T)
    pi_true = truth_dgp["pi_true"]      # (K, T, D)
    d_inc = v2_cfg.d_inc
    p_inc = np.zeros((K, T, d_inc + 1), dtype=np.float64)
    p_inc[:, :, 0] = pi_true[:, :, 0]
    p_inc[:, :, 1:] = np.maximum(0.0, pi_true[:, :, 1 : d_inc + 1] - pi_true[:, :, :d_inc])
    pprev_true = np.zeros_like(p_inc)
    pprev_true[:, :, 1:] = pi_true[:, :, :d_inc]

    # Sample stream-days per rep for exact conditional expectation under realised history
    sample_rng = np.random.default_rng(seed + 999)
    e_cond_vals, t_cond_vals = [], []

    mu_true_arr = np.zeros((K, T))
    for s in range(es, T):
        for d in range(d_inc + 1):
            mu_true_arr[:, s] += p_inc[:, s - d, d] * mu_nowave[:, s - d]
    phi_mat = mu_true_arr[:, es:T] / np.maximum(mom["mu"][:, es:T], 1e-6)
    hi_vec = prep["phi_hi"][es:T][None, :]
    over = phi_mat > hi_vec
    phis = phi_mat.ravel()
    above_hi = int(over.sum())
    total_cells = int(over.size)
    max_streak = 0
    for i in range(K):
        cur = 0
        for flag in over[i]:
            cur = cur + 1 if flag else 0
            if cur > max_streak:
                max_streak = cur

    # Conditional expectation at realised (yprev, mu_hat, r_hat, phi_band, b, A_prev) across random stream-days
    cand_s = sample_rng.integers(es, T, size=80)
    cand_i = sample_rng.integers(0, K, size=80)
    for i, s in zip(cand_i, cand_s):
        rd = np.empty(d_inc + 1, dtype=np.float64)
        md = np.empty(d_inc + 1, dtype=np.float64)
        rd[0] = r_true
        md[0] = mu_nowave[i, s] * p_inc[i, s, 0]
        for d in range(1, d_inc + 1):
            y_p = Y[i, s - d, d - 1]
            rd[d] = r_true + y_p
            md[d] = rd[d] * (mu_nowave[i, s - d] * p_inc[i, s - d, d]) / (r_true + mu_nowave[i, s - d] * pprev_true[i, s - d, d])
        mu_hat = float(mom["mu"][i, s])
        r_hat = float(mom["r"][i, s])
        lo = float(prep["phi_lo"][s])
        hi = float(prep["phi_hi"][s])
        A_p = float(out["A_prev"][i, s])
        b_v = float(out["boost_factors"][i, s])
        y_max = int(max(160, np.ceil(float(md.sum()) * 6.5 + 12.0 * np.sqrt(max(float(md.sum()), 1.0) + float(md.sum()) ** 2 / r_true))))
        ys = np.arange(y_max, dtype=np.float64)
        pmf_ex = exact_conv_pmf(md, rd, y_max, frailty_shape=None)
        pmf_ex = np.where(pmf_ex > 1e-13, pmf_ex, 0.0)
        e_vec = e_robust(ys, np.full(y_max, mu_hat), np.full(y_max, lo), np.full(y_max, hi),
                         np.ones(y_max), np.full(y_max, r_hat), rho_grid=RHO_GRID)
        e_cond_vals.append(float(pmf_ex @ e_vec))
        t_vec = truncation_map(b_v * A_p * e_vec, K, v2_cfg.alpha)
        t_cond_vals.append(float(pmf_ex @ t_vec) / max(A_p, 1e-9))

    e_arr = np.asarray(e_cond_vals)
    t_arr = np.asarray(t_cond_vals)
    return {
        "key": task["key"],
        "r_true": r_true,
        "phi_q05": float(np.quantile(phis, 0.05)),
        "phi_q50": float(np.quantile(phis, 0.50)),
        "phi_q95": float(np.quantile(phis, 0.95)),
        "phi_band_hi": float(np.mean(prep["phi_hi"][es:T])),
        "share_above_phi_hi": float(above_hi / max(total_cells, 1)),
        "max_streak_above_hi": int(max_streak),
        "cond_Ee_q50": float(np.median(e_arr)),
        "cond_Ee_q95": float(np.quantile(e_arr, 0.95)),
        "cond_Ee_share_gt1": float(np.mean(e_arr > 1.0)),
        "cond_TA_q50": float(np.median(t_arr)),
        "cond_TA_q95": float(np.quantile(t_arr, 0.95)),
        "cond_TA_share_gt1": float(np.mean(t_arr > 1.0)),
        "fwer": float(np.any(out["alarms"][:, es:T], axis=0).mean()),
    }


def _gen_semisyn_null(rng: np.random.Generator, K: int, T: int, D: int, r_true: float, mode: str) -> np.ndarray:
    """Semi-synthetic nulls (M3): AR(1) stochastic log-baseline drift or shared cross-state frailty."""
    levels = np.exp(rng.uniform(np.log(3.0), np.log(150.0), size=K))
    ts = np.arange(T, dtype=np.float64)
    phase = rng.uniform(0, 2 * np.pi)
    season = 1.0 + 0.25 * np.sin(2.0 * np.pi * ts / 365.0 + phase)
    mu = levels[:, None] * season[None, :] * DOW_TRUE[None, np.arange(T) % 7]
    if mode == "ar1_drift":
        z = np.zeros((K, T), dtype=np.float64)
        rho = 0.95
        sig_eps = 0.08
        for t in range(1, T):
            z[:, t] = rho * z[:, t - 1] + rng.normal(0.0, sig_eps, size=K)
        mu = mu * np.exp(z - 0.5 * (sig_eps ** 2) / (1.0 - rho ** 2))
    lam = rng.gamma(shape=r_true, scale=mu / r_true)
    if mode == "shared_frailty":
        g_shared = rng.gamma(shape=5.0, scale=1.0 / 5.0, size=(1, T))
        lam = lam * g_shared
    final_counts = rng.poisson(lam).astype(np.float64)
    base_pi = delay_profile("ref", D)
    jitter = np.exp(rng.normal(0.0, 0.05, size=(K, 1)))
    Y = np.zeros((K, T, D), dtype=np.float64)
    for t in range(T):
        pi_row = np.maximum.accumulate(np.clip(base_pi[None, :] * jitter, 0.05, 1.0), axis=1)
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
    return Y


def _eval_semisyn_rep(task: dict) -> dict:
    seed, K, r_true, mode = task["seed"], task["K"], task["r_true"], task["mode"]
    T, es = 420, EVAL_START
    v2_cfg = config_from_dict(task["v2_cfg"])
    th = task["thresholds"]
    rng = np.random.default_rng(seed)
    Y = _gen_semisyn_null(rng, K, T, 41, r_true, mode)
    comp = estimate_causal_components(Y)
    out_v2 = run_sbdeva_config(Y, comp, v2_cfg.with_(track_boost=False), CalibSpec(35, es))
    e_v2, skip = out_v2["e_step"], out_v2["closed"]
    bun_on = compute_classical_pvalues_bundle(Y, comp, calendar=True, is_weekly=False)

    alms = {
        "SB-DEVA-R v2": out_v2["alarms"],
        "e-d-BH (beta=0.01)": restarted_ed_bh(e_v2, beta=0.01, start_idx=es, skip=skip)["alarms"],
        "SR-e-detector": sr_e_detector(e_v2, threshold=2.0 * K * 20.0, start_idx=es, skip=skip)["alarms"],
        "B4_cal": alarms_from_bundle(bun_on, "B4_farrington", th["b4_alpha"], Y),
        "B7_cal": alarms_from_bundle(bun_on, "B7_prov_bh", 0.05, Y),
        "B8_cal": alarms_from_bundle(bun_on, "B8_bayes_nowcast", th["b8_alpha"], Y),
    }
    res = {"key": task["key"], "cell": f"{mode}_K{K}", "methods": {}}
    for m, alm in alms.items():
        fa = alm[:, es:T]
        res["methods"][m] = {
            "panel_fwer": float(np.any(fa, axis=0).mean()),
            "fa_per_year": float(fa.sum() * (365.25 / (T - es))),
        }
    return res


def _run_pool(fn, tasks: list, jp, workers: int) -> list:
    jp.parent.mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in read_jsonl(jp) if "key" in r}
    todo = [t for t in tasks if t["key"] not in done]
    print(f"[conditional_audit] {len(tasks)} tasks, {len(done)} done, {len(todo)} todo", flush=True)
    if todo:
        w = max(1, min(workers, os.cpu_count() or 1, len(todo)))
        with open(jp, "a", encoding="utf-8") as fh:
            if w == 1:
                for t in todo:
                    row = fn(t)
                    fh.write(json.dumps(clean(row)) + "\n")
                    fh.flush()
            else:
                ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
                with ctx.Pool(w, initializer=_init_worker) as pool:
                    for row in pool.imap_unordered(fn, todo):
                        fh.write(json.dumps(clean(row)) + "\n")
                        fh.flush()
    keys = {t["key"] for t in tasks}
    return [r for r in read_jsonl(jp) if r.get("key") in keys]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()

    primary = load_primary_config()
    ng_p = RESULTS_DIR / "null_grid_audit_v2.json"
    th = json.loads(ng_p.read_text(encoding="utf-8")).get("thresholds_S2_calibrated") if ng_p.exists() else None
    if not th:
        th = calibrate_classical(SCENARIOS["S2"], workers=1)

    t_m2 = [
        {"key": f"m2_r{int(r)}_{i}", "K": 16, "r_true": r, "seed": 71000 + int(r) * 100 + i, "v2_cfg": primary.to_dict()}
        for r in (2.0, 5.0, 20.0) for i in range(args.reps)
    ]
    rows_m2 = _run_pool(_eval_realised_rep, t_m2, RESULTS_DIR / "raw" / "conditional_m2.jsonl", args.workers)
    m2_summary = {}
    for r in (2.0, 5.0, 20.0):
        sub = [x for x in rows_m2 if x["r_true"] == r]
        m2_summary[f"r{int(r)}"] = {k: float(np.mean([x[k] for x in sub])) for k in sub[0] if k not in ("key", "r_true")}

    t_m3 = [
        {"key": f"{mode}_K{K}_{i}", "K": K, "r_true": 5.0, "mode": mode,
         "seed": 75000 + K * 10 + (0 if mode == "ar1_drift" else 500) + i,
         "thresholds": th, "v2_cfg": primary.to_dict()}
        for mode in ("ar1_drift", "shared_frailty") for K in (16, 50) for i in range(args.reps)
    ]
    rows_m3 = _run_pool(_eval_semisyn_rep, t_m3, RESULTS_DIR / "raw" / "conditional_m3.jsonl", args.workers)
    m3_summary = {}
    for mode in ("ar1_drift", "shared_frailty"):
        for K in (16, 50):
            cell = f"{mode}_K{K}"
            sub = [x for x in rows_m3 if x["cell"] == cell]
            m3_summary[cell] = {
                m: {k: float(np.mean([x["methods"][m][k] for x in sub])) for k in ("panel_fwer", "fa_per_year")}
                for m in sub[0]["methods"]
            }

    print("=== M2 Realised Conditional Audit (K=16, wave-free) ===")
    for rk, d in m2_summary.items():
        print(f"  {rk}: phi=[{d['phi_q05']:.3f}, {d['phi_q50']:.3f}, {d['phi_q95']:.3f}], band_hi={d['phi_band_hi']:.3f}, "
              f"share>hi={d['share_above_phi_hi']*100:.1f}%, streak={d['max_streak_above_hi']:.1f}d, "
              f"E[e] q50={d['cond_Ee_q50']:.3f} (>1: {d['cond_Ee_share_gt1']*100:.1f}%), "
              f"E[T]/A q50={d['cond_TA_q50']:.3f} (>1: {d['cond_TA_share_gt1']*100:.1f}%), FWER={d['fwer']*100:.2f}%")
    print("\n=== M3 Semi-synthetic Nulls (r=5) ===")
    for cell, md in m3_summary.items():
        print(f"  {cell}: " + ", ".join(f"{m}={v['panel_fwer']*100:.2f}%" for m, v in md.items()))

    payload = {
        "meta": provenance(f"python experiment/code/run_conditional_audit.py --reps {args.reps} --workers {args.workers}"),
        "realised_phi_audit": m2_summary,
        "semisynthetic_nulls": m3_summary,
        "seconds": time.perf_counter() - t0,
    }
    out = args.out or results_path("conditional_audit_v2.json")
    dump_json(payload, out)
    print(f"\nSaved {out} in {payload['seconds']:.1f}s")
    return 0
