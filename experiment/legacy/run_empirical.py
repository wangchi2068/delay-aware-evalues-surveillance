"""Leak-free, strictly causal empirical evaluation on RKI COVID-19 and SurvStat Influenza."""

from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np

from deva_core import (
    estimate_causal_components,
    calibrate_ambiguity_band,
    run_deva_v1,
    run_deva_v2,
    run_sb_deva,
)
from baselines import (
    run_b1_delay_naive,
    run_b2_wait_maturity,
    run_b3_cusum,
    compute_b4_pvalues,
    compute_b4_agg_pvalues,
    run_b4_farrington,
    compute_b5_boda_pvalues,
    run_b5_boda,
    run_b6_nowcast_cusum,
    run_b7_provisional_bh,
)
from eval_metrics import (
    build_events_daily,
    build_events_weekly,
    build_truth_matrix,
    evaluate_detector,
    evaluate_episode_metrics,
    extract_alarm_episodes,
    kish_effective_clusters,
    paired_comparison,
    holm_bonferroni,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def _clean_json(obj):
    if isinstance(obj, dict):
        return {
            k: _clean_json(v)
            for k, v in obj.items()
            if not str(k).startswith("ind_")
            and k not in ("delays_censored", "det_max_obs", "ev_states", "ev_onsets")
        }
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _compute_oob_diagnostic(
    Y: np.ndarray,
    pi_hat: np.ndarray,
    band: tuple[np.ndarray, np.ndarray],
    ho_start: int,
    ho_end: int,
    d_inc: int,
    d_mature: int,
    min_pooled_obs: float = 100.0,
) -> dict:
    """Empirical held-out out-of-band exceedance diagnostic vs dev-calibrated ambiguity band."""
    K, T, D = Y.shape
    p_lo = float(np.clip(np.exp(band[0][d_inc]), 0.65, 0.98))
    p_hi = float(np.clip(np.exp(band[1][d_inc]), 1.02, 1.30))
    end = min(T, ho_end + d_mature)
    mature_hi = max(ho_start, min(ho_end, end - d_mature))
    vt_all = np.arange(ho_start, mature_hi)
    if len(vt_all) == 0:
        return {"p_lo": p_lo, "p_hi": p_hi, "n_days": 0, "n_cells": 0}
    den_d = np.minimum(end - 1 - vt_all, D - 1)
    obs_mat = Y[:, vt_all, den_d]
    pooled_obs = obs_mat.sum(axis=0)
    mask_d = pooled_obs >= min_pooled_obs
    vt = vt_all[mask_d]
    if len(vt) == 0:
        return {"p_lo": p_lo, "p_hi": p_hi, "n_days": 0, "n_cells": 0}

    den_sub = obs_mat[:, mask_d]
    num_sub = Y[:, vt, d_inc]
    est_sub = pi_hat[:, vt + d_inc, d_inc]
    pooled_real = num_sub.sum(axis=0) / den_sub.sum(axis=0)
    pooled_est = np.sum(est_sub * den_sub, axis=0) / den_sub.sum(axis=0)
    ok_d = (pooled_real > 1e-3) & (pooled_est > 1e-3)
    rat_d = pooled_real[ok_d] / pooled_est[ok_d]

    cell_ok = (den_sub >= 5.0) & (num_sub > 0.0) & (est_sub > 1e-3)
    rat_c = (num_sub[cell_ok] / den_sub[cell_ok]) / est_sub[cell_ok]

    return {
        "d_inc": int(d_inc),
        "p_lo": p_lo,
        "p_hi": p_hi,
        "n_days": int(len(rat_d)),
        "pooled_below_lo": float(np.mean(rat_d < p_lo)) if len(rat_d) else 0.0,
        "pooled_in_band": float(np.mean((rat_d >= p_lo) & (rat_d <= p_hi))) if len(rat_d) else 0.0,
        "pooled_above_hi": float(np.mean(rat_d > p_hi)) if len(rat_d) else 0.0,
        "pooled_above_130": float(np.mean(rat_d > 1.30)) if len(rat_d) else 0.0,
        "n_cells": int(len(rat_c)),
        "cell_below_lo": float(np.mean(rat_c < p_lo)) if len(rat_c) else 0.0,
        "cell_in_band": float(np.mean((rat_c >= p_lo) & (rat_c <= p_hi))) if len(rat_c) else 0.0,
        "cell_above_hi": float(np.mean(rat_c > p_hi)) if len(rat_c) else 0.0,
        "cell_above_130": float(np.mean(rat_c > 1.30)) if len(rat_c) else 0.0,
    }


def select_best_operating_point(
    grid_evals: list[tuple[str, dict, np.ndarray]], max_fdp: float = 0.07, primary_h: int = 14
):
    eligible = [x for x in grid_evals if x[1]["fdp"] <= max_fdp and x[1]["total_alarms"] > 0]
    if not eligible:
        eligible = sorted(grid_evals, key=lambda x: (x[1]["fdp"], -x[1][f"det_{primary_h}"]))
        return eligible[0]
    eligible.sort(
        key=lambda x: (
            -x[1][f"det_{primary_h}"],
            x[1]["median_delay"] if x[1]["median_delay"] is not None else 9999.0,
            x[1]["fdp"],
        )
    )
    return eligible[0]


def _tune_baselines_on_dev(
    Y: np.ndarray,
    comp: dict,
    events_dev: list,
    truth_dev: np.ndarray,
    dev_start: int,
    dev_end: int,
    is_weekly: bool,
    primary_h: int,
    horizons: tuple,
    max_horizon: int,
    w_agg: int,
) -> dict:
    b4_pv = compute_b4_pvalues(Y, comp, is_weekly=is_weekly)
    b4_agg_pv = compute_b4_agg_pvalues(Y, comp, w_agg=w_agg, is_weekly=is_weekly)
    b5_pv = compute_b5_boda_pvalues(Y, comp, is_weekly=is_weekly)

    b4_alphas = [1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2.5e-2, 5e-2, 0.1]
    b4_grid, b4_agg_grid = [], []
    for a in b4_alphas:
        alm = run_b4_farrington(b4_pv, alpha=a)["alarms"]
        ev_d = evaluate_detector(alm, events_dev, truth_dev, dev_start, dev_end, horizons=horizons, max_horizon=max_horizon)
        b4_grid.append((f"B4_alpha={a}", ev_d, alm))

        alm_a = run_b4_farrington(b4_agg_pv, alpha=a)["alarms"]
        ev_da = evaluate_detector(alm_a, events_dev, truth_dev, dev_start, dev_end, horizons=horizons, max_horizon=max_horizon)
        b4_agg_grid.append((f"B4_Agg_alpha={a}", ev_da, alm_a))

    b3_grid = []
    for k_m in (1.5, 2.0, 2.5):
        for h_t in (4.0, 6.0, 8.0, 12.0, 16.0):
            alm = run_b3_cusum(Y, comp, k_mult=k_m, h_thresh=h_t, is_weekly=is_weekly)["alarms"]
            ev_d = evaluate_detector(alm, events_dev, truth_dev, dev_start, dev_end, horizons=horizons, max_horizon=max_horizon)
            b3_grid.append((f"B3_k={k_m}_h={h_t}", ev_d, alm))

    b5_grid = []
    for thr in (1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 2.5e-2, 5e-2):
        alm = run_b5_boda(b5_pv, thresh=thr)["alarms"]
        ev_d = evaluate_detector(alm, events_dev, truth_dev, dev_start, dev_end, horizons=horizons, max_horizon=max_horizon)
        b5_grid.append((f"B5_thr={thr}", ev_d, alm))

    b6_grid = []
    for h_t in (4.0, 6.0, 8.0, 12.0, 16.0, 20.0):
        alm = run_b6_nowcast_cusum(Y, comp, h_thresh=h_t, is_weekly=is_weekly)["alarms"]
        ev_d = evaluate_detector(alm, events_dev, truth_dev, dev_start, dev_end, horizons=horizons, max_horizon=max_horizon)
        b6_grid.append((f"B6_h={h_t}", ev_d, alm))

    return {
        "b4_pv": b4_pv,
        "b4_agg_pv": b4_agg_pv,
        "b4_alphas": b4_alphas,
        "b4_strict": select_best_operating_point(b4_grid, max_fdp=0.05, primary_h=primary_h),
        "b4_relaxed": select_best_operating_point(b4_grid, max_fdp=0.07, primary_h=primary_h),
        "b4_agg_strict": select_best_operating_point(b4_agg_grid, max_fdp=0.05, primary_h=primary_h),
        "b4_agg_relaxed": select_best_operating_point(b4_agg_grid, max_fdp=0.07, primary_h=primary_h),
        "b3_best": select_best_operating_point(b3_grid, max_fdp=0.07, primary_h=primary_h),
        "b5_best": select_best_operating_point(b5_grid, max_fdp=0.07, primary_h=primary_h),
        "b6_best": select_best_operating_point(b6_grid, max_fdp=0.07, primary_h=primary_h),
    }


def run_rki_study() -> dict:
    print("=== Running RKI COVID-19 Empirical Study (SB-DEVA-R Primary, Leak-Free) ===", flush=True)
    rki = np.load(DATA_DIR / "rki_states.npz")
    Y, fc, dates, states = rki["Y"], rki["final_counts"], rki["dates"], rki["states"]
    K, T, D = Y.shape

    dev_start = int(np.searchsorted(dates, "2021-08-14"))
    dev_end = int(np.searchsorted(dates, "2023-01-01"))
    ho_start = dev_end
    ho_end = int(np.searchsorted(dates, "2024-12-01"))
    ho_onset_end = int(np.searchsorted(dates, "2024-10-15"))

    events_dev = build_events_daily(fc, dates, win_start=dev_start, win_end=dev_end)
    events_ho = build_events_daily(fc, dates, win_start=ho_start, win_end=ho_end)
    truth_dev = build_truth_matrix(events_dev, K, T, dev_start, dev_end)
    truth_ho = build_truth_matrix(events_ho, K, T, ho_start, ho_end)

    scales = (1, 3, 7, 14)
    lambdas_d = (0.0, 0.70, 0.88)
    comp = estimate_causal_components(Y, scales=scales, baseline_mode="deva_unbiased", is_weekly=False)
    band = calibrate_ambiguity_band(Y, comp["pi_hat"], dev_end_idx=dev_end, d_mature=60)

    deva_candidates = {
        "SB-DEVA-R": run_sb_deva(Y, comp, band=band, robust=True, boosted=True, alpha=0.05, lambdas=lambdas_d, d_inc=7, is_weekly=False),
        "SB-DEVA-P": run_sb_deva(Y, comp, robust=False, boosted=True, alpha=0.05, lambdas=lambdas_d, d_inc=7, is_weekly=False),
        "Seq-DEVA-R": run_sb_deva(Y, comp, band=band, robust=True, boosted=False, alpha=0.05, lambdas=lambdas_d, d_inc=7, is_weekly=False),
        "MS-DEVA-R": run_deva_v2(Y, comp, variant="MS-DEVA-R", scales=scales, alpha=0.05, band=band),
        "MS-DEVA-P": run_deva_v2(Y, comp, variant="MS-DEVA-P", scales=scales, alpha=0.05),
        "DEVA-1d-R": run_deva_v1(Y, comp, robust=True, band=band, alpha=0.05, W=9),
        "DEVA-1d-P": run_deva_v1(Y, comp, robust=False, alpha=0.05, W=9),
    }

    print("Development RKI DEVA performance:", flush=True)
    dev_deva_eval = {}
    for name, out in deva_candidates.items():
        ev_d = evaluate_detector(out["alarms"], events_dev, truth_dev, dev_start, dev_end)
        dev_deva_eval[name] = ev_d
        print(
            f"  {name:14s} det14={ev_d['det_14']:.3f} FDP={ev_d['fdp']:.3f} FAR={ev_d['far_outside']*100:.2f}% KM={ev_d['km_median_delay']}",
            flush=True,
        )

    tuned = _tune_baselines_on_dev(
        Y, comp, events_dev, truth_dev, dev_start, dev_end,
        is_weekly=False, primary_h=14, horizons=(7, 14, 21), max_horizon=60, w_agg=7,
    )
    b4_001_alm = run_b4_farrington(tuned["b4_pv"], alpha=0.001)["alarms"]
    b1_out = run_b1_delay_naive(Y, comp, alpha=0.05, W=9)
    b2_out = run_b2_wait_maturity(Y, comp, band=band, alpha=0.05, min_delay=28, W_after=9)
    b7_out = run_b7_provisional_bh(Y, comp, alpha=0.05, is_weekly=False)

    all_alarms = {
        **{k: v["alarms"] for k, v in deva_candidates.items()},
        "B1_naive": b1_out["alarms"],
        "B2_wait28": b2_out["alarms"],
        "B3_cusum": tuned["b3_best"][2],
        "B4_strict": tuned["b4_strict"][2],
        "B4_001": b4_001_alm,
        "B4_relaxed": tuned["b4_relaxed"][2],
        "B4_Agg_strict": tuned["b4_agg_strict"][2],
        "B4_Agg_relaxed": tuned["b4_agg_relaxed"][2],
        "B5_bodaDelay": tuned["b5_best"][2],
        "B6_nowcast_cusum": tuned["b6_best"][2],
        "B7_prov_bh": b7_out["alarms"],
    }

    print("\nHeld-out RKI performance:", flush=True)
    ho_evals = {}
    for name, alm in all_alarms.items():
        ev_h = evaluate_detector(
            alm, events_ho, truth_ho, ho_start, ho_end, onset_start=ho_start, onset_end=ho_onset_end
        )
        ho_evals[name] = ev_h
        print(
            f"  {name:18s} det7={ev_h['det_7']:.3f} det14={ev_h['det_14']:.3f} det21={ev_h['det_21']:.3f} "
            f"FDP={ev_h['fdp']:.3f} FAR={ev_h['far_outside']*100:.2f}% FA={ev_h['false_alarms']}/{ev_h['total_alarms']} "
            f"KM={ev_h['km_median_delay']}",
            flush=True,
        )

    # Episode-level, tolerance-window, and alarm-persistence metrics on the held-out window
    ho_episode_metrics = {}
    for name, alm in all_alarms.items():
        em = evaluate_episode_metrics(alm, events_ho, truth_ho, ho_start, ho_end, tolerance_pads=(7, 14))
        ho_episode_metrics[name] = em
        ho_evals[name]["episode_metrics"] = em
        print(
            f"  [episode] {name:18s} ep={em['n_episodes']} false={em['false_episodes']} "
            f"epFDP={em['episode_fdp']:.3f} persistence={em['alarm_persistence']:.2f} "
            f"tol7={em['fdp_tol7']:.3f} tol14={em['fdp_tol14']:.3f}",
            flush=True,
        )

    paired = {}
    for focal in ("SB-DEVA-R", "SB-DEVA-P"):
        paired[focal] = {}
        for other in ("DEVA-1d-R", "DEVA-1d-P", "Seq-DEVA-R", "MS-DEVA-R", "B4_strict", "B4_001", "B4_relaxed", "B4_Agg_relaxed", "B5_bodaDelay", "B3_cusum", "B6_nowcast_cusum", "B7_prov_bh", "B1_naive", "B2_wait28"):
            paired[focal][other] = paired_comparison(ho_evals[focal], ho_evals[other], horizon=14, cluster_gap=21)

    # Exact frontiers (including B5 bodaDelay threshold sweep for FAR-budget comparison)
    frontier = {"SB-DEVA-R": [], "SB-DEVA-P": [], "MS-DEVA-R": [], "B4": [], "B4_Agg": [], "B5": []}
    for a in [0.005, 0.01, 0.025, 0.05, 0.10, 0.15]:
        for var, rob_f in [("SB-DEVA-R", True), ("SB-DEVA-P", False)]:
            if abs(a - 0.05) < 1e-8:
                ev = ho_evals[var]
            else:
                res = run_sb_deva(Y, comp, band=band if rob_f else None, robust=rob_f, boosted=True, alpha=a, lambdas=lambdas_d, d_inc=7, is_weekly=False)
                ev = evaluate_detector(res["alarms"], events_ho, truth_ho, ho_start, ho_end, ho_start, ho_onset_end)
            frontier[var].append({"alpha": a, "det_14": ev["det_14"], "fdp": ev["fdp"], "far_outside": ev["far_outside"]})
        if abs(a - 0.05) < 1e-8:
            evm = ho_evals["MS-DEVA-R"]
        else:
            resm = run_deva_v2(Y, comp, variant="MS-DEVA-R", scales=scales, alpha=a, band=band)
            evm = evaluate_detector(resm["alarms"], events_ho, truth_ho, ho_start, ho_end, ho_start, ho_onset_end)
        frontier["MS-DEVA-R"].append({"alpha": a, "det_14": evm["det_14"], "fdp": evm["fdp"], "far_outside": evm["far_outside"]})

    for a in tuned["b4_alphas"]:
        ev = evaluate_detector(run_b4_farrington(tuned["b4_pv"], alpha=a)["alarms"], events_ho, truth_ho, ho_start, ho_end, ho_start, ho_onset_end)
        frontier["B4"].append({"alpha": a, "det_14": ev["det_14"], "fdp": ev["fdp"], "far_outside": ev["far_outside"]})
        eva = evaluate_detector(run_b4_farrington(tuned["b4_agg_pv"], alpha=a)["alarms"], events_ho, truth_ho, ho_start, ho_end, ho_start, ho_onset_end)
        frontier["B4_Agg"].append({"alpha": a, "det_14": eva["det_14"], "fdp": eva["fdp"], "far_outside": eva["far_outside"]})

    b5_pv_ho = compute_b5_boda_pvalues(Y, comp, is_weekly=False)
    for thr in [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 2.5e-2, 5e-2]:
        ev5 = evaluate_detector(run_b5_boda(b5_pv_ho, thresh=thr)["alarms"], events_ho, truth_ho, ho_start, ho_end, ho_start, ho_onset_end)
        frontier["B5"].append({"alpha": thr, "det_14": ev5["det_14"], "fdp": ev5["fdp"], "far_outside": ev5["far_outside"]})

    # Pre-specified two-family Holm-Bonferroni on unified event-weighted cluster-robust p-values (p_wave_cluster)
    e_fam = {"DEVA-1d-R", "DEVA-1d-P", "Seq-DEVA-R", "MS-DEVA-R"}
    c_fam = {"B4_strict", "B4_relaxed", "B5_bodaDelay", "B6_nowcast_cusum"}
    sec_list = []
    for other in ("DEVA-1d-R", "DEVA-1d-P", "Seq-DEVA-R", "MS-DEVA-R", "B4_strict", "B4_001", "B4_relaxed", "B4_Agg_relaxed", "B5_bodaDelay", "B3_cusum", "B6_nowcast_cusum", "B7_prov_bh", "B1_naive", "B2_wait28"):
        pc = paired["SB-DEVA-R"][other]
        fam = "evalue" if other in e_fam else ("classical" if other in c_fam else "exploratory")
        sec_list.append({"focal": "SB-DEVA-R", "other": other, "horizon": 14, "family": fam, "p_holm_fam": None, **pc})
    for fam_nm in ("evalue", "classical"):
        idxs = [k for k, x in enumerate(sec_list) if x["family"] == fam_nm]
        adjs = holm_bonferroni([sec_list[k]["p_wave_cluster"] for k in idxs])
        for k, pa in zip(idxs, adjs):
            sec_list[k]["p_holm_fam"] = pa

    # Sensitivity across ALL main methods
    sens = []
    sens_methods = ["SB-DEVA-R", "SB-DEVA-P", "B4_strict", "B4_relaxed", "B4_Agg_relaxed", "B5_bodaDelay"]
    for label, mult in [("Threshold 1.3x", 1.3), ("Threshold 1.7x", 1.7)]:
        evs_m = build_events_daily(fc, dates, win_start=ho_start, win_end=ho_end, onset_mult=mult)
        tr_m = build_truth_matrix(evs_m, K, T, ho_start, ho_end)
        row = {"label": label, "events": len([e for e in evs_m if ho_start <= e["onset_idx"] < ho_onset_end])}
        for m in sens_methods:
            ev_s = evaluate_detector(all_alarms[m], evs_m, tr_m, ho_start, ho_end, ho_start, ho_onset_end, n_boot=100)
            row[m] = {"det_14": ev_s["det_14"], "fdp": ev_s["fdp"], "far": ev_s["far_outside"]}
        sens.append(row)

    for label, pd_val, mg_val in [("Persist 7d / gap 28d", 7, 28), ("Persist 21d / gap 84d", 21, 84)]:
        evs_m = build_events_daily(fc, dates, win_start=ho_start, win_end=ho_end, persist_days=pd_val, min_gap=mg_val)
        tr_m = build_truth_matrix(evs_m, K, T, ho_start, ho_end)
        row = {"label": label, "events": len([e for e in evs_m if ho_start <= e["onset_idx"] < ho_onset_end])}
        for m in sens_methods:
            ev_s = evaluate_detector(all_alarms[m], evs_m, tr_m, ho_start, ho_end, ho_start, ho_onset_end, n_boot=0)
            row[m] = {"det_14": ev_s["det_14"], "fdp": ev_s["fdp"], "far": ev_s["far_outside"]}
        sens.append(row)

    yr23_end = int(np.searchsorted(dates, "2024-01-01"))
    for label, s0, s1, w0, w1 in [
        ("Onsets 2023", ho_start, yr23_end, ho_start, yr23_end),
        ("Onsets 2024", yr23_end, ho_onset_end, yr23_end, ho_end),
    ]:
        row = {"label": label, "events": len([e for e in events_ho if s0 <= e["onset_idx"] < s1])}
        for m in sens_methods:
            ev_det = evaluate_detector(all_alarms[m], events_ho, truth_ho, ho_start, ho_end, s0, s1, n_boot=0)
            ev_err = evaluate_detector(all_alarms[m], events_ho, truth_ho, w0, w1, s0, s1, n_boot=0)
            row[m] = {"det_14": ev_det["det_14"], "fdp": ev_err["fdp"], "far": ev_err["far_outside"]}
        sens.append(row)

    # Expanded 20-stream state x age panel (dev-calibrated comparators)
    age = np.load(DATA_DIR / "rki_state_age.npz")
    Ya, fca, da = age["Y"], age["final_counts"], age["dates"]
    Ka, Ta, _ = Ya.shape
    a_dev_start = int(np.searchsorted(da, "2021-08-14"))
    a_dev_end = int(np.searchsorted(da, "2023-01-01"))
    a_ho_end = int(np.searchsorted(da, "2024-12-01"))
    a_ho_onset_end = int(np.searchsorted(da, "2024-10-15"))
    ev_a_dev = build_events_daily(fca, da, win_start=a_dev_start, win_end=a_dev_end)
    tr_a_dev = build_truth_matrix(ev_a_dev, Ka, Ta, a_dev_start, a_dev_end)
    ev_a_ho = build_events_daily(fca, da, win_start=a_dev_end, win_end=a_ho_end)
    tr_a_ho = build_truth_matrix(ev_a_ho, Ka, Ta, a_dev_end, a_ho_end)
    comp_a = estimate_causal_components(Ya, scales=scales, baseline_mode="deva_unbiased", is_weekly=False)
    band_a = calibrate_ambiguity_band(Ya, comp_a["pi_hat"], dev_end_idx=a_dev_end, d_mature=60)
    a_alarms = {
        "SB-DEVA-R": run_sb_deva(Ya, comp_a, band=band_a, robust=True, boosted=True, lambdas=lambdas_d, d_inc=7)["alarms"],
        "SB-DEVA-P": run_sb_deva(Ya, comp_a, robust=False, boosted=True, lambdas=lambdas_d, d_inc=7)["alarms"],
    }
    tuned_a = _tune_baselines_on_dev(
        Ya, comp_a, ev_a_dev, tr_a_dev, a_dev_start, a_dev_end,
        is_weekly=False, primary_h=14, horizons=(7, 14, 21), max_horizon=60, w_agg=7,
    )
    a_alarms["B4_strict"] = tuned_a["b4_strict"][2]
    a_alarms["B4_relaxed"] = tuned_a["b4_relaxed"][2]
    a_alarms["B4_Agg_relaxed"] = tuned_a["b4_agg_relaxed"][2]
    a_alarms["B5_bodaDelay"] = tuned_a["b5_best"][2]
    row_age = {
        "label": f"Expanded {Ka}-stream age panel",
        "events": len([e for e in ev_a_ho if a_dev_end <= e["onset_idx"] < a_ho_onset_end]),
        "tuned_20stream": {
            "b4_strict": tuned_a["b4_strict"][0],
            "b4_relaxed": tuned_a["b4_relaxed"][0],
            "b4_agg_relaxed": tuned_a["b4_agg_relaxed"][0],
            "b5": tuned_a["b5_best"][0],
        },
    }
    for m in sens_methods:
        ev_s = evaluate_detector(a_alarms[m], ev_a_ho, tr_a_ho, a_dev_end, a_ho_end, a_dev_end, a_ho_onset_end, n_boot=100)
        row_age[m] = {"det_14": ev_s["det_14"], "fdp": ev_s["fdp"], "far": ev_s["far_outside"]}
    sens.append(row_age)

    # Clean orthogonal ablations on IDENTICAL baseline comp
    ablations = []
    for nm, desc in [
        ("SB-DEVA-R", "Cond. boosted sequential robust (primary)"),
        ("SB-DEVA-P", "Cond. boosted sequential plug-in"),
        ("Seq-DEVA-R", "Sequential robust without boosting"),
        ("MS-DEVA-R", "Static multiscale mixture robust"),
        ("DEVA-1d-R", "Single-day robust"),
        ("DEVA-1d-P", "Single-day plug-in"),
        ("B1_naive", "Delay-naive e-detector"),
    ]:
        ev = ho_evals[nm]
        ablations.append({
            "variant": nm, "desc": desc, "det_7": ev["det_7"], "det_14": ev["det_14"],
            "det_21": ev["det_21"], "fdp": ev["fdp"], "far": ev["far_outside"], "delay": ev["km_median_delay"],
        })
    # Lag-0 only sequential boosted robust (without 7-day increment pool)
    res_lag0 = run_sb_deva(Y, comp, band=band, robust=True, boosted=True, lambdas=lambdas_d, d_inc=0, is_weekly=False)
    ev_l0 = evaluate_detector(res_lag0["alarms"], events_ho, truth_ho, ho_start, ho_end, ho_start, ho_onset_end)
    ablations.append({
        "variant": "SB-DEVA-R (lag-0 only)", "desc": "Sequential boosted without d=1..7 increments",
        "det_7": ev_l0["det_7"], "det_14": ev_l0["det_14"], "det_21": ev_l0["det_21"],
        "fdp": ev_l0["fdp"], "far": ev_l0["far_outside"], "delay": ev_l0["km_median_delay"],
    })
    comp_nodow = estimate_causal_components(Y, scales=scales, baseline_mode="deva_unbiased", is_weekly=False, use_dow=False)
    res_nd = run_sb_deva(Y, comp_nodow, band=band, robust=True, boosted=True, lambdas=lambdas_d, d_inc=7, is_weekly=False)
    ev_nd = evaluate_detector(res_nd["alarms"], events_ho, truth_ho, ho_start, ho_end, ho_start, ho_onset_end)
    ablations.append({
        "variant": "SB-DEVA-R (no DoW)", "desc": "Day-of-week adjustment disabled",
        "det_7": ev_nd["det_7"], "det_14": ev_nd["det_14"], "det_21": ev_nd["det_21"],
        "fdp": ev_nd["fdp"], "far": ev_nd["far_outside"], "delay": ev_nd["km_median_delay"],
    })

    # Evidence bridge stats
    v1_scores = deva_candidates["DEVA-1d-R"]["max_e"]
    v2_scores = deva_candidates["SB-DEVA-R"]["state_score"]
    ho_evs_eval = [e for e in events_ho if ho_start <= e["onset_idx"] < ho_onset_end]
    regime_stats = {}
    for p_lbl, ev_sub in [("Development (2021-22)", events_dev), ("Held-out (2023-24)", ho_evs_eval)]:
        mu_on = [float(comp["mu0"][e["state_idx"], e["onset_idx"]]) for e in ev_sub]
        v1_14 = [float(np.max(v1_scores[e["state_idx"], e["onset_idx"] : min(T, e["onset_idx"] + 15)])) for e in ev_sub]
        v2_14 = [float(np.max(v2_scores[e["state_idx"], e["onset_idx"] : min(T, e["onset_idx"] + 15)])) for e in ev_sub]
        regime_stats[p_lbl] = {
            "events": len(ev_sub),
            "median_null_mean": float(np.median(mu_on)),
            "v1_median_e14": float(np.median(v1_14)),
            "v1_cross_3200": int(np.sum(np.array(v1_14) >= 3200.0)),
            "v2_median_e14": float(np.median(v2_14)),
            "v2_cross_320": int(np.sum(np.array(v2_14) >= 320.0)),
        }

    nw_idx = int(np.where(states == "DE-NW")[0][0]) if "DE-NW" in states else 0
    np.savez_compressed(
        RES_DIR / "empirical_rki_arrays.npz",
        dates=dates,
        states=states,
        final_counts=fc,
        prov_d0=Y[:, :, 0],
        mu0=comp["mu0"],
        truth_ho=truth_ho,
        alarms_sbdeva_r=all_alarms["SB-DEVA-R"],
        alarms_sbdeva_p=all_alarms["SB-DEVA-P"],
        alarms_deva1d_r=all_alarms["DEVA-1d-R"],
        alarms_b4_strict=all_alarms["B4_strict"],
        alarms_b4_relaxed=all_alarms["B4_relaxed"],
        alarms_b5=all_alarms["B5_bodaDelay"],
        v1_scores=v1_scores,
        v2_scores=v2_scores,
        nw_idx=np.array([nw_idx]),
        ho_start=np.array([ho_start]),
        ho_end=np.array([ho_end]),
        ho_onset_end=np.array([ho_onset_end]),
        events_json=np.array([json.dumps(events_dev + events_ho)]),
    )

    low_count_year = None
    for row in sens:
        if row.get("label") == "Onsets 2024":
            low_count_year = {
                "label": row["label"],
                "events": row["events"],
                "methods": {
                    m: row[m]
                    for m in ("SB-DEVA-R", "SB-DEVA-P", "B4_strict", "B4_relaxed", "B4_Agg_relaxed", "B5_bodaDelay")
                    if m in row
                },
                "note": "Low-count year;14-day detection uses full event follow-up, FDP is computed strictly within 2024.",
            }
            break

    return {
        "b4_strict_selected": tuned["b4_strict"][0],
        "b4_relaxed_selected": tuned["b4_relaxed"][0],
        "b4_agg_strict_selected": tuned["b4_agg_strict"][0],
        "b4_agg_relaxed_selected": tuned["b4_agg_relaxed"][0],
        "b3_selected": tuned["b3_best"][0],
        "b5_selected": tuned["b5_best"][0],
        "b6_selected": tuned["b6_best"][0],
        "dev_deva": dev_deva_eval,
        "dev_b4_strict": tuned["b4_strict"][1],
        "dev_b4_relaxed": tuned["b4_relaxed"][1],
        "dev_b4_agg_strict": tuned["b4_agg_strict"][1],
        "dev_b4_agg_relaxed": tuned["b4_agg_relaxed"][1],
        "dev_b5": tuned["b5_best"][1],
        "dev_b6": tuned["b6_best"][1],
        "heldout_evals": ho_evals,
        "heldout_episode_metrics": ho_episode_metrics,
        "paired": paired,
        "secondary": sec_list,
        "frontier": frontier,
        "sensitivity": sens,
        "low_count_year": low_count_year,
        "ablations": ablations,
        "regime_stats": regime_stats,
        "oob_diag": _compute_oob_diagnostic(Y, comp["pi_hat"], band, ho_start, ho_end, d_inc=7, d_mature=60, min_pooled_obs=100.0),
    }


def run_influenza_study() -> dict:
    print("\n=== Running SurvStat Influenza Empirical Study (True Lag-0 ~50.3%, Leak-Free) ===", flush=True)
    flu = np.load(DATA_DIR / "survstat_influenza.npz")
    Y, fc, dates, states = flu["Y"], flu["final_counts"], flu["dates"], flu["states"]
    K, T, D = Y.shape

    dev_start = int(np.searchsorted(dates, "2022-03-01"))
    dev_end = int(np.searchsorted(dates, "2023-07-01"))
    ho_start = dev_end
    ho_end = int(np.searchsorted(dates, "2025-12-21"))
    ho_onset_end = int(np.searchsorted(dates, "2025-11-16"))

    events_dev = build_events_weekly(fc, dates, win_start=dev_start, win_end=dev_end)
    events_ho = build_events_weekly(fc, dates, win_start=ho_start, win_end=ho_end)
    truth_dev = build_truth_matrix(events_dev, K, T, dev_start, dev_end)
    truth_ho = build_truth_matrix(events_ho, K, T, ho_start, ho_end)

    scales_w = (1, 2, 4)
    lambdas_w = (0.0, 0.50, 0.75)
    comp = estimate_causal_components(Y, scales=scales_w, baseline_mode="deva_unbiased", is_weekly=True)
    band = calibrate_ambiguity_band(Y, comp["pi_hat"], dev_end_idx=dev_end, d_mature=6, min_pooled_obs=50.0)

    deva_cands = {
        "SB-DEVA-R": run_sb_deva(Y, comp, band=band, robust=True, boosted=True, alpha=0.05, lambdas=lambdas_w, d_inc=2, is_weekly=True),
        "SB-DEVA-P": run_sb_deva(Y, comp, robust=False, boosted=True, alpha=0.05, lambdas=lambdas_w, d_inc=2, is_weekly=True),
        "Seq-DEVA-R": run_sb_deva(Y, comp, band=band, robust=True, boosted=False, alpha=0.05, lambdas=lambdas_w, d_inc=2, is_weekly=True),
        "MS-DEVA-R": run_deva_v2(Y, comp, variant="MS-DEVA-R", scales=scales_w, alpha=0.05, band=band),
        "DEVA-1d-R": run_deva_v1(Y, comp, robust=True, band=band, alpha=0.05, W=4),
        "DEVA-1d-P": run_deva_v1(Y, comp, robust=False, alpha=0.05, W=4),
    }

    tuned = _tune_baselines_on_dev(
        Y, comp, events_dev, truth_dev, dev_start, dev_end,
        is_weekly=True, primary_h=2, horizons=(1, 2, 4), max_horizon=8, w_agg=2,
    )
    b1_out = run_b1_delay_naive(Y, comp, alpha=0.05, W=4)
    b2_out = run_b2_wait_maturity(Y, comp, band=band, alpha=0.05, min_delay=4, W_after=4)
    b7_out = run_b7_provisional_bh(Y, comp, alpha=0.05, is_weekly=True)

    print(
        f"Flu Dev selected -> B4 strict: {tuned['b4_strict'][0]}, B4 relaxed: {tuned['b4_relaxed'][0]}, "
        f"B4-Agg: {tuned['b4_agg_relaxed'][0]}, B3: {tuned['b3_best'][0]}, B5: {tuned['b5_best'][0]}, B6: {tuned['b6_best'][0]}",
        flush=True,
    )

    all_alm = {
        **{k: v["alarms"] for k, v in deva_cands.items()},
        "B1_naive": b1_out["alarms"],
        "B2_wait4w": b2_out["alarms"],
        "B3_cusum": tuned["b3_best"][2],
        "B4_strict": tuned["b4_strict"][2],
        "B4_relaxed": tuned["b4_relaxed"][2],
        "B4_Agg_relaxed": tuned["b4_agg_relaxed"][2],
        "B5_bodaDelay": tuned["b5_best"][2],
        "B6_nowcast_cusum": tuned["b6_best"][2],
        "B7_prov_bh": b7_out["alarms"],
    }

    print("Held-out SurvStat Influenza performance:", flush=True)
    ho_evals = {}
    for nm, alm in all_alm.items():
        ev_h = evaluate_detector(
            alm, events_ho, truth_ho, ho_start, ho_end, onset_start=ho_start, onset_end=ho_onset_end,
            horizons=(1, 2, 4), max_horizon=8,
        )
        ho_evals[nm] = ev_h
        print(
            f"  {nm:18s} det1w={ev_h['det_1']:.3f} det2w={ev_h['det_2']:.3f} det4w={ev_h['det_4']:.3f} "
            f"FDP={ev_h['fdp']:.3f} FAR={ev_h['far_outside']*100:.2f}% FA={ev_h['false_alarms']}/{ev_h['total_alarms']} "
            f"KM={ev_h['km_median_delay']}",
            flush=True,
        )

    paired = {}
    for focal in ("SB-DEVA-R", "SB-DEVA-P"):
        paired[focal] = {}
        for other in ("DEVA-1d-R", "DEVA-1d-P", "Seq-DEVA-R", "MS-DEVA-R", "B4_relaxed", "B4_Agg_relaxed", "B5_bodaDelay", "B3_cusum", "B6_nowcast_cusum", "B7_prov_bh", "B1_naive", "B2_wait4w"):
            paired[focal][other] = paired_comparison(ho_evals[focal], ho_evals[other], horizon=2, cluster_gap=6)

    e_fam_f = {"DEVA-1d-R", "DEVA-1d-P", "Seq-DEVA-R", "MS-DEVA-R"}
    c_fam_f = {"B4_relaxed", "B4_Agg_relaxed", "B5_bodaDelay", "B6_nowcast_cusum"}
    sec_list = []
    for other in ("DEVA-1d-R", "DEVA-1d-P", "Seq-DEVA-R", "MS-DEVA-R", "B4_relaxed", "B4_Agg_relaxed", "B5_bodaDelay", "B3_cusum", "B6_nowcast_cusum", "B7_prov_bh", "B1_naive", "B2_wait4w"):
        pc = paired["SB-DEVA-R"][other]
        fam = "evalue" if other in e_fam_f else ("classical" if other in c_fam_f else "exploratory")
        sec_list.append({"focal": "SB-DEVA-R", "other": other, "horizon": 2, "family": fam, "p_holm_fam": None, **pc})
    for fam_nm in ("evalue", "classical"):
        idxs = [k for k, x in enumerate(sec_list) if x["family"] == fam_nm]
        adjs = holm_bonferroni([sec_list[k]["p_wave_cluster"] for k in idxs])
        for k, pa in zip(idxs, adjs):
            sec_list[k]["p_holm_fam"] = pa

    frontier = {"SB-DEVA-R": [], "SB-DEVA-P": [], "MS-DEVA-R": [], "B4": [], "B4_Agg": [], "B5": []}
    for a in [0.005, 0.01, 0.025, 0.05, 0.10, 0.15]:
        for var, rob_f in [("SB-DEVA-R", True), ("SB-DEVA-P", False)]:
            if abs(a - 0.05) < 1e-8:
                ev = ho_evals[var]
            else:
                res = run_sb_deva(Y, comp, band=band if rob_f else None, robust=rob_f, boosted=True, alpha=a, lambdas=lambdas_w, d_inc=2, is_weekly=True)
                ev = evaluate_detector(res["alarms"], events_ho, truth_ho, ho_start, ho_end, ho_start, ho_onset_end, horizons=(1, 2, 4), max_horizon=8)
            frontier[var].append({"alpha": a, "det_2": ev["det_2"], "fdp": ev["fdp"], "far_outside": ev["far_outside"]})
        if abs(a - 0.05) < 1e-8:
            evm = ho_evals["MS-DEVA-R"]
        else:
            resm = run_deva_v2(Y, comp, variant="MS-DEVA-R", scales=scales_w, alpha=a, band=band)
            evm = evaluate_detector(resm["alarms"], events_ho, truth_ho, ho_start, ho_end, ho_start, ho_onset_end, horizons=(1, 2, 4), max_horizon=8)
        frontier["MS-DEVA-R"].append({"alpha": a, "det_2": evm["det_2"], "fdp": evm["fdp"], "far_outside": evm["far_outside"]})

    for a in tuned["b4_alphas"]:
        ev = evaluate_detector(run_b4_farrington(tuned["b4_pv"], alpha=a)["alarms"], events_ho, truth_ho, ho_start, ho_end, ho_start, ho_onset_end, horizons=(1, 2, 4), max_horizon=8)
        frontier["B4"].append({"alpha": a, "det_2": ev["det_2"], "fdp": ev["fdp"], "far_outside": ev["far_outside"]})
        eva = evaluate_detector(run_b4_farrington(tuned["b4_agg_pv"], alpha=a)["alarms"], events_ho, truth_ho, ho_start, ho_end, ho_start, ho_onset_end, horizons=(1, 2, 4), max_horizon=8)
        frontier["B4_Agg"].append({"alpha": a, "det_2": eva["det_2"], "fdp": eva["fdp"], "far_outside": eva["far_outside"]})

    b5_pv_ho = compute_b5_boda_pvalues(Y, comp, is_weekly=True)
    for thr in [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 2.5e-2, 5e-2]:
        ev5 = evaluate_detector(run_b5_boda(b5_pv_ho, thresh=thr)["alarms"], events_ho, truth_ho, ho_start, ho_end, ho_start, ho_onset_end, horizons=(1, 2, 4), max_horizon=8)
        frontier["B5"].append({"alpha": thr, "det_2": ev5["det_2"], "fdp": ev5["fdp"], "far_outside": ev5["far_outside"]})

    return {
        "b4_strict_selected": tuned["b4_strict"][0],
        "b4_relaxed_selected": tuned["b4_relaxed"][0],
        "b4_agg_selected": tuned["b4_agg_relaxed"][0],
        "b3_selected": tuned["b3_best"][0],
        "b5_selected": tuned["b5_best"][0],
        "b6_selected": tuned["b6_best"][0],
        "dev_b4_relaxed": tuned["b4_relaxed"][1],
        "dev_b4_agg_relaxed": tuned["b4_agg_relaxed"][1],
        "dev_b5": tuned["b5_best"][1],
        "heldout_evals": ho_evals,
        "paired": paired,
        "secondary": sec_list,
        "frontier": frontier,
        "n_ho_events": ho_evals["SB-DEVA-R"]["n_events"],
        "oob_diag": _compute_oob_diagnostic(Y, comp["pi_hat"], band, ho_start, ho_end, d_inc=2, d_mature=6, min_pooled_obs=30.0),
    }


STORED_ALARM_METHODS = {
    "SB-DEVA-R": "alarms_sbdeva_r",
    "SB-DEVA-P": "alarms_sbdeva_p",
    "DEVA-1d-R": "alarms_deva1d_r",
    "B4_strict": "alarms_b4_strict",
    "B4_relaxed": "alarms_b4_relaxed",
    "B5_bodaDelay": "alarms_b5",
}

PIPELINE_METHODS = [
    "SB-DEVA-R", "SB-DEVA-P", "Seq-DEVA-R", "MS-DEVA-R", "MS-DEVA-P",
    "DEVA-1d-R", "DEVA-1d-P", "B1_naive", "B2_wait28", "B3_cusum",
    "B4_strict", "B4_001", "B4_relaxed", "B4_Agg_strict", "B4_Agg_relaxed",
    "B5_bodaDelay", "B6_nowcast_cusum", "B7_prov_bh",
]


def compute_extra_metrics_from_arrays() -> dict:
    """Recompute episode/tolerance/cluster metrics from stored RKI alarms only.

    This avoids rerunning the full ``run_rki_study`` pipeline. Six methods have stored
    alarm arrays in ``empirical_rki_arrays.npz``; all others are reported as not covered.
    """
    arr_path = RES_DIR / "empirical_rki_arrays.npz"
    z = np.load(arr_path, allow_pickle=False)
    dates = z["dates"].astype(str)
    states = z["states"].astype(str)
    truth_ho = z["truth_ho"]
    K, T = truth_ho.shape
    ho_start = int(z["ho_start"][0])
    ho_end = int(z["ho_end"][0])
    ho_onset_end = int(z["ho_onset_end"][0])
    all_events = json.loads(str(z["events_json"][0]))
    ho_events = [e for e in all_events if ho_start <= e["onset_idx"] < ho_onset_end]

    missing = [m for m, key in STORED_ALARM_METHODS.items() if key not in z.files]
    if missing:
        raise KeyError(f"Missing stored alarm arrays for: {missing}")

    evals = {}
    episode_metrics = {}
    for name, key in STORED_ALARM_METHODS.items():
        alarms = z[key]
        evals[name] = evaluate_detector(
            alarms, ho_events, truth_ho, ho_start, ho_end,
            onset_start=ho_start, onset_end=ho_onset_end,
            horizons=(7, 14, 21), max_horizon=60, n_boot=1000,
        )
        episode_metrics[name] = evaluate_episode_metrics(
            alarms, ho_events, truth_ho, ho_start, ho_end, tolerance_pads=(7, 14)
        )

    method_metrics = {}
    for name in STORED_ALARM_METHODS:
        ev = evals[name]
        em = episode_metrics[name]
        method_metrics[name] = {
            "det_7": ev["det_7"],
            "det_14": ev["det_14"],
            "det_21": ev["det_21"],
            "n_events": ev["n_events"],
            "cell_fdp": ev["fdp"],
            "cell_fdp_ci": ev["fdp_ci"],
            "false_alarms": ev["false_alarms"],
            "total_alarms": ev["total_alarms"],
            "km_median_delay": ev["km_median_delay"],
            "episode_metrics": em,
        }

    paired = {}
    for other in STORED_ALARM_METHODS:
        if other == "SB-DEVA-R":
            continue
        paired[other] = paired_comparison(
            evals["SB-DEVA-R"], evals[other],
            horizon=14, cluster_gap=21, n_boot=1000, n_wave_boot=10000, seed=7,
        )

    first_pair = next(iter(paired.values()))
    cluster_sizes = first_pair["cluster_sizes"]
    kish = first_pair["kish_effective_clusters"]

    expected = {
        "SB-DEVA-R": (665, 31, 0.0466),
        "SB-DEVA-P": (710, 41, 0.0577),
        "DEVA-1d-R": (124, 8, 0.0645),
        "B4_strict": (518, 18, 0.0347),
        "B4_relaxed": (974, 59, 0.0606),
        "B5_bodaDelay": (866, 52, 0.0600),
    }
    review_rows = []
    for name, (exp_ep, exp_false, exp_fdp) in expected.items():
        em = episode_metrics[name]
        review_rows.append({
            "method": name,
            "expected_episodes": exp_ep,
            "recomputed_episodes": em["n_episodes"],
            "expected_false_episodes": exp_false,
            "recomputed_false_episodes": em["false_episodes"],
            "expected_episode_fdp": exp_fdp,
            "recomputed_episode_fdp": em["episode_fdp"],
            "match": bool(
                exp_ep == em["n_episodes"]
                and exp_false == em["false_episodes"]
                and abs(exp_fdp - em["episode_fdp"]) < 5e-5
            ),
        })
    cluster_expected = [16, 13, 13, 3, 1, 1, 1, 1, 1]
    reviewer_check = {
        "source": "Review R1/R2 expected Table 3 episode counts and cluster diagnostics",
        "rows": review_rows,
        "all_episode_rows_match": bool(all(r["match"] for r in review_rows)),
        "expected_cluster_sizes": cluster_expected,
        "recomputed_cluster_sizes": cluster_sizes,
        "cluster_sizes_match": bool(sorted(cluster_expected) == sorted(cluster_sizes)),
        "expected_kish_effective_clusters": 4.1,
        "recomputed_kish_effective_clusters": kish,
        "kish_match_1dp": bool(abs(kish - 4.1) < 0.05),
    }

    low_count_year = None
    rki_json_path = RES_DIR / "empirical_rki.json"
    if rki_json_path.exists():
        rki_json = json.loads(rki_json_path.read_text(encoding="utf-8"))
        for row in rki_json.get("sensitivity", []):
            if row.get("label") == "Onsets 2024":
                low_count_year = {
                    "label": row["label"],
                    "events": row["events"],
                    "methods": {
                        m: row[m]
                        for m in ("SB-DEVA-R", "SB-DEVA-P", "B4_strict", "B4_relaxed", "B4_Agg_relaxed", "B5_bodaDelay")
                        if m in row
                    },
                    "source": "experiment/results/empirical_rki.json:sensitivity[Onsets 2024]",
                    "note": (
                        "Low-count year: 14-day detection uses full event follow-up; "
                        "FDP is computed strictly within 2024."
                    ),
                }
                break

    return {
        "dataset": "RKI COVID-19",
        "generated_by": "experiment/code/run_empirical.py --extra-from-arrays",
        "source_arrays": "experiment/results/empirical_rki_arrays.npz",
        "heldout_window": {
            "start_idx": ho_start,
            "end_idx": ho_end,
            "onset_end_idx": ho_onset_end,
            "start_date": str(dates[ho_start]),
            "end_date": str(dates[min(ho_end - 1, T - 1)]),
            "onset_end_date": str(dates[min(ho_onset_end - 1, T - 1)]),
        },
        "n_states": int(K),
        "n_events": int(len(ho_events)),
        "methods_covered": list(STORED_ALARM_METHODS.keys()),
        "methods_not_covered": [m for m in PIPELINE_METHODS if m not in STORED_ALARM_METHODS],
        "episode_definitions": {
            "episode": "maximal contiguous run of alarm cells within the held-out window, per state",
            "episode_fdp": "false episodes / all episodes; false means no overlap with any true event interval",
            "alarm_persistence": "total alarm cells / number of episodes",
            "tolerance_fdp": "truth intervals padded by 7 or 14 days before onset and after end; cell- and episode-level",
            "cluster": f"onset wave cluster with {21}-day gap",
        },
        "method_metrics": method_metrics,
        "clusters": {
            "gap_days": 21,
            "sizes": cluster_sizes,
            "n_clusters": first_pair["n_wave_clusters"],
            "kish_effective_clusters": kish,
        },
        "paired_vs_sb_deva_r": paired,
        "low_count_year": low_count_year,
        "reviewer_check": reviewer_check,
        "reproduction": "cd experiment/code && python run_empirical.py --extra-from-arrays",
    }


if __name__ == "__main__":
    RES_DIR.mkdir(parents=True, exist_ok=True)
    if "--extra-from-arrays" in sys.argv:
        extra = compute_extra_metrics_from_arrays()
        out_path = RES_DIR / "empirical_rki_metrics_extra.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(_clean_json(extra), f, indent=2)
        print(f"Wrote {out_path} without rerunning the full pipeline.", flush=True)
        raise SystemExit(0)
    t0 = time.perf_counter()
    rki_res = run_rki_study()
    flu_res = run_influenza_study()
    with open(RES_DIR / "empirical_rki.json", "w", encoding="utf-8") as f:
        json.dump(_clean_json(rki_res), f, indent=2)
    with open(RES_DIR / "empirical_influenza.json", "w", encoding="utf-8") as f:
        json.dump(_clean_json(flu_res), f, indent=2)
    print(f"\nCompleted full leak-free SB-DEVA empirical pipeline in {time.perf_counter() - t0:.1f}s", flush=True)
