"""2xN Reporting-Calendar Factorial & Matched-FDR Frontier Experiments (Route 1 + Route 3).

1. Real panels (RKI COVID-19 daily, SurvStat Influenza weekly):
   - 2xN factorial (Calendar OFF vs ON) across {B4, B4-Agg, B5, B7, B8, SR-e-detector, e-d-BH (beta=0.01), SB-DEVA-R v2}.
   - Shape-vs-calendar ablations (v2 with v1 shape; v1 with v2 calendar) and boost status counts.
   - Quiet-cell FDR/FAR comparison across {SB-DEVA-R v2, e-d-BH (beta=0.01), SR-e-detector}.
   - Full parameter frontiers (det vs FAR / FA per panel-year) for all methods with Calendar ON (and OFF for classical).
   - Episode-level precision/recall (+-7d/14d tolerance) and label-free total alarms/panel-year.

2. K=50 Mixed null/non-null panels (60 reps):
   - Closure mixed panel S10_closure_r5_k0_80 (Sun/Mon closed + Tue backlog, r=5, K0/K=0.80): full 2xN factorial.
   - Non-closure cells r in {2, 5, 20} at K0/K=0.80: matched-FDR frontier (det_14 & eop_open vs per_day_fdr_dgp) across
     full beta/alpha/tau grids for e-value arms and classical threshold grids (Calendar ON/OFF), plus per-cell 5%-FWER/FDR
     recalibration of classical comparators.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from ..baselines.calendar_wrappers import (
    alarms_from_bundle,
    calendar_components,
    compute_classical_pvalues_bundle,
    run_b7_cal,
)
from ..baselines.classical import (
    compute_b4_agg_pvalues,
    compute_b4_pvalues,
    compute_b5_nbexc_pvalues,
    run_b4_farrington,
    run_b5_nbexc,
    run_b7_provisional_bh,
)
from ..baselines.nowcast import compute_b8_pvalues, run_b8_bayes_nowcast
from ..baselines.tuning import select_best_operating_point, tune_baselines_on_dev
from ..config import config_from_dict, load_primary_config, weekly_variant
from ..detectors.online import restarted_ed_bh, sr_e_detector
from ..detectors.sb_deva import CalibSpec, run_sbdeva_config
from ..evaluation.metrics import evaluate_detector
from ..evaluation.revision_stats import (block_bootstrap_rate_ci, crossfit_select, det_window, mean_se, paired_diff,
                                         poisson_rate_ci)
from ..evaluation.surveillance import (
    alarm_timing,
    false_alarm_episodes,
    false_alarm_rate_per_year,
    quiet_cells,
    rates_by_weekday,
)
from ..nuisance.components import estimate_causal_components
from ..paths import RESULTS_DIR, results_path
from ..simulation.dgp import EVAL_START, generate_triangle
from ..simulation.runner import calibrate_classical
from ..simulation.scenarios import SCENARIOS
from ..utils.jsonio import clean, dump_json
from ..utils.parallel import _init_worker, read_jsonl
from ..utils.provenance import provenance, require_clean_tree
from .common import LEGACY_SIM, load_influenza, load_rki, weekday_index
from .seeds import SEED_FORMULA, factorial_seed
from .empirical import ALPHA_GRID, QUIET_L, _panel_setup, _strip
from .empirical import quiet_steps

BETA_GRID = (0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10)
ARL_GRID = (5.0, 10.0, 20.0, 40.0, 80.0, 160.0)
B4_ALPHA_GRID = (1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2.5e-2, 5e-2, 0.1)
B5_THR_GRID = (1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 2.5e-2, 5e-2)
B7_ALPHA_GRID = (0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20)


def _episode_pr(alarms: np.ndarray, events: list, truth: np.ndarray, s_lo: int, s_hi: int,
                merge_gap: int, tol: int) -> dict:
    """Episode-level precision/recall treating alarms within [onset - tol, end] as matched detections."""
    a = np.asarray(alarms[:, s_lo:s_hi], dtype=bool)
    K = a.shape[0]
    ep_matches = 0
    total_ep = 0
    by_state: dict[int, list] = {}
    for ev in events:
        if s_lo <= ev["onset_idx"] < s_hi:
            by_state.setdefault(ev["state_idx"], []).append(ev)

    for i in range(K):
        idx = np.flatnonzero(a[i])
        if idx.size == 0:
            continue
        starts, ends = [int(idx[0])], []
        for prev, cur in zip(idx[:-1], idx[1:]):
            if cur - prev > merge_gap + 1:
                ends.append(int(prev) + 1)
                starts.append(int(cur))
        ends.append(int(idx[-1]) + 1)
        evs_i = by_state.get(i, [])
        for lo, hi in zip(starts, ends):
            total_ep += 1
            glo, ghi = s_lo + lo, s_lo + hi
            matched = bool(truth[i, glo:ghi].any()) or any(
                max(glo, ev["onset_idx"] - tol) < min(ghi, ev["end_idx"] + 1) for ev in evs_i
            )
            if matched:
                ep_matches += 1
    det_hits = 0
    n_ev = 0
    for ev in events:
        if s_lo <= ev["onset_idx"] < s_hi:
            n_ev += 1
            w0 = max(s_lo, ev["onset_idx"] - tol)
            w1 = min(s_hi, ev["onset_idx"] + tol + 1)
            if alarms[ev["state_idx"], w0:w1].any():
                det_hits += 1
    return {
        "episode_precision": float(ep_matches / total_ep) if total_ep > 0 else 1.0,
        "episode_recall_tol": float(det_hits / n_ev) if n_ev > 0 else 0.0,
        "total_episodes": int(total_ep),
        "matched_episodes": int(ep_matches),
        "tol": int(tol),
    }


def _summarize_real(alm: np.ndarray, S: dict, P: dict, wd: np.ndarray, weekly: bool,
                    quiet: dict, truth_all: np.ndarray) -> dict:
    ds, de, he, oe = P["dev_start"], P["dev_end"], P["ho_end"], P["onset_end"]
    ev_d = evaluate_detector(alm, S["ev_dev"], S["truth_dev"], ds, de, onset_start=ds, onset_end=ds + (de - ds),
                             horizons=S["horizons"], max_horizon=S["max_h"], n_boot=0)
    ev_h = evaluate_detector(alm, S["ev_ho"], S["truth_ho"], de, he, onset_start=de, onset_end=oe,
                             horizons=S["horizons"], max_horizon=S["max_h"], n_boot=0)
    fyr = false_alarm_rate_per_year(alm, S["truth_ho"], de, he, S["days_per_year"])
    ep = false_alarm_episodes(alm, S["truth_ho"], de, he, S["days_per_year"], merge_gap=0 if weekly else 2)
    years = max(he - de, 1) / S["days_per_year"]
    tot_alarms_yr = float(alm[:, de:he].sum() / years)
    epr = _episode_pr(alm, S["ev_ho"], S["truth_ho"], de, oe, merge_gap=0 if weekly else 2,
                      tol=1 if weekly else 7)
    qs = {}
    for L, q in quiet.items():
        sel = q[:, de:he]
        a = alm[:, de:he]
        rej = a.sum(axis=0)
        fa_q = (a & sel).sum(axis=0)
        qs[L] = {
            "n_cells": int(sel.sum()),
            "false_alarms": int((a & sel).sum()),
            "far": float((a & sel).sum() / max(sel.sum(), 1)),
            "mean_fdp_quiet": float(np.mean(np.where(rej > 0, fa_q / np.maximum(rej, 1), 0.0))),
        }
    # r3, P2-4: uncertainty of the extrapolated false-alarm rate (exact Poisson on the count; moving-block
    # bootstrap with 28-day / 4-week blocks on the per-step counts) and the per-step counts themselves, so that
    # ratios between procedures can be resampled jointly.
    fa_daily = (alm[:, de:he] & ~S["truth_ho"][:, de:he]).sum(axis=0).astype(int)
    out = {
        "dev": _strip(ev_d),
        "heldout": _strip(ev_h),
        "fa_count": int(fyr["false_alarms"]),
        "fa_years": float(fyr["years"]),
        "fa_per_year_ci_poisson": poisson_rate_ci(int(fyr["false_alarms"]), float(fyr["years"])),
        "fa_per_year_ci_block": block_bootstrap_rate_ci(fa_daily, float(fyr["years"]), block=4 if weekly else 28),
        "fa_daily_ho": fa_daily.tolist(),
        "fa_per_year": fyr["per_panel_year"],
        "episodes_per_year": ep["false_episodes_per_panel_year"],
        "total_alarms_per_year": tot_alarms_yr,
        "episode_metrics": epr,
        "quiet_subsets": qs,
    }
    if not weekly:
        out["heldout_far_by_weekday"] = rates_by_weekday(alm, S["truth_ho"], de, he, wd)
    return out


def eval_real_factorial(P: dict, weekly: bool, primary, legacy) -> dict:
    S = _panel_setup(P, weekly)
    Y, K, T = P["Y"], S["K"], S["T"]
    ds, de, he = P["dev_start"], P["dev_end"], P["ho_end"]
    wd = weekday_index(P["dates"]) if not weekly else np.zeros(T, dtype=int)
    calib = CalibSpec(ds, de, use_cells=~S["truth_dev"])
    prim = weekly_variant(primary) if weekly else primary
    leg = weekly_variant(legacy).with_(kernel="legacy_065_035", band_mode="legacy_pi", cap=5000.0) if weekly else legacy
    start = 6 if weekly else 35
    arl_def = 52.0 if weekly else 20.0

    comp = estimate_causal_components(Y, scales=S["scales"], is_weekly=weekly)
    comp_cal, skip_cal = calendar_components(Y, comp, d_inc=prim.d_inc, is_weekly=weekly)
    bun_off = compute_classical_pvalues_bundle(Y, comp, calendar=False, is_weekly=weekly, w_agg=S["w_agg"])
    bun_on = compute_classical_pvalues_bundle(Y, comp, calendar=True, is_weekly=weekly, w_agg=S["w_agg"],
                                              comp_cal=comp_cal, skip=skip_cal)

    truth_all = S["truth_dev"] | S["truth_ho"]
    quiet = {L: quiet_cells(truth_all, quiet_steps(L, weekly), de, he) for L in QUIET_L}

    # Tune classical thresholds separately under Calendar OFF and Calendar ON (FDP <= 7% rule)
    def _tune(bun):
        sel = {}
        for m, grid_vals in [
            ("B4_farrington", B4_ALPHA_GRID),
            ("B4_Agg", B4_ALPHA_GRID),
            ("B5_nbexc", B5_THR_GRID),
            ("B8_bayes_nowcast", B4_ALPHA_GRID),
        ]:
            ev_list = []
            for v in grid_vals:
                alm = alarms_from_bundle(bun, m, v, Y, is_weekly=weekly)
                evd = evaluate_detector(alm, S["ev_dev"], S["truth_dev"], ds, de, horizons=S["horizons"], max_horizon=S["max_h"])
                ev_list.append((f"{v}", evd, alm))
            lbl, _, _ = select_best_operating_point(ev_list, max_fdp=0.07, primary_h=S["primary_h"])
            sel[m] = float(lbl)
        return sel

    thr_off = _tune(bun_off)
    thr_on = _tune(bun_on)

    # E-value front-end ON vs OFF
    cfg_on = prim
    cfg_off = prim.with_(name="v2_cal_off", delay_model="legacy", closed_day_skip=False)
    v2_on = run_sbdeva_config(Y, comp, cfg_on, calib, is_weekly=weekly)
    v2_off = run_sbdeva_config(Y, comp, cfg_off, calib, is_weekly=weekly)
    e_on, skip_on = v2_on["e_step"], v2_on["closed"]
    e_off, skip_off = v2_off["e_step"], v2_off["closed"]

    factorial = {"cal_off": {}, "cal_on": {}, "cal_on_fixed_off_thr": {}}
    # Classical in 2xN
    for m in ("B4_farrington", "B4_Agg", "B5_nbexc", "B8_bayes_nowcast"):
        a_off = alarms_from_bundle(bun_off, m, thr_off[m], Y, is_weekly=weekly)
        a_on_same = alarms_from_bundle(bun_on, m, thr_off[m], Y, is_weekly=weekly)
        a_on_retuned = alarms_from_bundle(bun_on, m, thr_on[m], Y, is_weekly=weekly)
        factorial["cal_off"][m] = {"setting": thr_off[m], **_summarize_real(a_off, S, P, wd, weekly, quiet, truth_all)}
        factorial["cal_on_fixed_off_thr"][m] = {"setting": thr_off[m], **_summarize_real(a_on_same, S, P, wd, weekly, quiet, truth_all)}
        factorial["cal_on"][m] = {"setting": thr_on[m], **_summarize_real(a_on_retuned, S, P, wd, weekly, quiet, truth_all)}

    a_b7_off = alarms_from_bundle(bun_off, "B7_prov_bh", 0.05, Y, is_weekly=weekly)
    a_b7_on = alarms_from_bundle(bun_on, "B7_prov_bh", 0.05, Y, is_weekly=weekly)
    factorial["cal_off"]["B7_prov_bh"] = {"setting": 0.05, **_summarize_real(a_b7_off, S, P, wd, weekly, quiet, truth_all)}
    factorial["cal_on"]["B7_prov_bh"] = {"setting": 0.05, **_summarize_real(a_b7_on, S, P, wd, weekly, quiet, truth_all)}

    # E-value detectors in 2xN
    factorial["cal_off"]["SR-e-detector"] = {
        "setting": 2.0 * K * arl_def,
        **_summarize_real(sr_e_detector(e_off, threshold=2.0 * K * arl_def, start_idx=start, skip=skip_off)["alarms"],
                          S, P, wd, weekly, quiet, truth_all),
    }
    factorial["cal_on"]["SR-e-detector"] = {
        "setting": 2.0 * K * arl_def,
        **_summarize_real(sr_e_detector(e_on, threshold=2.0 * K * arl_def, start_idx=start, skip=skip_on)["alarms"],
                          S, P, wd, weekly, quiet, truth_all),
    }
    factorial["cal_off"]["e-d-BH (beta=0.01)"] = {
        "setting": 0.01,
        **_summarize_real(restarted_ed_bh(e_off, beta=0.01, start_idx=start, skip=skip_off)["alarms"],
                          S, P, wd, weekly, quiet, truth_all),
    }
    factorial["cal_on"]["e-d-BH (beta=0.01)"] = {
        "setting": 0.01,
        **_summarize_real(restarted_ed_bh(e_on, beta=0.01, start_idx=start, skip=skip_on)["alarms"],
                          S, P, wd, weekly, quiet, truth_all),
    }
    factorial["cal_off"]["SB-DEVA-R v2"] = {
        "setting": 0.05,
        **_summarize_real(v2_off["alarms"], S, P, wd, weekly, quiet, truth_all),
    }
    factorial["cal_on"]["SB-DEVA-R v2"] = {
        "setting": 0.05,
        "boost_status_counts": (v2_on.get("boost_violation") or {}).get("status_counts", {}),
        **_summarize_real(v2_on["alarms"], S, P, wd, weekly, quiet, truth_all),
    }

    # M5 shape-vs-calendar ablations
    v2_v1shape = run_sbdeva_config(Y, comp, prim.with_(name="v2_v1shape", kernel="legacy_065_035"), calib, is_weekly=weekly)
    v1_cal = run_sbdeva_config(Y, comp, leg.with_(name="v1_cal", delay_model="weekday", closed_day_skip=True),
                               calib, is_weekly=weekly)
    v1_base = run_sbdeva_config(Y, comp, leg, calib, is_weekly=weekly)
    ablations = {
        "v1 (legacy)": _summarize_real(v1_base["alarms"], S, P, wd, weekly, quiet, truth_all),
        "v1 (v2 calendar)": _summarize_real(v1_cal["alarms"], S, P, wd, weekly, quiet, truth_all),
        "v2 (v1 shape)": _summarize_real(v2_v1shape["alarms"], S, P, wd, weekly, quiet, truth_all),
        "v2 (locked)": _summarize_real(v2_on["alarms"], S, P, wd, weekly, quiet, truth_all),
    }

    # Full operating frontiers (Calendar ON)
    frontiers = {"SB-DEVA-R v2": [], "e-d-BH": [], "SR-e-detector": [],
                 "B4_cal": [], "B5_cal": [], "B7_cal": [], "B8_cal": []}
    for a in ALPHA_GRID:
        alm = run_sbdeva_config(Y, comp, prim.with_(alpha=a, track_boost=False), calib, is_weekly=weekly)["alarms"]
        frontiers["SB-DEVA-R v2"].append({"setting": a, **_summarize_real(alm, S, P, wd, weekly, quiet, truth_all)})
    for b in BETA_GRID:
        alm = restarted_ed_bh(e_on, beta=b, start_idx=start, skip=skip_on)["alarms"]
        frontiers["e-d-BH"].append({"setting": b, **_summarize_real(alm, S, P, wd, weekly, quiet, truth_all)})
    for arl in ARL_GRID:
        alm = sr_e_detector(e_on, threshold=2.0 * K * arl, start_idx=start, skip=skip_on)["alarms"]
        frontiers["SR-e-detector"].append({"setting": arl, **_summarize_real(alm, S, P, wd, weekly, quiet, truth_all)})
    for a in B4_ALPHA_GRID:
        frontiers["B4_cal"].append({"setting": a, **_summarize_real(alarms_from_bundle(bun_on, "B4_farrington", a, Y, is_weekly=weekly),
                                                                     S, P, wd, weekly, quiet, truth_all)})
        frontiers["B8_cal"].append({"setting": a, **_summarize_real(alarms_from_bundle(bun_on, "B8_bayes_nowcast", a, Y, is_weekly=weekly),
                                                                     S, P, wd, weekly, quiet, truth_all)})
    for thr in B5_THR_GRID:
        frontiers["B5_cal"].append({"setting": thr, **_summarize_real(alarms_from_bundle(bun_on, "B5_nbexc", thr, Y, is_weekly=weekly),
                                                                      S, P, wd, weekly, quiet, truth_all)})
    for a in B7_ALPHA_GRID:
        frontiers["B7_cal"].append({"setting": a, **_summarize_real(alarms_from_bundle(bun_on, "B7_prov_bh", a, Y, is_weekly=weekly),
                                                                     S, P, wd, weekly, quiet, truth_all)})

    return {"factorial": factorial, "shape_ablations": ablations, "frontiers": frontiers}


# ----------------------------------------------------------------------------------------------
# Mixed K=50 panels: S10 closure 2xN factorial + Matched-FDR frontier + per-cell recalibration
# ----------------------------------------------------------------------------------------------
def _gen_mixed_panel(seed: int, K: int, k_null: int, r_true: float, closed_wd=None, T: int = 420):
    rng_null = np.random.default_rng(seed)
    Y0, fc0, dates, _, _ = generate_triangle(rng_null, K=K, T=T, D=41, r_true=r_true, n_waves=0,
                                             delay_kind="ref", closed_weekdays=closed_wd)
    rng_alt = np.random.default_rng(seed + 500000)
    Y1, fc1, _, ev1, tru1 = generate_triangle(rng_alt, K=K, T=T, D=41, r_true=r_true, n_waves=4,
                                              delay_kind="ref", closed_weekdays=closed_wd)
    Y, fc = Y0.copy(), fc0.copy()
    Y[k_null:], fc[k_null:] = Y1[k_null:], fc1[k_null:]
    truth = np.zeros((K, T), dtype=bool)
    truth[k_null:] = tru1[k_null:]
    events = [ev for ev in ev1 if ev["state_idx"] >= k_null]
    null_mask = np.zeros(K, dtype=bool)
    null_mask[:k_null] = True
    return Y, fc, dates, events, truth, null_mask


def _open_stats(fdp: np.ndarray, fa_null: np.ndarray, skip: np.ndarray | None, es: int, T: int) -> dict:
    """Open-day denominators for one closed-day mask (None = every evaluation day is open)."""
    op = np.ones(T - es, dtype=bool) if skip is None else ~np.asarray(skip, dtype=bool)[es:T]
    n_open = int(op.sum())
    return {
        "fdr_open": float(fdp[op].mean()) if n_open else 0.0,
        "fwer_open": float((fa_null[op] > 0).mean()) if n_open else 0.0,
        "eop": float(fa_null.sum() / max(n_open, 1)),
        "n_open": n_open,
        "null_alarms_closed_days": int(fa_null[~op].sum()),
    }


def _score_mixed(alm: np.ndarray, null_mask: np.ndarray, events: list, truth: np.ndarray, es: int, T: int,
                 skip: np.ndarray | None, alt_skips: dict | None = None) -> dict:
    """Score one alarm matrix on a DGP-fixed mixed panel.

    Revision r3 (P2-2, S-07): ``skip`` is the closed-day mask that defines the open-day denominators
    (``fdr_open``, ``fwer_open``, ``eop`` = null alarms over *all* evaluation days divided by the number of open
    days).  Callers pass the *same* mask for every procedure of a comparison block, so EOP/FWER_open are on a
    common denominator.  ``fdr`` keeps the manuscript definition (average FDP over every calendar day of the
    evaluation window, closed days contributing FDP = 0); ``fdr_open`` averages over open days only.  Each entry of
    ``alt_skips`` adds the same open-day statistics under another mask with the suffix ``__<name>``.
    """
    aw = alm[:, es:T]
    fa_null = aw[null_mask].sum(axis=0)
    tot_rej = aw.sum(axis=0)
    fdp = np.where(tot_rej > 0, fa_null / np.maximum(tot_rej, 1), 0.0)
    out = {"fdr": float(fdp.mean()), "fwer_all": float((fa_null > 0).mean())}
    out.update(_open_stats(fdp, fa_null, skip, es, T))
    for nm, sk in (alt_skips or {}).items():
        for k, v in _open_stats(fdp, fa_null, sk, es, T).items():
            out[f"{k}__{nm}"] = v
    ev = evaluate_detector(alm, events, truth, es, T, onset_start=es, onset_end=T - 25, horizons=(14,), n_boot=0)
    out["det_14"] = ev["det_14"]
    # S-11 sensitivity: alarms in the week before onset also count as detection
    out["det_14_early7"] = det_window(alm, events, es, T - 25, lo=-7, hi=14, win_start=es)
    return out


def _eval_mixed_frontier_rep(task: dict) -> dict:
    seed, K, k_null, r_true = task["seed"], task["K"], task["k_null"], task["r_true"]
    closed_wd = tuple(task["closed_wd"]) if task["closed_wd"] else None
    T, es = 420, EVAL_START
    v2_cfg = config_from_dict(task["v2_cfg"])
    th = task["thresholds"]

    Y, fc, dates, events, truth, null_mask = _gen_mixed_panel(seed, K, k_null, r_true, closed_wd=closed_wd, T=T)
    comp = estimate_causal_components(Y)
    comp_cal, skip_cal = calendar_components(Y, comp, d_inc=v2_cfg.d_inc, is_weekly=False)
    bun_off = compute_classical_pvalues_bundle(Y, comp, calendar=False, is_weekly=False, w_agg=7)
    bun_on = compute_classical_pvalues_bundle(Y, comp, calendar=True, is_weekly=False, w_agg=7,
                                              comp_cal=comp_cal, skip=skip_cal)

    # E-value engine (Calendar ON and, if closure scenario, Calendar OFF)
    out_on = run_sbdeva_config(Y, comp, v2_cfg.with_(track_boost=False), CalibSpec(35, es))
    e_on, skip_on = out_on["e_step"], out_on["closed"]
    out = {"key": task["key"], "cell": task["cell"], "seed": seed, "factorial": {}, "frontier": {}}
    # Denominator masks (r3, P2-2): primary = the calendar front-end's causal closed-day mask ``skip_cal``,
    # shared by every procedure of a block; alternatives recorded for transparency.
    dgp_closed = np.isin(np.arange(T) % 7, list(closed_wd)) if closed_wd else np.zeros(T, dtype=bool)
    alt = {"engine": skip_on, "dgp": dgp_closed, "alldays": None}
    out["mask_agreement"] = {
        "skip_cal_vs_dgp": int(np.sum(skip_cal[es:T] != dgp_closed[es:T])),
        "skip_on_vs_dgp": int(np.sum(np.asarray(skip_on)[es:T] != dgp_closed[es:T])),
        "n_closed_dgp": int(dgp_closed[es:T].sum()),
    }

    if task.get("run_factorial", False):
        cfg_off = v2_cfg.with_(name="v2_off", delay_model="legacy", closed_day_skip=False, track_boost=False)
        out_off = run_sbdeva_config(Y, comp, cfg_off, CalibSpec(35, es))
        e_off = out_off["e_step"]
        for cal_lbl, bun, e_arr, sk, v2_a in [
            ("cal_off", bun_off, e_off, None, out_off["alarms"]),
            ("cal_on", bun_on, e_on, skip_on, out_on["alarms"]),
        ]:
            # Same denominator mask for the five classical rows and the three e-value rows of the block: the
            # block compares procedures, not calendars (before r3 classical rows used all days under Calendar OFF
            # while e-value rows used the engine's open days).
            d = {}
            for m, s_val in [("B4_farrington", th["b4_alpha"]), ("B4_Agg", th["b4_agg_alpha"]),
                             ("B5_nbexc", th["b5_thr"]), ("B7_prov_bh", 0.05), ("B8_bayes_nowcast", th["b8_alpha"])]:
                alm = alarms_from_bundle(bun, m, s_val, Y)
                d[m] = _score_mixed(alm, null_mask, events, truth, es, T, skip_cal, alt)
            d["SR-e-detector"] = _score_mixed(sr_e_detector(e_arr, threshold=2.0 * K * 20.0, start_idx=es, skip=sk)["alarms"],
                                              null_mask, events, truth, es, T, skip_cal, alt)
            d["e-d-BH (beta=0.01)"] = _score_mixed(restarted_ed_bh(e_arr, beta=0.01, start_idx=es, skip=sk)["alarms"],
                                                   null_mask, events, truth, es, T, skip_cal, alt)
            d["SB-DEVA-R v2"] = _score_mixed(v2_a, null_mask, events, truth, es, T, skip_cal, alt)
            out["factorial"][cal_lbl] = d

    if task.get("run_frontier", False):
        fr: dict = {"SB-DEVA-R v2": [], "e-d-BH": [], "SR-e-detector": [],
                    "B4_cal": [], "B4_Agg_cal": [], "B5_cal": [], "B7_cal": [], "B8_cal": [],
                    "B4_off": [], "B5_off": [], "B8_off": []}
        for a in (0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20):
            alm = out_on["alarms"] if abs(a - 0.05) < 1e-12 else run_sbdeva_config(
                Y, comp, v2_cfg.with_(alpha=a, track_boost=False), CalibSpec(35, es))["alarms"]
            fr["SB-DEVA-R v2"].append({"setting": a, **_score_mixed(alm, null_mask, events, truth, es, T, skip_cal)})
        for b in BETA_GRID:
            alm = restarted_ed_bh(e_on, beta=b, start_idx=es, skip=skip_on)["alarms"]
            fr["e-d-BH"].append({"setting": b, **_score_mixed(alm, null_mask, events, truth, es, T, skip_cal)})
        for arl in ARL_GRID:
            alm = sr_e_detector(e_on, threshold=2.0 * K * arl, start_idx=es, skip=skip_on)["alarms"]
            fr["SR-e-detector"].append({"setting": arl, **_score_mixed(alm, null_mask, events, truth, es, T, skip_cal)})
        for a in B4_ALPHA_GRID:
            fr["B4_cal"].append({"setting": a, **_score_mixed(alarms_from_bundle(bun_on, "B4_farrington", a, Y),
                                                               null_mask, events, truth, es, T, skip_cal)})
            fr["B4_Agg_cal"].append({"setting": a, **_score_mixed(alarms_from_bundle(bun_on, "B4_Agg", a, Y),
                                                                   null_mask, events, truth, es, T, skip_cal)})
            fr["B8_cal"].append({"setting": a, **_score_mixed(alarms_from_bundle(bun_on, "B8_bayes_nowcast", a, Y),
                                                               null_mask, events, truth, es, T, skip_cal)})
            fr["B4_off"].append({"setting": a, **_score_mixed(alarms_from_bundle(bun_off, "B4_farrington", a, Y),
                                                               null_mask, events, truth, es, T, skip_cal)})
            fr["B8_off"].append({"setting": a, **_score_mixed(alarms_from_bundle(bun_off, "B8_bayes_nowcast", a, Y),
                                                               null_mask, events, truth, es, T, skip_cal)})
        for thr in B5_THR_GRID:
            fr["B5_cal"].append({"setting": thr, **_score_mixed(alarms_from_bundle(bun_on, "B5_nbexc", thr, Y),
                                                                 null_mask, events, truth, es, T, skip_cal)})
            fr["B5_off"].append({"setting": thr, **_score_mixed(alarms_from_bundle(bun_off, "B5_nbexc", thr, Y),
                                                                 null_mask, events, truth, es, T, skip_cal)})
        for a in B7_ALPHA_GRID:
            fr["B7_cal"].append({"setting": a, **_score_mixed(alarms_from_bundle(bun_on, "B7_prov_bh", a, Y),
                                                               null_mask, events, truth, es, T, skip_cal)})
        out["frontier"] = fr
    return out


def _rep_of(row: dict) -> int:
    return int(str(row["key"]).rsplit("__", 1)[1])


_FR_KEYS = ("fdr", "fdr_open", "fwer_all", "fwer_open", "eop", "det_14", "det_14_early7")


def _aggregate_mixed(rows: list, tasks: list) -> dict:
    """Means and Monte Carlo SEs per cell (r3: SEs for det_14, FDR, EOP; S-10), in-sample ("oracle") per-cell
    recalibration as published, plus split-half cross-fitted recalibration (P3-6) and replicate-paired
    differences between the e-value arms at the recalibrated points."""
    by_cell = {}
    for row in rows:
        by_cell.setdefault(row["cell"], []).append(row)
    res = {}
    for cell, c_rows in by_cell.items():
        c_rows = sorted(c_rows, key=_rep_of)
        reps = [_rep_of(r) for r in c_rows]
        cd = {"reps": len(c_rows), "seeds": [int(r["seed"]) for r in c_rows if "seed" in r]}
        if c_rows[0].get("mask_agreement"):
            cd["mask_agreement"] = {k: float(np.mean([r["mask_agreement"][k] for r in c_rows]))
                                    for k in c_rows[0]["mask_agreement"]}
        if c_rows[0]["factorial"]:
            cd["factorial"] = {}
            for cal_lbl in ("cal_off", "cal_on"):
                cd["factorial"][cal_lbl] = {}
                for m in c_rows[0]["factorial"][cal_lbl]:
                    vals = [r["factorial"][cal_lbl][m] for r in c_rows]
                    agg = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
                    for k in ("fdr", "fdr_open", "eop", "det_14", "fwer_open", "fwer_all"):
                        agg[f"{k}_se"] = mean_se([v[k] for v in vals])[1]
                    cd["factorial"][cal_lbl][m] = agg
        if c_rows[0]["frontier"]:
            cd["frontier"] = {}
            for m, pts0 in c_rows[0]["frontier"].items():
                agg_pts = []
                for idx in range(len(pts0)):
                    vals = [r["frontier"][m][idx] for r in c_rows]
                    pt = {"setting": pts0[idx]["setting"]}
                    for k in _FR_KEYS:
                        pt[k], pt[f"{k}_se"] = mean_se([v[k] for v in vals])
                    agg_pts.append(pt)
                cd["frontier"][m] = agg_pts
            # Per-cell M4(a) recalibration exactly as published: best grid point with realized FDR <= 4.0%
            # (alpha*K0/K) or H0-FWER <= 5.0%, selected and reported on the SAME replicates (in-sample oracle).
            cd["recalibrated_at_4pct_fdr"] = {}
            cd["recalibrated_at_5pct_fwer"] = {}
            for m, pts in cd["frontier"].items():
                elig_fdr = [p for p in pts if p["fdr"] <= 0.040 + 1e-12]
                if elig_fdr:
                    cd["recalibrated_at_4pct_fdr"][m] = max(elig_fdr, key=lambda p: (p["det_14"], p["fdr"]))
                elig_fw = [p for p in pts if p["fwer_all"] <= 0.050 + 1e-12]
                if elig_fw:
                    cd["recalibrated_at_5pct_fwer"][m] = max(elig_fw, key=lambda p: (p["det_14"], p["fwer_all"]))
            # P3-6: split-half cross-fitting (select on one half of the replicates, evaluate on the other, average)
            half = len(reps) // 2
            ra, rb = reps[:half], reps[half:]
            cd["crossfit_halves"] = {"fit_a_reps": [ra[0], ra[-1]] if ra else None,
                                     "fit_b_reps": [rb[0], rb[-1]] if rb else None}
            cd["recalibrated_at_4pct_fdr_crossfit"] = {}
            cd["recalibrated_at_5pct_fwer_crossfit"] = {}
            for m, pts0 in c_rows[0]["frontier"].items():
                per_rep = {}
                for idx, p0 in enumerate(pts0):
                    per_rep[p0["setting"]] = {_rep_of(r): r["frontier"][m][idx] for r in c_rows}
                cd["recalibrated_at_4pct_fdr_crossfit"][m] = crossfit_select(per_rep, ra, rb, "fdr", 0.040)
                cd["recalibrated_at_5pct_fwer_crossfit"][m] = crossfit_select(per_rep, ra, rb, "fwer_all", 0.050)
            # S-10: replicate-paired det_14 differences at the oracle points (e-d-BH vs the other arms)
            cd["paired_det14_at_oracle_4pct"] = {}
            ref = cd["recalibrated_at_4pct_fdr"].get("e-d-BH")
            if ref is not None:
                i_ref = [p["setting"] for p in pts0_list(c_rows, "e-d-BH")].index(ref["setting"])
                a_vals = [r["frontier"]["e-d-BH"][i_ref]["det_14"] for r in c_rows]
                for m, pt in cd["recalibrated_at_4pct_fdr"].items():
                    if m == "e-d-BH":
                        continue
                    i_m = [p["setting"] for p in pts0_list(c_rows, m)].index(pt["setting"])
                    b_vals = [r["frontier"][m][i_m]["det_14"] for r in c_rows]
                    cd["paired_det14_at_oracle_4pct"][m] = paired_diff(a_vals, b_vals)
        res[cell] = cd
    return res


def pts0_list(c_rows: list, m: str) -> list:
    return c_rows[0]["frontier"][m]


def run_mixed_factorial_frontier(reps: int, workers: int, jsonl_path=None, tag: str = "v3") -> dict:
    primary = load_primary_config()
    ng_p = RESULTS_DIR / "null_grid_audit_v2.json"
    th = json.loads(ng_p.read_text(encoding="utf-8")).get("thresholds_S2_calibrated") if ng_p.exists() else None
    if not th:
        th = calibrate_classical(SCENARIOS["S2"], workers=1)

    specs = [
        ("S10_closure_r5_k0_80", 5.0, 0.80, (6, 0), True, False),
        ("r2_k0_80", 2.0, 0.80, None, False, True),
        ("r5_k0_80", 5.0, 0.80, None, True, True),
        ("r20_k0_80", 20.0, 0.80, None, False, True),
    ]
    K = 50
    tasks = []
    for ci, (cname, r_true, frac, cwd, do_fac, do_fr) in enumerate(specs):
        k_null = int(round(K * frac))
        for rep in range(reps):
            seed = factorial_seed(cname, rep)          # = 62000 + 1000 ci + rep (unchanged; see seeds.py)
            tasks.append({
                "key": f"{cname}__{rep}",
                "cell": cname,
                "seed": seed,
                "K": K,
                "k_null": k_null,
                "r_true": r_true,
                "closed_wd": list(cwd) if cwd else None,
                "run_factorial": do_fac,
                "run_frontier": do_fr,
                "thresholds": th,
                "v2_cfg": primary.to_dict(),
            })

    jp = jsonl_path or (RESULTS_DIR / "raw" / f"factorial_frontier_mixed_{tag}.jsonl")
    jp.parent.mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in read_jsonl(jp) if "key" in r}
    todo = [t for t in tasks if t["key"] not in done]
    print(f"[factorial_frontier] mixed tasks={len(tasks)}, done={len(done)}, todo={len(todo)}, workers={workers}", flush=True)
    if todo:
        w = max(1, min(workers, os.cpu_count() or 1, len(todo)))
        with open(jp, "a", encoding="utf-8") as fh:
            if w == 1:
                for t in todo:
                    row = _eval_mixed_frontier_rep(t)
                    fh.write(json.dumps(clean(row)) + "\n")
                    fh.flush()
            else:
                ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
                with ctx.Pool(w, initializer=_init_worker) as pool:
                    for k, row in enumerate(pool.imap_unordered(_eval_mixed_frontier_rep, todo)):
                        fh.write(json.dumps(clean(row)) + "\n")
                        fh.flush()
                        if (k + 1) % max(1, len(todo) // 12) == 0 or k + 1 == len(todo):
                            print(f"[factorial_frontier] mixed {k + 1}/{len(todo)} done", flush=True)
    keys = {t["key"] for t in tasks}
    rows = [r for r in read_jsonl(jp) if r.get("key") in keys]
    return _aggregate_mixed(rows, tasks)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-mixed", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="v3", help="version tag of the output JSON and raw JSONL (r3: v3)")
    ap.add_argument("--allow-dirty", action="store_true", help="permit a run from an uncommitted code tree")
    args = ap.parse_args(argv)
    require_clean_tree(args.allow_dirty)
    t0 = time.perf_counter()

    primary = load_primary_config()
    legacy = LEGACY_SIM
    print("[factorial_frontier] Running real panels (RKI + Influenza)...", flush=True)
    real_res = {
        "RKI": eval_real_factorial(load_rki(), False, primary, legacy),
        "Influenza": eval_real_factorial(load_influenza(), True, primary, legacy),
    }

    for pname in ("RKI", "Influenza"):
        print(f"\n=== 2xN Factorial ({pname}) ===")
        for side in ("cal_off", "cal_on"):
            print(f"  -- {side} --")
            for m, d in real_res[pname]["factorial"][side].items():
                hkey = "det_14" if pname == "RKI" else "det_2"
                print(f"    {m:22s}: det={d['heldout'][hkey]:.3f}, FAR={d['heldout']['far_outside']*100:5.2f}%, FA/yr={d['fa_per_year']:5.1f}, Ep/yr={d['episodes_per_year']:4.1f}, TotAl/yr={d['total_alarms_per_year']:6.1f}")
        print("  -- M5 shape ablations --")
        for m, d in real_res[pname]["shape_ablations"].items():
            hkey = "det_14" if pname == "RKI" else "det_2"
            print(f"    {m:22s}: det={d['heldout'][hkey]:.3f}, FAR={d['heldout']['far_outside']*100:5.2f}%, FA/yr={d['fa_per_year']:5.1f}")

    mixed_res = {} if args.skip_mixed else run_mixed_factorial_frontier(args.reps, args.workers, tag=args.tag)
    if mixed_res:
        print("\n=== S10_closure_r5_k0_80 2xN Factorial ===")
        for side in ("cal_off", "cal_on"):
            print(f"  -- {side} --")
            for m, d in mixed_res["S10_closure_r5_k0_80"]["factorial"][side].items():
                print(f"    {m:22s}: FDR={d['fdr']*100:5.2f}%, FWER_all={d['fwer_all']*100:5.2f}%, FWER_open={d['fwer_open']*100:5.2f}%, det14={d['det_14']:.3f}")

    payload = {
        "meta": provenance(f"python experiment/code/run_factorial_frontier.py --reps {args.reps} --workers {args.workers}"
                           + (" --skip-mixed" if args.skip_mixed else "") + f" --tag {args.tag}",
                           extra={"seed_formula": SEED_FORMULA,
                                  "denominators": ("mixed panels: fdr = mean FDP over all evaluation days (manuscript "
                                                   "definition); fdr_open/fwer_open/eop use the calendar front-end's "
                                                   "causal closed-day mask skip_cal for EVERY procedure of a block "
                                                   "(r3, P2-2/S-07); __engine/__dgp/__alldays give the same statistics "
                                                   "under the e-value engine mask, the DGP calendar and no mask"),
                                  "recalibration": ("recalibrated_* = in-sample oracle (published rule); *_crossfit = "
                                                    "split-half cross-fitted (P3-6)")}),
        "real_panels": real_res,
        "mixed_panels": mixed_res,
        "seconds": time.perf_counter() - t0,
    }
    out = args.out or results_path(f"factorial_frontier_{args.tag}.json")
    dump_json(payload, out)
    print(f"\nSaved {out} in {payload['seconds']:.1f}s")
    return 0
