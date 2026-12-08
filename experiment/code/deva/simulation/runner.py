"""One simulation replicate evaluated for a list of methods (shared by E1, E2, E3).

Method names:
  SB-DEVA configurations   any key of ``sb_configs`` (dict name -> SBDevaConfig) passed in the task
  MS-DEVA-R, DEVA-1d-R, DEVA-1d-P, B1_naive                                     (77d7f28 detectors)
  B3_cusum, B4_farrington, B4_Agg, B5_nbexc, B6_nowcast_cusum, B7_prov_bh, B8_bayes_nowcast (classical)
  e-LOND, SR-e-detector, e-process-eBH   online procedures on the step e-values of ``online_source``
"""

from __future__ import annotations

import time

import numpy as np

from ..baselines.classical import (compute_b4_agg_pvalues, compute_b4_pvalues, compute_b5_nbexc_pvalues,
                                   run_b1_delay_naive, run_b3_cusum, run_b4_farrington, run_b5_nbexc,
                                   run_b6_nowcast_cusum, run_b7_provisional_bh)
from ..baselines.nowcast import compute_b8_pvalues, run_b8_bayes_nowcast
from ..config import SBDevaConfig
from ..detectors.deva_1d import run_deva_v1
from ..detectors.ms_deva import run_deva_v2
from ..detectors.online import e_lond, eprocess_ebh, sr_e_detector
from ..detectors.sb_deva import CalibSpec, run_sbdeva_config
from ..ebh import truncation_map
from ..evaluation.metrics import evaluate_detector
from ..evaluation.surveillance import false_alarm_rate_per_year
from ..nuisance.band import calibrate_ambiguity_band
from ..nuisance.components import estimate_causal_components
from .dgp import EVAL_START, generate_triangle
from .scenarios import generator_kwargs

CLASSICAL = ("B3_cusum", "B4_farrington", "B4_Agg", "B5_nbexc", "B6_nowcast_cusum", "B7_prov_bh", "B8_bayes_nowcast")
ONLINE = ("e-LOND", "SR-e-detector", "e-process-eBH")


def _null_metrics(alm, closed_true, K, es, extra=None):
    a = alm[:, es:]
    day = a.any(axis=0)
    out = {"panel_fwer": float(day.mean()), "alarm_rate": float(a.mean()), "n_alarms": int(a.sum()),
           "alarm_days": np.where(day)[0].astype(int).tolist(), "n_eval_days": int(day.size),
           "fa_per_year": false_alarm_rate_per_year(alm, None, es, alm.shape[1])["per_panel_year"]}
    first = int(np.argmax(day)) + 1 if day.any() else None
    out["first_alarm_day"] = first
    if closed_true is not None:
        op = ~closed_true[es:]
        out["panel_fwer_open"] = float(day[op].mean())
        out["alarms_on_closed_days"] = int(a[:, ~op].sum())
    if extra:
        out.update(extra)
    return out


def _outbreak_metrics(alm, events, truth, es, T, onset_end):
    ev = evaluate_detector(alm, events, truth, es, T, onset_start=es, onset_end=onset_end, horizons=(7, 14, 21), n_boot=0)
    aw, tw = alm[:, es:T], truth[:, es:T]
    fp_s = (aw & ~tw).sum(axis=0)
    r_s = aw.sum(axis=0)
    return {"det_7": ev["det_7"], "det_14": ev["det_14"], "det_21": ev["det_21"], "fdp": ev["fdp"],
            "far": ev["far_outside"], "panel_fwer": float((fp_s > 0).mean()),
            "per_day_fdr": float(np.mean(np.where(r_s > 0, fp_s / np.maximum(r_s, 1), 0.0))),
            "delay": ev["median_delay"], "alarms": ev["total_alarms"], "n_events": ev["n_events"],
            "fa_per_year": false_alarm_rate_per_year(alm, truth, es, T)["per_panel_year"]}


def _sb_diag(out, K, es, alpha):
    tested = out["state_score"][:, es:] > 0
    A = out["A_prev"][:, es:]
    d = {}
    if tested.any():
        d["mean_e_step"] = float(out["e_step"][:, es:][tested].mean())
        d["mean_T_over_A"] = float(np.mean(truncation_map(out["state_score"][:, es:][tested], K, alpha) / A[tested]))
        d["mean_boost"] = float(out["boost_factors"][:, es:][tested].mean())
    if "boost_violation" in out:
        d["boost_max_rel_violation"] = out["boost_violation"]["max_rel_violation"]
    if out.get("phi_lo") is not None:
        d["phi_lo"] = float(np.mean(out["phi_lo"][es:]))
        d["phi_hi"] = float(np.mean(out["phi_hi"][es:]))
    return d


def evaluate_replicate(task: dict) -> dict:
    """task: key, seed, scenario (dict), methods (list), sb_configs (name -> config dict), thresholds (dict),
    online_source (config name), sr_threshold_per_stream_arl (days), alpha."""
    from ..config import config_from_dict

    t0 = time.perf_counter()
    sc = task["scenario"]
    rng = np.random.default_rng(task["seed"])
    Y, fc, dates, events, truth, tr = generate_triangle(rng, return_truth=True, **generator_kwargs(sc))
    K, T, D = Y.shape
    es = EVAL_START
    onset_end = T - 25
    is_null = sc["n_waves"] == 0
    closed_true = np.isin(np.arange(T) % 7, sc["closed_weekdays"]) if sc.get("closed_weekdays") else None
    r1_clip = tuple(task.get("r1_clip", (2.0, 250.0)))      # U-06 sensitivity: lower clip of r_hat_1
    comp = estimate_causal_components(Y, r1_clip=r1_clip)
    alpha = task.get("alpha", 0.05)
    th = task.get("thresholds", {})
    methods = task["methods"]
    sb_cfgs = {k: config_from_dict(v) if isinstance(v, dict) else v for k, v in task.get("sb_configs", {}).items()}
    res: dict = {"key": task["key"], "seed": task["seed"], "scenario": task.get("scenario_name"), "methods": {}}
    r1 = comp["r_scales"][1][:, es:]
    base_r = sc["r"]
    res["r1_diag"] = {"median": float(np.median(r1)), "rel_bias_median": float(np.median(r1) / base_r - 1.0),
                      "share_lower_clip": float(np.mean(r1 <= r1_clip[0] + 1e-12)),
                      "share_upper_clip": float(np.mean(r1 >= r1_clip[1] - 1e-9))}

    alarms: dict = {}
    diag: dict = {}
    sb_out: dict = {}
    for name in methods:
        if name in sb_cfgs:
            o = run_sbdeva_config(Y, comp, sb_cfgs[name], CalibSpec(35, es))
            alarms[name] = o["alarms"]
            diag[name] = _sb_diag(o, K, es, sb_cfgs[name].alpha)
            sb_out[name] = o
    band_legacy = None
    need_band = any(m in methods for m in ("MS-DEVA-R", "DEVA-1d-R"))
    if need_band:
        band_legacy = calibrate_ambiguity_band(Y, comp["pi_hat"], dev_end_idx=es, d_mature=35, min_pooled_obs=100.0)
    if "MS-DEVA-R" in methods:
        alarms["MS-DEVA-R"] = run_deva_v2(Y, comp, variant="MS-DEVA-R", alpha=alpha, band=band_legacy)["alarms"]
    if "DEVA-1d-R" in methods:
        alarms["DEVA-1d-R"] = run_deva_v1(Y, comp, robust=True, band=band_legacy, alpha=alpha, W=9)["alarms"]
    if "DEVA-1d-P" in methods:
        alarms["DEVA-1d-P"] = run_deva_v1(Y, comp, robust=False, alpha=alpha, W=9)["alarms"]
    if "B1_naive" in methods:
        alarms["B1_naive"] = run_b1_delay_naive(Y, comp, alpha=alpha, W=9)["alarms"]
    if "B3_cusum" in methods:
        alarms["B3_cusum"] = run_b3_cusum(Y, comp, k_mult=2.0, h_thresh=th.get("b3_h", 8.0))["alarms"]
    if "B4_farrington" in methods:
        alarms["B4_farrington"] = run_b4_farrington(compute_b4_pvalues(Y, comp), alpha=th.get("b4_alpha", 0.001))["alarms"]
    if "B4_Agg" in methods:
        alarms["B4_Agg"] = run_b4_farrington(compute_b4_agg_pvalues(Y, comp, w_agg=7), alpha=th.get("b4_agg_alpha", 0.001))["alarms"]
    if "B5_nbexc" in methods:
        alarms["B5_nbexc"] = run_b5_nbexc(compute_b5_nbexc_pvalues(Y, comp), thresh=th.get("b5_thr", 0.005))["alarms"]
    if "B6_nowcast_cusum" in methods:
        alarms["B6_nowcast_cusum"] = run_b6_nowcast_cusum(Y, comp, h_thresh=th.get("b6_h", 12.0))["alarms"]
    if "B7_prov_bh" in methods:
        alarms["B7_prov_bh"] = run_b7_provisional_bh(Y, comp, alpha=alpha)["alarms"]
    if "B8_bayes_nowcast" in methods:
        alarms["B8_bayes_nowcast"] = run_b8_bayes_nowcast(compute_b8_pvalues(Y, comp)["pvals"], alpha=th.get("b8_alpha", 0.001))["alarms"]
    src = task.get("online_source")
    if src and src in sb_out and any(m in methods for m in ONLINE):
        e = sb_out[src]["e_step"]
        skip = sb_out[src]["closed"]
        if "e-LOND" in methods:
            alarms["e-LOND"] = e_lond(np.where(skip[None, :], 1.0, e), alpha=alpha, start_idx=es)
        if "SR-e-detector" in methods:
            arl = task.get("sr_panel_arl", 20.0)
            alarms["SR-e-detector"] = sr_e_detector(e, threshold=2 * K * arl, start_idx=35, skip=skip)["alarms"]
        if "e-process-eBH" in methods:
            alarms["e-process-eBH"] = eprocess_ebh(e, alpha=alpha, start_idx=35, skip=skip)["alarms"]

    for name, alm in alarms.items():
        if is_null:
            res["methods"][name] = _null_metrics(alm, closed_true, K, es, diag.get(name))
        else:
            m = _outbreak_metrics(alm, events, truth, es, T, onset_end)
            if name in diag:
                m.update({k: v for k, v in diag[name].items() if k in ("boost_max_rel_violation", "phi_lo", "phi_hi")})
            res["methods"][name] = m
    res["seconds"] = time.perf_counter() - t0
    return res


_CAL_GRIDS = {
    "b4_alpha": [1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2.5e-2],
    "b4_agg_alpha": [1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2.5e-2],
    "b3_h": [4.0, 6.0, 8.0, 12.0, 16.0],
    "b5_thr": [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 2.5e-2],
    "b6_h": [6.0, 10.0, 14.0, 18.0, 24.0],
    "b8_alpha": [1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2.5e-2],
}


def _calib_rep(args) -> dict:
    """Grid evaluation of the classical baselines on one calibration replicate: {param: {value: (n_ev, det14, fdp)}}."""
    scenario, seed = args
    rng = np.random.default_rng(seed)
    Y, fc, dates, events, truth = generate_triangle(rng, **generator_kwargs(scenario))
    comp = estimate_causal_components(Y)
    T = scenario["T"]
    es, onset_end = EVAL_START, T - 25
    b4, b4a = compute_b4_pvalues(Y, comp), compute_b4_agg_pvalues(Y, comp, w_agg=7)
    b5, b8 = compute_b5_nbexc_pvalues(Y, comp), compute_b8_pvalues(Y, comp)["pvals"]
    makers = {
        "b4_alpha": lambda v: run_b4_farrington(b4, alpha=v)["alarms"],
        "b4_agg_alpha": lambda v: run_b4_farrington(b4a, alpha=v)["alarms"],
        "b3_h": lambda v: run_b3_cusum(Y, comp, k_mult=2.0, h_thresh=v)["alarms"],
        "b5_thr": lambda v: run_b5_nbexc(b5, thresh=v)["alarms"],
        "b6_h": lambda v: run_b6_nowcast_cusum(Y, comp, h_thresh=v)["alarms"],
        "b8_alpha": lambda v: run_b8_bayes_nowcast(b8, alpha=v)["alarms"],
    }
    out = {}
    for key, grid in _CAL_GRIDS.items():
        out[key] = {}
        for v in grid:
            ev = evaluate_detector(makers[key](v), events, truth, es, T, es, onset_end, n_boot=0)
            out[key][v] = (ev["n_events"], ev["det_14"], ev["fdp"])
    return out


def calibrate_classical(scenario: dict, n_cal: int = 12, seed0: int = 90000, workers: int = 1) -> dict:
    """77d7f28 rule: pick each classical threshold on separate calibration replicates (seeds 90000 + r)
    targeting mean FDP <= 5%; if none qualifies, the lowest-FDP point (ties within 1.5 points: best det14)."""
    from .scenarios import FIXED_NULL_THRESHOLDS

    if scenario["n_waves"] == 0:
        return dict(FIXED_NULL_THRESHOLDS)
    args = [(scenario, seed0 + rr) for rr in range(n_cal)]
    if workers > 1:
        from multiprocessing import get_context
        with get_context("fork").Pool(min(workers, n_cal)) as pool:
            reps = pool.map(_calib_rep, args)
    else:
        reps = [_calib_rep(a) for a in args]
    chosen = {}
    for key, grid in _CAL_GRIDS.items():
        best_ok = best_fb = None
        for val in grid:
            rows = [r[key][val] for r in reps if r[key][val][0] > 0]
            m_det = float(np.mean([x[1] for x in rows]))
            m_fdp = float(np.mean([x[2] for x in rows]))
            cand = (m_det, m_fdp, val)
            if m_fdp <= 0.050 and (best_ok is None or m_det > best_ok[0]):
                best_ok = cand
            if best_fb is None or (m_fdp < best_fb[1] - 0.015) or (abs(m_fdp - best_fb[1]) <= 0.015 and m_det > best_fb[0]):
                best_fb = cand
        chosen[key] = (best_ok if best_ok is not None else best_fb)[2]
    return chosen


def aggregate_replicates(rows: list) -> dict:
    """Mean / SE per method over replicate rows (keys present in the rows)."""
    per: dict = {}
    for row in rows:
        for m, v in row["methods"].items():
            per.setdefault(m, []).append(v)
    out = {}
    for m, lst in per.items():
        agg = {"n_reps": len(lst)}
        keys = sorted({k for x in lst for k, v in x.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        for k in keys:
            vals = [x[k] for x in lst if isinstance(x.get(k), (int, float)) and x.get(k) is not None]
            if k in ("det_7", "det_14", "det_21", "fdp", "far", "panel_fwer", "per_day_fdr"):
                vals = [x[k] for x in lst if x.get(k) is not None and x.get("n_events", 1) > 0]
            if vals:
                agg[k] = float(np.mean(vals))
                if len(vals) > 1:
                    agg[k + "_se"] = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
        if "boost_max_rel_violation" in keys:
            agg["boost_max_rel_violation"] = float(max(x["boost_max_rel_violation"] for x in lst
                                                       if x.get("boost_max_rel_violation") is not None))
        if any("first_alarm_day" in x for x in lst):
            from ..evaluation.surveillance import null_arl
            M = []
            for row in rows:
                v = row["methods"].get(m)
                if v is None or "alarm_days" not in v:
                    continue
                n_days = int(v.get("n_eval_days", 310))
                day = np.zeros(n_days, bool)
                day[[d for d in v["alarm_days"] if d < n_days]] = True
                M.append(day)
            if M:
                agg["null_arl"] = null_arl(np.array(M))
        out[m] = agg
    return out
