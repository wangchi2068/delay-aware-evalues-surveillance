"""E4: RKI COVID-19 hospitalisations (daily, 16 states) and SurvStat influenza (weekly, 12 states).

Calibration (band, classical thresholds, dev-tuned alpha) uses the development split only; the held-out
split is evaluated once with the configuration locked at Gate 0 (experiment/config/sbdeva_v2.json).
Outputs: empirical_rki_v2.json, empirical_influenza_v2.json, empirical_rki_arrays_v2.npz.

Contents per panel: development and held-out metrics for every method (detection within horizons, FDP,
FAR, Kaplan-Meier delay, block-bootstrap intervals, false alarms per year, FAR by reporting weekday,
alarm-timing distributions, finite-memory quiet-cell subsets), in-architecture ablations (pi = 1,
same-lag, unclipped increments, C_max = 5000, no closed-day skip, plug-in, unboosted, legacy band),
dev-tuned alpha (FDP <= 5% / 7%), alpha frontier, matched-FAR operating points, paired comparisons with
cluster sign-flip p-values (exploratory), 1.3x/1.7x and persistence sensitivity, reverse-chronological split.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from ..baselines.classical import run_b1_delay_naive, run_b2_wait_maturity, run_b4_farrington, run_b7_provisional_bh
from ..baselines.tuning import select_best_operating_point, tune_baselines_on_dev
from ..config import LEGACY, load_primary_config, weekly_variant
from ..detectors.deva_1d import run_avg_lags, run_deva_v1
from ..detectors.ms_deva import run_deva_v2
from ..detectors.online import e_lond, eprocess_ebh, sr_e_detector
from ..detectors.sb_deva import CalibSpec, run_sbdeva_config
from ..ebh import holm_bonferroni
from ..evaluation.bootstrap import block_bootstrap_rates
from ..evaluation.events import build_events_daily, build_events_weekly, build_truth_matrix
from ..evaluation.inference import paired_comparison
from ..evaluation.metrics import evaluate_detector
from ..evaluation.surveillance import (alarm_timing, false_alarm_episodes, false_alarm_rate_per_year, quiet_cells,
                                       rates_by_weekday)
from ..nuisance.band import calibrate_ambiguity_band
from ..nuisance.components import estimate_causal_components
from ..paths import DATA_DIR, results_path
from ..utils.jsonio import dump_json
from ..utils.provenance import provenance, require_clean_tree
from .common import load_influenza, load_rki, weekday_index

ALPHA_GRID = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20)
QUIET_L = (45, 60, 70, 90)   # quiet-window lengths in CALENDAR DAYS


def quiet_steps(L_days: int, weekly: bool) -> int:
    """Quiet-window length in reporting steps (r3, S-08): on weekly panels L days = ceil(L / 7) weeks.
    Before r3 the day count was used as a step count, i.e. 45-90 *weeks* on the weekly influenza panel,
    which left no quiet cell at all (n_cells = 0)."""
    return int(-(-int(L_days) // 7)) if weekly else int(L_days)


BAND_Q_GRID = (0.75, 0.80, 0.85, 0.90, 0.95)


def _strip(ev: dict) -> dict:
    keep = ("n_events", "det_7", "det_14", "det_21", "det_1", "det_2", "det_4", "fdp", "far_outside", "false_alarms",
            "total_alarms", "km_median_delay", "median_delay", "det_max_rate")
    return {k: ev[k] for k in keep if k in ev}


def _panel_setup(P: dict, weekly: bool) -> dict:
    K, T = P["fc"].shape
    build = build_events_weekly if weekly else build_events_daily
    ev_dev = build(P["fc"], P["dates"], win_start=P["dev_start"], win_end=P["dev_end"])
    ev_ho = build(P["fc"], P["dates"], win_start=P["dev_end"], win_end=P["ho_end"])
    # Sensitivity of the split convention (Gate 4 review G12): development events are cut at the split boundary,
    # so the tail of an elevated period that continues into the held-out split counts as non-elevated there.
    # carry_ho marks those tails, with the end of each period found by the same rule on the whole series.
    ev_all = build(P["fc"], P["dates"], win_start=P["dev_start"], win_end=P["ho_end"])
    carry = np.zeros((K, T), dtype=bool)
    for ev in ev_all:
        if ev["onset_idx"] < P["dev_end"] < ev["end_idx"]:
            carry[ev["state_idx"], P["dev_end"]:min(ev["end_idx"], P["ho_end"])] = True
    return {
        "K": K, "T": T, "ev_dev": ev_dev, "ev_ho": ev_ho,
        "truth_dev": build_truth_matrix(ev_dev, K, T, P["dev_start"], P["dev_end"]),
        "truth_ho": build_truth_matrix(ev_ho, K, T, P["dev_end"], P["ho_end"]),
        "carry_ho": carry,
        "horizons": (1, 2, 4) if weekly else (7, 14, 21), "primary_h": 2 if weekly else 14,
        "max_h": 8 if weekly else 60, "W1d": 4 if weekly else 9, "w_agg": 2 if weekly else 7,
        "gap": 6 if weekly else 21, "scales": (1, 2, 4) if weekly else (1, 3, 7, 14),
        "days_per_year": 52.18 if weekly else 365.25,
    }


def _eval(alm, events, truth, w0, w1, o0, o1, S):
    return evaluate_detector(alm, events, truth, w0, w1, onset_start=o0, onset_end=o1, horizons=S["horizons"],
                             max_horizon=S["max_h"], n_boot=0)


def run_panel_study(P: dict, weekly: bool, primary, legacy, tag: str, alpha_grid=ALPHA_GRID, quick: bool = False) -> dict:
    t_all = time.perf_counter()
    S = _panel_setup(P, weekly)
    Y = P["Y"]
    K, T = S["K"], S["T"]
    ds, de, he, oe = P["dev_start"], P["dev_end"], P["ho_end"], P["onset_end"]
    comp = estimate_causal_components(Y, scales=S["scales"], is_weekly=weekly)
    calib = CalibSpec(ds, de, use_cells=~S["truth_dev"])
    prim = weekly_variant(primary) if weekly else primary
    leg = weekly_variant(legacy).with_(kernel="legacy_065_035", band_mode="legacy_pi", cap=5000.0) if weekly else legacy
    wd = weekday_index(P["dates"]) if not weekly else np.zeros(T, dtype=int)

    sb_cfgs = {
        "SB-DEVA-R v2": prim,
        "SB-DEVA-R legacy": leg,
        "SB-DEVA-P v2": prim.with_(name="plug-in", robust=False),
        "Seq-DEVA-R v2": prim.with_(name="unboosted", boosted=False),
        "v2 (pi=1)": prim.with_(name="pi1", delay_mode="pi1"),
        "v2 (same-lag)": prim.with_(name="same-lag", delay_mode="same_lag"),
        "v2 (lag-0, same-lag mean)": prim.with_(name="lag0", delay_mode="lag0_local"),
        "v2 (unclipped increments)": prim.with_(name="noclip", clip_neg_inc=False),
        "v2 (C_max=5000)": prim.with_(name="cap5000", cap=5000.0),
        "v2 (legacy band)": prim.with_(name="legacy-band", band_mode="legacy_pi",
                                       band_d_mature=6 if weekly else 60, band_min_pooled=50.0 if weekly else 200.0),
    }
    if not weekly:
        sb_cfgs["v2 (no closed-day skip)"] = prim.with_(name="noskip", closed_day_skip=False)
        sb_cfgs["v2 (lag-only delay)"] = prim.with_(name="lagonly", delay_model="legacy")
        # secondary analysis D-007: closed-day rule on a 14-day window (reacts to calendar changes within 2 weeks)
        sb_cfgs["v2 (14-day closure window)"] = prim.with_(name="closure14", omega_window=14)
    if quick:
        sb_cfgs = {k: sb_cfgs[k] for k in ("SB-DEVA-R v2", "SB-DEVA-R legacy")}
    sb_out = {}
    for name, cfg in sb_cfgs.items():
        t0 = time.perf_counter()
        sb_out[name] = run_sbdeva_config(Y, comp, cfg, calib, is_weekly=weekly)
        print(f"[{tag}] {name}: {time.perf_counter() - t0:.1f}s", flush=True)
    alarms = {k: v["alarms"] for k, v in sb_out.items()}

    band_leg = calibrate_ambiguity_band(Y, comp["pi_hat"], dev_end_idx=de, d_mature=6 if weekly else 60,
                                        min_pooled_obs=50.0 if weekly else 200.0)
    alarms["MS-DEVA-R"] = run_deva_v2(Y, comp, variant="MS-DEVA-R", scales=S["scales"], alpha=0.05, band=band_leg)["alarms"]
    alarms["DEVA-1d-R"] = run_deva_v1(Y, comp, robust=True, band=band_leg, alpha=0.05, W=S["W1d"])["alarms"]
    alarms["DEVA-1d-P"] = run_deva_v1(Y, comp, robust=False, alpha=0.05, W=S["W1d"])["alarms"]
    alarms["AVG-LAGS-R"] = run_avg_lags(Y, comp, band_leg, alpha=0.05, W=S["W1d"])["alarms"]
    alarms["B1_naive"] = run_b1_delay_naive(Y, comp, alpha=0.05, W=S["W1d"])["alarms"]
    alarms["B2_wait"] = run_b2_wait_maturity(Y, comp, band=band_leg, alpha=0.05, min_delay=4 if weekly else 28,
                                             W_after=4 if weekly else 9)["alarms"]
    alarms["B7_prov_bh"] = run_b7_provisional_bh(Y, comp, alpha=0.05, is_weekly=weekly)["alarms"]
    tuned = tune_baselines_on_dev(Y, comp, S["ev_dev"], S["truth_dev"], ds, de, is_weekly=weekly,
                                  primary_h=S["primary_h"], horizons=S["horizons"], max_horizon=S["max_h"], w_agg=S["w_agg"])
    for nm, key in (("B3_cusum", "b3_best"), ("B4_strict", "b4_strict"), ("B4_relaxed", "b4_relaxed"),
                    ("B4_Agg_relaxed", "b4_agg_relaxed"), ("B5_nbexc", "b5_best"), ("B6_nowcast_cusum", "b6_best"),
                    ("B8_bayes_nowcast", "b8_relaxed"), ("B8_bayes_nowcast_strict", "b8_strict")):
        alarms[nm] = tuned[key][2]
    tuned_labels = {k: v[0] for k, v in tuned.items() if isinstance(v, tuple)}

    v2 = sb_out["SB-DEVA-R v2"]
    e_v2, skip = v2["e_step"], v2["closed"]
    start = 6 if weekly else 35
    alarms["e-LOND"] = e_lond(e_v2, alpha=0.05, start_idx=start, skip=skip)  # r3, S-15: closed days are not hypotheses
    arl = 52.0 if weekly else 20.0
    alarms["SR-e-detector"] = sr_e_detector(e_v2, threshold=2 * K * arl, start_idx=start, skip=skip)["alarms"]
    alarms["e-process-eBH"] = eprocess_ebh(e_v2, alpha=0.05, start_idx=start, skip=skip)["alarms"]

    # ---- dev-tuned alpha and alpha frontier (v2 and legacy) ----
    frontier = {"SB-DEVA-R v2": [], "SB-DEVA-R legacy": []}
    alpha_runs = {}
    for a in alpha_grid:
        for nm, cfg in (("SB-DEVA-R v2", prim), ("SB-DEVA-R legacy", leg)):
            if quick and a not in (0.05,):
                continue
            o = sb_out[nm] if abs(a - 0.05) < 1e-12 else run_sbdeva_config(Y, comp, cfg.with_(alpha=a, track_boost=False), calib, is_weekly=weekly)
            alpha_runs[(nm, a)] = o["alarms"]
            ev_d = _eval(o["alarms"], S["ev_dev"], S["truth_dev"], ds, de, ds, de, S)
            ev_h = _eval(o["alarms"], S["ev_ho"], S["truth_ho"], de, he, de, oe, S)
            frontier[nm].append({"alpha": a, "dev": _strip(ev_d), "heldout": _strip(ev_h)})
    # ---- band frontier on the panel (roadmap 2.3 / M10): reported, never used for selection ----
    band_frontier = []
    for q in BAND_Q_GRID:
        if quick:
            break
        lo = round(1.0 - q, 2)
        if abs(q - prim.band_q[1]) < 1e-12 and abs(lo - prim.band_q[0]) < 1e-12:
            o = sb_out["SB-DEVA-R v2"]
        else:
            o = run_sbdeva_config(Y, comp, prim.with_(name=f"band-q{q:.2f}", band_q=(lo, q), track_boost=False),
                                  calib, is_weekly=weekly)
        ev_d = _eval(o["alarms"], S["ev_dev"], S["truth_dev"], ds, de, ds, de, S)
        ev_h = _eval(o["alarms"], S["ev_ho"], S["truth_ho"], de, he, de, oe, S)
        row = {"q_U": q, "band": o["band"], "dev": _strip(ev_d), "heldout": _strip(ev_h)}
        if not weekly:
            row["heldout_far_by_weekday"] = rates_by_weekday(o["alarms"], S["truth_ho"], de, he, wd)
        band_frontier.append(row)
        print(f"[{tag}] band frontier q_U={q}: done", flush=True)

    dev_tuned = {}
    for cap in (0.05, 0.07):
        grid = [(f"alpha={a}", _eval(alpha_runs[("SB-DEVA-R v2", a)], S["ev_dev"], S["truth_dev"], ds, de, ds, de, S),
                 alpha_runs[("SB-DEVA-R v2", a)]) for a in alpha_grid if ("SB-DEVA-R v2", a) in alpha_runs]
        lbl, ev_d, alm = select_best_operating_point(grid, max_fdp=cap, primary_h=S["primary_h"])
        alarms[f"SB-DEVA-R v2 (dev-tuned alpha, FDP<={int(cap*100)}%)"] = alm
        dev_tuned[f"fdp_cap_{cap}"] = {"selected": lbl, "dev": _strip(ev_d)}

    # ---- evaluation of every method ----
    results = {}
    # The look-back of a quiet cell must see elevated periods of the development split as well (Gate 4 review G1).
    truth_all = S["truth_dev"] | S["truth_ho"]
    quiet = {L: quiet_cells(truth_all, quiet_steps(L, weekly), de, he) for L in QUIET_L}
    truth_carry = S["truth_ho"] | S["carry_ho"]
    for name, alm in alarms.items():
        ev_d = _eval(alm, S["ev_dev"], S["truth_dev"], ds, de, ds, de, S)
        ev_h = _eval(alm, S["ev_ho"], S["truth_ho"], de, he, de, oe, S)
        r = {"dev": _strip(ev_d), "heldout": _strip(ev_h),
             "heldout_block_bootstrap": block_bootstrap_rates(alm, S["truth_ho"], de, he, block_len=4 if weekly else 28, n_boot=1000),
             "heldout_fa_per_year": false_alarm_rate_per_year(alm, S["truth_ho"], de, he, S["days_per_year"]),
             "heldout_fa_episodes": false_alarm_episodes(alm, S["truth_ho"], de, he, S["days_per_year"],
                                                         merge_gap=0 if weekly else 2),
             "heldout_carryover_labels": _strip(_eval(alm, S["ev_ho"], truth_carry, de, he, de, oe, S)),
             "heldout_timing": {k: v for k, v in alarm_timing(alm, S["ev_ho"], de, oe, max_h=S["max_h"],
                                                              early=1 if weekly else 7,
                                                              weekday_of=(lambda t: wd[t])).items() if k != "rows"}}
        if not weekly:
            r["heldout_far_by_weekday"] = rates_by_weekday(alm, S["truth_ho"], de, he, wd)
            r["dev_far_by_weekday"] = rates_by_weekday(alm, S["truth_dev"], ds, de, wd)
        qs = {}
        for L, q in quiet.items():
            sel = q[:, de:he]
            a = alm[:, de:he]
            rej = a.sum(axis=0)
            fa_q = (a & sel).sum(axis=0)
            qs[L] = {"n_cells": int(sel.sum()), "false_alarms": int((a & sel).sum()),
                     "far": float((a & sel).sum() / max(sel.sum(), 1)),
                     "mean_fdp_quiet": float(np.mean(np.where(rej > 0, fa_q / np.maximum(rej, 1), 0.0)))}
        r["heldout_quiet_subsets"] = qs
        results[name] = r

    # ---- matched FAR (dev FAR of the v2 primary as the common budget) ----
    target = results["SB-DEVA-R v2"]["dev"]["far_outside"]
    matched = {"target_dev_far": target}
    grids = {"SB-DEVA-R legacy": [(a, alpha_runs[("SB-DEVA-R legacy", a)]) for a in alpha_grid if ("SB-DEVA-R legacy", a) in alpha_runs]}
    from ..baselines.classical import run_b5_nbexc
    from ..baselines.nowcast import run_b8_bayes_nowcast
    grids["B4_farrington"] = [(a, run_b4_farrington(tuned["b4_pv"], alpha=a)["alarms"]) for a in tuned["b4_alphas"]]
    grids["B5_nbexc"] = [(t, run_b5_nbexc(tuned["b5_pv"], thresh=t)["alarms"]) for t in (1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 2.5e-2, 5e-2)]
    grids["B8_bayes_nowcast"] = [(a, run_b8_bayes_nowcast(tuned["b8_pv"], alpha=a)["alarms"]) for a in tuned["b4_alphas"]]
    # B7 and e-LOND have no tuned threshold in the primary analysis; their alpha grids complete the matched-FAR table
    grids["B7_prov_bh"] = [(a, run_b7_provisional_bh(Y, comp, alpha=a, is_weekly=weekly)["alarms"]) for a in alpha_grid]
    grids["e-LOND"] = [(a, e_lond(e_v2, alpha=a, start_idx=start, skip=skip)) for a in alpha_grid]
    classical_frontier = {}
    for nm, grid in grids.items():
        best = None
        pts = []
        for val, alm in grid:
            ev_d = _eval(alm, S["ev_dev"], S["truth_dev"], ds, de, ds, de, S)
            if nm != "SB-DEVA-R legacy":     # legacy alpha frontier is reported under "frontier"
                pts.append({"setting": val, "dev": _strip(ev_d),
                            "heldout": _strip(_eval(alm, S["ev_ho"], S["truth_ho"], de, he, de, oe, S))})
            # most liberal setting within the budget; grids are ordered from conservative to liberal, so ties go to the later value
            if ev_d["far_outside"] <= target + 1e-12 and (best is None or ev_d["far_outside"] >= best[1]["far_outside"]):
                best = (val, ev_d, alm)
        if pts:
            classical_frontier[nm] = pts
        if best is None:
            val, alm = min(grid, key=lambda x: _eval(x[1], S["ev_dev"], S["truth_dev"], ds, de, ds, de, S)["far_outside"])
            best = (val, _eval(alm, S["ev_dev"], S["truth_dev"], ds, de, ds, de, S), alm)
        ev_h = _eval(best[2], S["ev_ho"], S["truth_ho"], de, he, de, oe, S)
        matched[nm] = {"setting": best[0], "dev": _strip(best[1]), "heldout": _strip(ev_h),
                       "heldout_fa_episodes": false_alarm_episodes(best[2], S["truth_ho"], de, he, S["days_per_year"],
                                                                   merge_gap=0 if weekly else 2)}
    matched["SB-DEVA-R v2"] = {"setting": prim.alpha, "dev": results["SB-DEVA-R v2"]["dev"],
                               "heldout": results["SB-DEVA-R v2"]["heldout"],
                               "heldout_fa_episodes": results["SB-DEVA-R v2"]["heldout_fa_episodes"]}

    # ---- paired comparisons (exploratory) ----
    ho_full = {nm: _eval(alarms[nm], S["ev_ho"], S["truth_ho"], de, he, de, oe, S) for nm in alarms}
    paired = {}
    others = [m for m in ("SB-DEVA-R legacy", "B7_prov_bh", "B4_relaxed", "B5_nbexc", "B8_bayes_nowcast", "e-LOND",
                          "MS-DEVA-R", "DEVA-1d-R", "AVG-LAGS-R", "B3_cusum", "B6_nowcast_cusum", "SR-e-detector",
                          "e-process-eBH") if m in ho_full]
    for o in others:
        paired[o] = paired_comparison(ho_full["SB-DEVA-R v2"], ho_full[o], horizon=S["primary_h"], cluster_gap=S["gap"])
    if paired:
        keys = list(paired)
        adj = holm_bonferroni([paired[k].get("p_wave_cluster", 1.0) for k in keys])
        for k, pa in zip(keys, adj):
            paired[k]["p_holm"] = pa

    # ---- sensitivity of the event definition ----
    sens = []
    main_m = [m for m in ("SB-DEVA-R v2", "SB-DEVA-R legacy", "B7_prov_bh", "B4_relaxed", "B5_nbexc", "B8_bayes_nowcast") if m in alarms]
    build = build_events_weekly if weekly else build_events_daily
    for label, kw in (("Threshold 1.3x", {"onset_mult": 1.3}), ("Threshold 1.7x", {"onset_mult": 1.7})):
        evs = build(P["fc"], P["dates"], win_start=de, win_end=he, **kw)
        tr = build_truth_matrix(evs, K, T, de, he)
        row = {"label": label, "events": len([e for e in evs if de <= e["onset_idx"] < oe])}
        for m in main_m:
            row[m] = _strip(_eval(alarms[m], evs, tr, de, he, de, oe, S))
        sens.append(row)

    # ---- closed-day diagnostic: recursion state not decayed on closed days ----
    cl = v2["closed"]
    s_cl = np.where(cl)[0]
    s_cl = s_cl[(s_cl + 1 < T)]
    undecayed = bool(np.all(v2["A_prev"][:, s_cl + 1] == v2["A_prev"][:, s_cl])) if len(s_cl) else None

    out = {
        "split": {"dev_start": str(P["dates"][ds]), "dev_end": str(P["dates"][de]), "ho_end": str(P["dates"][he - 1]),
                  "onset_end": str(P["dates"][oe]), "n_events_dev": len(S["ev_dev"]),
                  "n_events_ho": len([e for e in S["ev_ho"] if de <= e["onset_idx"] < oe]),
                  "carryover_label_cells": int(S["carry_ho"][:, de:he].sum()),
                  "carryover_label_states": int(S["carry_ho"][:, de:he].any(axis=1).sum()),
                  "carryover_label_last_day": (str(P["dates"][int(np.flatnonzero(S["carry_ho"].any(axis=0)).max())])
                                               if S["carry_ho"].any() else None),
                  "quiet_cells_use": "truth_dev | truth_ho (elevated periods of both splits)"},
        "configs": {k: v.to_dict() for k, v in sb_cfgs.items()},
        "band": {k: v["band"] for k, v in sb_out.items()},
        "tuned_classical": tuned_labels,
        "methods": results,
        "frontier": frontier,
        "band_frontier": band_frontier,
        "classical_frontier": classical_frontier,
        "dev_tuned_alpha": dev_tuned,
        "matched_far": matched,
        "paired_vs_v2": paired,
        "sensitivity": sens,
        "closed_days": {"n_closed": int(cl.sum()), "by_weekday": {int(w): int(cl[wd == w].sum()) for w in range(7)} if not weekly else None,
                        "state_not_decayed_on_closed_days": undecayed},
        "boost_violation": {k: v.get("boost_violation", {}).get("max_rel_violation") for k, v in sb_out.items()},
        "seconds": time.perf_counter() - t_all,
    }
    arrays = {f"alarms__{k}": v for k, v in alarms.items()}
    arrays.update({"v2_state_score": v2["state_score"], "v2_e_step": v2["e_step"], "v2_A_prev": v2["A_prev"],
                   "v2_boost": v2["boost_factors"], "v2_mu_dx": v2["mu_dx"], "v2_dx": v2["dx"], "v2_closed": cl,
                   "v2_omega": v2["omega"], "truth_ho": S["truth_ho"], "truth_dev": S["truth_dev"], "mu0": comp["mu0"],
                   "r1": comp["r_scales"][1]})
    return out, arrays


def run_reverse_split(P: dict, primary, tag: str = "rki-reverse") -> dict:
    """Reverse-chronological validation: calibrate band and classical thresholds on the 2023-2024 split,
    evaluate on 2021-2022.  Secondary analysis only; never feeds the primary configuration."""
    S = _panel_setup(P, False)
    Y = P["Y"]
    ds, de, he, oe = P["dev_start"], P["dev_end"], P["ho_end"], P["onset_end"]
    comp = estimate_causal_components(Y)
    calib = CalibSpec(de, he, use_cells=~S["truth_ho"])
    res = {}
    for nm, cfg in (("SB-DEVA-R v2", primary), ("SB-DEVA-R legacy", LEGACY)):
        o = run_sbdeva_config(Y, comp, cfg, calib)
        res[nm] = _strip(_eval(o["alarms"], S["ev_dev"], S["truth_dev"], ds, de, ds, de, S))
        res[nm]["band"] = o["band"]
    tuned = tune_baselines_on_dev(Y, comp, S["ev_ho"], S["truth_ho"], de, he, is_weekly=False, primary_h=14,
                                  horizons=(7, 14, 21), max_horizon=60, w_agg=7)
    for nm, key in (("B4_relaxed", "b4_relaxed"), ("B5_nbexc", "b5_best"), ("B8_bayes_nowcast", "b8_relaxed")):
        res[nm] = _strip(_eval(tuned[key][2], S["ev_dev"], S["truth_dev"], ds, de, ds, de, S))
        res[nm]["setting"] = tuned[key][0]
    res["B7_prov_bh"] = _strip(_eval(run_b7_provisional_bh(Y, comp)["alarms"], S["ev_dev"], S["truth_dev"], ds, de, ds, de, S))
    return {"calibration_split": "2023-01-01..2024-11-30", "test_split": "2021-08-14..2022-12-31",
            "n_events_test": len(S["ev_dev"]), "methods": res}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", choices=["rki", "influenza", "both"], default="both")
    ap.add_argument("--quick", action="store_true", help="v2 + legacy only, alpha 0.05 only (smoke)")
    ap.add_argument("--no-reverse", action="store_true")
    ap.add_argument("--tag", default="v3", help="version tag of the output files (r3: v3)")
    ap.add_argument("--allow-dirty", action="store_true", help="permit a run from an uncommitted code tree")
    args = ap.parse_args(argv)
    require_clean_tree(args.allow_dirty or args.quick)
    primary = load_primary_config()
    if args.panel in ("rki", "both"):
        R = load_rki()
        out, arrays = run_panel_study(R, False, primary, LEGACY, "rki", quick=args.quick)
        if not args.no_reverse and not args.quick:
            out["reverse_split"] = run_reverse_split(R, primary)
        out["meta"] = provenance(f"python experiment/code/run_empirical.py --panel rki --tag {args.tag}", inputs=[DATA_DIR / "rki_states.npz"])
        dump_json(out, results_path(f"empirical_rki_{args.tag}.json"))
        np.savez_compressed(results_path(f"empirical_rki_arrays_{args.tag}.npz"), dates=R["dates"], states=R["names"], **arrays)
    if args.panel in ("influenza", "both"):
        F = load_influenza()
        out, arrays = run_panel_study(F, True, primary, LEGACY, "influenza", quick=args.quick)
        out["meta"] = provenance(f"python experiment/code/run_empirical.py --panel influenza --tag {args.tag}",
                                 inputs=[DATA_DIR / "survstat_influenza.npz"])
        dump_json(out, results_path(f"empirical_influenza_{args.tag}.json"))
        np.savez_compressed(results_path(f"empirical_influenza_arrays_{args.tag}.npz"), dates=F["dates"], states=F["names"], **arrays)
    return 0
