"""Development-split tuning of classical thresholds (identical rule for every comparator).

``select_best_operating_point``: among grid points with development FDP <= cap and at least one alarm,
maximise det_{primary_h}, then minimise median delay, then FDP; if none qualifies, take the lowest FDP.
"""

from __future__ import annotations

import numpy as np

from ..evaluation.metrics import evaluate_detector
from .classical import (
    compute_b4_agg_pvalues,
    compute_b4_pvalues,
    compute_b5_nbexc_pvalues,
    run_b3_cusum,
    run_b4_farrington,
    run_b5_nbexc,
    run_b6_nowcast_cusum,
)
from .nowcast import compute_b8_pvalues, run_b8_bayes_nowcast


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


def tune_baselines_on_dev(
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
    b5_pv = compute_b5_nbexc_pvalues(Y, comp, is_weekly=is_weekly)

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
        alm = run_b5_nbexc(b5_pv, thresh=thr)["alarms"]
        ev_d = evaluate_detector(alm, events_dev, truth_dev, dev_start, dev_end, horizons=horizons, max_horizon=max_horizon)
        b5_grid.append((f"B5_thr={thr}", ev_d, alm))

    b6_grid = []
    for h_t in (4.0, 6.0, 8.0, 12.0, 16.0, 20.0):
        alm = run_b6_nowcast_cusum(Y, comp, h_thresh=h_t, is_weekly=is_weekly)["alarms"]
        ev_d = evaluate_detector(alm, events_dev, truth_dev, dev_start, dev_end, horizons=horizons, max_horizon=max_horizon)
        b6_grid.append((f"B6_h={h_t}", ev_d, alm))

    b8 = compute_b8_pvalues(Y, comp, is_weekly=is_weekly)
    b8_grid = []
    for a in b4_alphas:
        alm = run_b8_bayes_nowcast(b8["pvals"], alpha=a)["alarms"]
        ev_d = evaluate_detector(alm, events_dev, truth_dev, dev_start, dev_end, horizons=horizons, max_horizon=max_horizon)
        b8_grid.append((f"B8_alpha={a}", ev_d, alm))

    return {
        "b8_pv": b8["pvals"],
        "b8_relaxed": select_best_operating_point(b8_grid, max_fdp=0.07, primary_h=primary_h),
        "b8_strict": select_best_operating_point(b8_grid, max_fdp=0.05, primary_h=primary_h),
        "b5_pv": b5_pv,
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


_tune_baselines_on_dev = tune_baselines_on_dev
