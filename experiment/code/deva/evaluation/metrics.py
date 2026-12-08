"""Detector metrics: detection within horizons, FDP, FAR, Kaplan-Meier delay, log-rank test (77d7f28)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def km_median_delay(times: np.ndarray, observed: np.ndarray) -> float | None:
    """Kaplan-Meier median detection delay accounting for right-censored undetected events."""
    if len(times) == 0 or not np.any(observed):
        return None
    uniq_t = np.sort(np.unique(times[observed]))
    surv = 1.0
    n_total = len(times)
    for t in uniq_t:
        at_risk = int(np.sum(times >= t))
        events_at_t = int(np.sum((times == t) & observed))
        if at_risk > 0:
            surv *= 1.0 - events_at_t / at_risk
        if surv <= 0.5:
            return float(t)
    # If >50% censored at max_horizon, median is not reached within follow-up
    return None


def logrank_delay_test(
    times_a: np.ndarray, obs_a: np.ndarray, times_b: np.ndarray, obs_b: np.ndarray
) -> float:
    """Two-sample log-rank test comparing time-to-detection curves (right-censored at max_horizon)."""
    t_all = np.concatenate([times_a, times_b])
    o_all = np.concatenate([obs_a, obs_b])
    g_all = np.concatenate([np.zeros(len(times_a), dtype=int), np.ones(len(times_b), dtype=int)])
    event_times = np.sort(np.unique(t_all[o_all]))
    if len(event_times) == 0:
        return 1.0

    O1_minus_E1 = 0.0
    V = 0.0
    for t in event_times:
        n1 = float(np.sum((t_all >= t) & (g_all == 0)))
        n2 = float(np.sum((t_all >= t) & (g_all == 1)))
        n = n1 + n2
        if n <= 1.0:
            continue
        d1 = float(np.sum((t_all == t) & o_all & (g_all == 0)))
        d2 = float(np.sum((t_all == t) & o_all & (g_all == 1)))
        d = d1 + d2
        e1 = d * (n1 / n)
        O1_minus_E1 += d1 - e1
        V += (n1 * n2 * d * (n - d)) / (n * n * (n - 1.0))

    if V <= 1e-12:
        return 1.0
    z2 = (O1_minus_E1 ** 2) / V
    return float(stats.chi2.sf(z2, df=1))


def evaluate_detector(
    alarms: np.ndarray,
    events: list,
    truth_mask: np.ndarray,
    win_start: int,
    win_end: int,
    onset_start: int | None = None,
    onset_end: int | None = None,
    horizons: tuple = (7, 14, 21),
    max_horizon: int = 60,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Evaluate alarms on [win_start, win_end) and events in [onset_start, onset_end)."""
    if onset_start is None:
        onset_start = win_start
    if onset_end is None:
        onset_end = win_end
    K, T = alarms.shape
    eval_events = [ev for ev in events if onset_start <= ev["onset_idx"] < onset_end]
    n_ev = len(eval_events)
    ev_states = np.array([ev["state_idx"] for ev in eval_events], dtype=int)
    ev_onsets = np.array([ev["onset_idx"] for ev in eval_events], dtype=int)

    det_indicators = {h: np.zeros(n_ev, dtype=bool) for h in horizons}
    det_max = np.zeros(n_ev, dtype=bool)
    delays_censored = np.zeros(n_ev, dtype=np.float64)
    delays_detected = []

    for idx, ev in enumerate(eval_events):
        i = ev["state_idx"]
        t0 = ev["onset_idx"]
        hi_max = min(win_end, t0 + max_horizon + 1)
        delays_censored[idx] = float(min(max_horizon, max(0, win_end - 1 - t0)))
        seg = alarms[i, t0:hi_max]
        if seg.any():
            first_d = int(np.argmax(seg))
            det_max[idx] = True
            delays_censored[idx] = float(first_d)
            delays_detected.append(float(first_d))
            for h in horizons:
                if first_d <= h:
                    det_indicators[h][idx] = True

    alm_win = alarms[:, win_start:win_end]
    tru_win = truth_mask[:, win_start:win_end]
    total_alarms = int(alm_win.sum())
    false_alarms = int((alm_win & ~tru_win).sum())
    fdp = float(false_alarms / total_alarms) if total_alarms > 0 else 0.0
    non_elev = int((~tru_win).sum())
    far_outside = float(false_alarms / non_elev) if non_elev > 0 else 0.0

    # State-level cluster bootstrap 95% CI for FDP and FAR
    rng = np.random.default_rng(seed)
    fa_per_state = (alm_win & ~tru_win).sum(axis=1).astype(np.float64)
    tot_per_state = alm_win.sum(axis=1).astype(np.float64)
    boot_fdps = []
    if total_alarms > 0 and n_boot > 0:
        for _ in range(n_boot):
            pick = rng.integers(0, K, size=K)
            denom = tot_per_state[pick].sum()
            if denom > 0:
                boot_fdps.append(fa_per_state[pick].sum() / denom)
        fdp_ci = (
            [float(np.percentile(boot_fdps, 2.5)), float(np.percentile(boot_fdps, 97.5))]
            if boot_fdps
            else [0.0, 0.0]
        )
    else:
        fdp_ci = [0.0, 0.0]

    out = {
        "n_events": n_ev,
        "fdp": fdp,
        "fdp_ci": fdp_ci,
        "total_alarms": total_alarms,
        "false_alarms": false_alarms,
        "far_outside": far_outside,
        "detected_max": int(det_max.sum()),
        "det_max_rate": float(det_max.mean()) if n_ev > 0 else 0.0,
        "median_delay": float(np.median(delays_detected)) if delays_detected else None,
        "km_median_delay": km_median_delay(delays_censored, det_max),
        "delays_censored": delays_censored,
        "det_max_obs": det_max,
        "ev_states": ev_states,
        "ev_onsets": ev_onsets,
        "n_states": K,
    }
    for h in horizons:
        out[f"det_{h}"] = float(det_indicators[h].mean()) if n_ev > 0 else 0.0
        out[f"ind_{h}"] = det_indicators[h]
    return out
