"""Surveillance operating statistics (roadmap 3.2-3.3; review M6, M7, Minor 13).

- ``false_alarm_rate_per_year``  false alarms per panel-year and per stream-year
- ``null_arl``                   average run length to the first panel alarm under a null run
- ``alarm_timing``               first-alarm offsets relative to event onsets ([-7, -1] early alarms,
                                 day-0 continuation share, delay by onset weekday)
- ``rates_by_weekday``           FAR / alarm counts by reporting weekday
- ``quiet_cells``                cells whose trailing L-day window is entirely non-elevated (finite-memory subsets)
"""

from __future__ import annotations

import numpy as np


def false_alarm_rate_per_year(alarms: np.ndarray, truth: np.ndarray | None, s_lo: int, s_hi: int,
                              days_per_year: float = 365.25) -> dict:
    a = alarms[:, s_lo:s_hi]
    fa = a if truth is None else (a & ~truth[:, s_lo:s_hi])
    years = max(s_hi - s_lo, 1) / days_per_year
    K = alarms.shape[0]
    return {
        "false_alarms": int(fa.sum()),
        "false_alarm_days": int(fa.any(axis=0).sum()),
        "per_panel_year": float(fa.sum() / years),
        "alarm_days_per_year": float(fa.any(axis=0).sum() / years),
        "per_stream_year": float(fa.sum() / (years * K)),
        "years": float(years),
    }


def false_alarm_episodes(alarms: np.ndarray, truth: np.ndarray, s_lo: int, s_hi: int,
                         days_per_year: float = 365.25, merge_gap: int = 2) -> dict:
    """Episode-level false alarms (review M5): runs of alarm days of one jurisdiction inside [s_lo, s_hi),
    where runs separated by at most ``merge_gap`` alarm-free days are merged (so that a Sunday-Monday
    closure does not split an episode), counted as false when no day of the merged run is elevated."""
    a = np.asarray(alarms[:, s_lo:s_hi], dtype=bool)
    tr = np.asarray(truth[:, s_lo:s_hi], dtype=bool)
    years = max(s_hi - s_lo, 1) / days_per_year
    n_ep, n_false, lengths = 0, 0, []
    for i in range(a.shape[0]):
        idx = np.flatnonzero(a[i])
        if idx.size == 0:
            continue
        starts = [int(idx[0])]
        ends = []
        for prev, cur in zip(idx[:-1], idx[1:]):
            if cur - prev > merge_gap + 1:
                ends.append(int(prev) + 1)
                starts.append(int(cur))
        ends.append(int(idx[-1]) + 1)
        for lo, hi in zip(starts, ends):
            n_ep += 1
            if not tr[i, lo:hi].any():
                n_false += 1
                lengths.append(int(a[i, lo:hi].sum()))
    return {"episodes": n_ep, "false_episodes": n_false, "false_episodes_per_panel_year": float(n_false / years),
            "mean_false_episode_alarm_days": float(np.mean(lengths)) if lengths else 0.0,
            "merge_gap": int(merge_gap), "years": float(years)}


def null_arl(alarm_day_matrix: np.ndarray) -> dict:
    """``alarm_day_matrix`` (n_reps, n_days) bool: any panel alarm per day in null runs.

    Returns the restricted mean time to the first alarm (censored at n_days), the share of censored
    runs, and the renewal estimate n_days / mean number of alarm days (ARL if alarms were renewals)."""
    M = np.asarray(alarm_day_matrix, dtype=bool)
    n_reps, n_days = M.shape
    first = np.where(M.any(axis=1), M.argmax(axis=1) + 1, n_days)
    cens = ~M.any(axis=1)
    mean_alarm_days = M.sum(axis=1).mean()
    return {
        "rmst_first_alarm": float(first.mean()),
        "share_censored": float(cens.mean()),
        "n_days": int(n_days),
        "renewal_arl": float(n_days / mean_alarm_days) if mean_alarm_days > 0 else float("inf"),
    }


def alarm_timing(alarms: np.ndarray, events: list, onset_lo: int, onset_hi: int, max_h: int = 60,
                 early: int = 7, weekday_of=None) -> dict:
    rows = []
    for ev in events:
        i, t0 = ev["state_idx"], ev["onset_idx"]
        if not (onset_lo <= t0 < onset_hi):
            continue
        seg = alarms[i, t0: min(alarms.shape[1], t0 + max_h + 1)]
        first = int(np.argmax(seg)) if seg.any() else None
        pre = alarms[i, max(0, t0 - early): t0]
        rows.append({
            "state": int(i), "onset": int(t0), "first_alarm_offset": first,
            "early_alarm": bool(pre.any()),
            "day0_alarm": bool(alarms[i, t0]),
            "day0_continuation": bool(alarms[i, t0] and t0 > 0 and alarms[i, t0 - 1]),
            "onset_weekday": int(weekday_of(t0)) if weekday_of is not None else int(t0 % 7),
        })
    n = len(rows)
    if n == 0:
        return {"n_events": 0, "rows": []}
    offs = [r["first_alarm_offset"] for r in rows if r["first_alarm_offset"] is not None]
    by_wd = {}
    for w in range(7):
        sub = [r["first_alarm_offset"] for r in rows if r["onset_weekday"] == w and r["first_alarm_offset"] is not None]
        nw = sum(1 for r in rows if r["onset_weekday"] == w)
        by_wd[w] = {"n_events": nw, "n_detected": len(sub), "median_delay": float(np.median(sub)) if sub else None}
    # reporting weekday on which the first alarm of each detected event falls
    first_wd = {w: 0 for w in range(7)}
    for r in rows:
        if r["first_alarm_offset"] is not None:
            t1 = r["onset"] + r["first_alarm_offset"]
            first_wd[int(weekday_of(t1)) if weekday_of is not None else int(t1 % 7)] += 1
    hist = np.bincount(np.clip(offs, 0, max_h), minlength=max_h + 1).tolist() if offs else []
    return {
        "n_events": n,
        "share_early_alarm": float(np.mean([r["early_alarm"] for r in rows])),
        "share_day0_alarm": float(np.mean([r["day0_alarm"] for r in rows])),
        "share_day0_continuation": float(np.mean([r["day0_continuation"] for r in rows])),
        "first_alarm_offset_hist": hist,
        "delay_by_onset_weekday": by_wd,
        "first_alarm_weekday_counts": first_wd,
        "rows": rows,
    }


def rates_by_weekday(alarms: np.ndarray, truth: np.ndarray, s_lo: int, s_hi: int, weekday_index: np.ndarray) -> dict:
    out = {}
    a, t = alarms[:, s_lo:s_hi], truth[:, s_lo:s_hi]
    wd = np.asarray(weekday_index)[s_lo:s_hi]
    for w in range(7):
        sel = wd == w
        fa = int((a[:, sel] & ~t[:, sel]).sum())
        ne = int((~t[:, sel]).sum())
        ta = int((a[:, sel] & t[:, sel]).sum())
        nt = int(t[:, sel].sum())
        out[w] = {"false_alarms": fa, "nonelevated_cells": ne, "far": fa / ne if ne else None,
                  "alarms": int(a[:, sel].sum()),
                  # alarm rate in elevated (event) cells: the detection-side counterpart of the FAR
                  "elevated_alarms": ta, "elevated_cells": nt, "elevated_alarm_rate": ta / nt if nt else None}
    return out


def quiet_cells(truth: np.ndarray, L: int, s_lo: int, s_hi: int) -> np.ndarray:
    """(K, T) bool: cell (i, s) in [s_lo, s_hi) whose calendar window [s-L+1, s] is all non-elevated."""
    K, T = truth.shape
    elev = truth.astype(np.int64)
    cs = np.concatenate([np.zeros((K, 1), dtype=np.int64), np.cumsum(elev, axis=1)], axis=1)
    out = np.zeros((K, T), dtype=bool)
    for s in range(max(s_lo, L - 1), s_hi):
        out[:, s] = (cs[:, s + 1] - cs[:, s - L + 1]) == 0
    return out
