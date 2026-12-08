"""Event definitions (elevated periods), truth matrices and alarm episodes (77d7f28 numerics)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .inference import kish_effective_clusters


def _rolling_centered_mean_in_split(arr: np.ndarray, win: int) -> np.ndarray:
    """Centered rolling mean strictly within a split without crossing split boundaries."""
    return pd.Series(arr).rolling(win, center=True, min_periods=max(2, win // 2)).mean().to_numpy()


def build_events_daily(
    final_counts: np.ndarray,
    dates: np.ndarray,
    win_start: int = 0,
    win_end: int | None = None,
    onset_mult: float = 1.5,
    persist_days: int = 14,
    min_gap: int = 56,
    end_mult: float = 1.25,
    end_persist: int = 14,
    max_dur: int = 220,
    lookback_onset: int = 28,
    lookback_end: int = 56,
) -> list:
    """Split-safe matured outbreak event detection on daily counts.

    Only uses counts inside [max(0, win_start - lookback_end), win_end) and isolates smoothing
    strictly within that range (never crosses win_end into held-out data when run on dev).
    """
    K, T = final_counts.shape
    if win_end is None:
        win_end = T
    seg_lo = max(0, win_start - lookback_end)
    events = []
    for i in range(K):
        s_local = _rolling_centered_mean_in_split(final_counts[i, seg_lo:win_end], 7)
        t_local = max(lookback_onset, win_start - seg_lo)
        last_onset = -min_gap - 1
        n_loc = len(s_local)
        while t_local < n_loc - persist_days:
            if t_local - last_onset < min_gap:
                t_local += 1
                continue
            ref_min = np.min(s_local[max(0, t_local - lookback_onset) : t_local])
            thresh = onset_mult * ref_min
            if ref_min > 0.0 and s_local[t_local] >= thresh and np.all(s_local[t_local : t_local + persist_days] >= thresh):
                onset_abs = seg_lo + t_local
                end_abs = min(win_end, onset_abs + max_dur)
                j = t_local + persist_days
                while j <= min(n_loc - end_persist, t_local + max_dur - end_persist):
                    end_ref = np.min(s_local[max(0, j - lookback_end) : j])
                    if np.all(s_local[j : j + end_persist] < end_mult * end_ref):
                        end_abs = seg_lo + j + end_persist
                        break
                    j += 1
                if onset_abs >= win_start:
                    events.append(
                        {
                            "state_idx": i,
                            "onset_idx": int(onset_abs),
                            "end_idx": int(end_abs),
                            "onset_date": str(dates[onset_abs]),
                            "end_date": str(dates[min(T - 1, end_abs - 1)]),
                            "median_count": float(np.median(final_counts[i, onset_abs:end_abs])),
                            "peak_smooth": float(np.max(s_local[t_local : min(n_loc, t_local + 28)])),
                        }
                    )
                last_onset = t_local
                t_local = max(t_local + min_gap, end_abs - seg_lo)
            else:
                t_local += 1
    return events


def build_events_weekly(
    final_counts: np.ndarray,
    dates: np.ndarray,
    win_start: int = 0,
    win_end: int | None = None,
    onset_mult: float = 1.5,
    persist_weeks: int = 2,
    min_gap: int = 12,
    end_mult: float = 1.25,
    end_persist: int = 2,
    max_dur: int = 32,
    lookback_onset: int = 12,
    lookback_end: int = 16,
    min_abs: float = 5.0,
) -> list:
    """Split-safe weekly analogue of matured outbreak event construction for SurvStat Influenza."""
    K, T = final_counts.shape
    if win_end is None:
        win_end = T
    seg_lo = max(0, win_start - lookback_end)
    events = []
    for i in range(K):
        s_local = _rolling_centered_mean_in_split(final_counts[i, seg_lo:win_end], 3)
        t_local = max(lookback_onset, win_start - seg_lo)
        last_onset = -min_gap - 1
        n_loc = len(s_local)
        while t_local < n_loc - persist_weeks:
            if t_local - last_onset < min_gap:
                t_local += 1
                continue
            ref_min = np.min(s_local[max(0, t_local - lookback_onset) : t_local])
            thresh = max(min_abs, onset_mult * ref_min)
            if s_local[t_local] >= thresh and np.all(s_local[t_local : t_local + persist_weeks] >= thresh):
                onset_abs = seg_lo + t_local
                end_abs = min(win_end, onset_abs + max_dur)
                j = t_local + persist_weeks
                while j <= min(n_loc - end_persist, t_local + max_dur - end_persist):
                    end_ref = np.min(s_local[max(0, j - lookback_end) : j])
                    if np.all(s_local[j : j + end_persist] < max(min_abs * 0.8, end_mult * end_ref)):
                        end_abs = seg_lo + j + end_persist
                        break
                    j += 1
                if onset_abs >= win_start:
                    events.append(
                        {
                            "state_idx": i,
                            "onset_idx": int(onset_abs),
                            "end_idx": int(end_abs),
                            "onset_date": str(dates[onset_abs]),
                            "end_date": str(dates[min(T - 1, end_abs - 1)]),
                            "median_count": float(np.median(final_counts[i, onset_abs:end_abs])),
                            "peak_smooth": float(np.max(s_local[t_local : min(n_loc, t_local + 6)])),
                        }
                    )
                last_onset = t_local
                t_local = max(t_local + min_gap, end_abs - seg_lo)
            else:
                t_local += 1
    return events


def build_truth_matrix(
    events: list, K: int, T: int, win_start: int, win_end: int
) -> np.ndarray:
    """Build boolean (K, T) truth matrix clipped strictly to [win_start, win_end)."""
    truth = np.zeros((K, T), dtype=bool)
    for ev in events:
        lo = max(win_start, ev["onset_idx"])
        hi = min(win_end, ev["end_idx"])
        if hi > lo:
            truth[ev["state_idx"], lo:hi] = True
    return truth


def build_truth_matrix_padded(
    events: list,
    K: int,
    T: int,
    win_start: int,
    win_end: int,
    pad_before: int = 0,
    pad_after: int = 0,
) -> np.ndarray:
    """Truth matrix whose event intervals are padded by ``pad_before``/``pad_after`` days.

    Each event contributes ``[onset - pad_before, end + pad_after)`` clipped to
    ``[win_start, win_end)``. With zero padding this reproduces ``build_truth_matrix``.
    """
    truth = np.zeros((K, T), dtype=bool)
    for ev in events:
        lo = max(win_start, int(ev["onset_idx"]) - int(pad_before))
        hi = min(win_end, int(ev["end_idx"]) + int(pad_after))
        if hi > lo:
            truth[int(ev["state_idx"]), lo:hi] = True
    return truth


def extract_alarm_episodes(
    alarms: np.ndarray, win_start: int = 0, win_end: int | None = None
) -> list[dict]:
    """Maximal contiguous alarm runs per state inside ``[win_start, win_end)``.

    Returns one dict per episode with absolute half-open bounds ``[start_idx, end_idx)``
    and ``length = end_idx - start_idx``. Episodes therefore partition all alarm cells.
    """
    K, T = alarms.shape
    if win_end is None:
        win_end = T
    win_start = max(0, int(win_start))
    win_end = min(T, int(win_end))
    episodes: list[dict] = []
    if win_end <= win_start:
        return episodes
    for i in range(K):
        idx = np.flatnonzero(alarms[i, win_start:win_end])
        if idx.size == 0:
            continue
        run_start = prev = int(idx[0])
        for cur in idx[1:]:
            cur = int(cur)
            if cur == prev + 1:
                prev = cur
                continue
            episodes.append(
                {
                    "state_idx": i,
                    "start_idx": win_start + run_start,
                    "end_idx": win_start + prev + 1,
                    "length": prev - run_start + 1,
                }
            )
            run_start = prev = cur
        episodes.append(
            {
                "state_idx": i,
                "start_idx": win_start + run_start,
                "end_idx": win_start + prev + 1,
                "length": prev - run_start + 1,
            }
        )
    return episodes


def _episode_overlaps_truth(ep: dict, truth_mask: np.ndarray) -> bool:
    return bool(truth_mask[ep["state_idx"], ep["start_idx"] : ep["end_idx"]].any())


def evaluate_episode_metrics(
    alarms: np.ndarray,
    events: list,
    truth_mask: np.ndarray,
    win_start: int,
    win_end: int,
    tolerance_pads: tuple = (7, 14),
) -> dict:
    """Episode-level FDP, alarm persistence, and tolerance-window FDP.

    ``episode_fdp`` treats each maximal contiguous alarm run as one unit and counts it
    false when it does not overlap any true event interval. ``alarm_persistence`` is
    total alarm cells divided by the number of episodes. For each pad ``p`` in
    ``tolerance_pads`` the truth intervals are expanded by ``p`` days on both sides;
    both cell-level (``fdp_tol{p}``) and episode-level (``episode_fdp_tol{p}``) FDP are
    returned.
    """
    K, T = alarms.shape
    win_start = max(0, int(win_start))
    win_end = min(T, int(win_end))
    alm_win = alarms[:, win_start:win_end]
    total_alarm_cells = int(alm_win.sum())
    episodes = extract_alarm_episodes(alarms, win_start, win_end)
    n_episodes = len(episodes)
    false_episodes = sum(1 for ep in episodes if not _episode_overlaps_truth(ep, truth_mask))
    lengths = np.array([ep["length"] for ep in episodes], dtype=np.float64)
    out = {
        "n_episodes": int(n_episodes),
        "false_episodes": int(false_episodes),
        "episode_fdp": float(false_episodes / n_episodes) if n_episodes > 0 else 0.0,
        "total_alarm_cells": total_alarm_cells,
        "false_alarm_cells": int((alm_win & ~truth_mask[:, win_start:win_end]).sum()),
        "cell_fdp": (
            float((alm_win & ~truth_mask[:, win_start:win_end]).sum() / total_alarm_cells)
            if total_alarm_cells > 0
            else 0.0
        ),
        "alarm_persistence": float(total_alarm_cells / n_episodes) if n_episodes > 0 else 0.0,
        "episode_length_mean": float(lengths.mean()) if n_episodes > 0 else 0.0,
        "episode_length_median": float(np.median(lengths)) if n_episodes > 0 else 0.0,
        "tolerance": {},
    }
    for pad in tolerance_pads:
        pad = int(pad)
        truth_pad = build_truth_matrix_padded(events, K, T, win_start, win_end, pad, pad)
        false_cells = int((alm_win & ~truth_pad[:, win_start:win_end]).sum())
        false_eps = sum(1 for ep in episodes if not _episode_overlaps_truth(ep, truth_pad))
        out["tolerance"][str(pad)] = {
            "pad_days": pad,
            "cell_fdp": float(false_cells / total_alarm_cells) if total_alarm_cells > 0 else 0.0,
            "false_alarm_cells": false_cells,
            "episode_fdp": float(false_eps / n_episodes) if n_episodes > 0 else 0.0,
            "false_episodes": int(false_eps),
        }
        out[f"fdp_tol{pad}"] = out["tolerance"][str(pad)]["cell_fdp"]
        out[f"episode_fdp_tol{pad}"] = out["tolerance"][str(pad)]["episode_fdp"]
    return out
