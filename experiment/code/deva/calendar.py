"""Reporting-calendar utilities: F_{s-1}-measurable closed-reporting-day detection (roadmap 2.1)."""

from __future__ import annotations

import numpy as np


def panel_arrivals(dx: np.ndarray) -> np.ndarray:
    """A_panel(s) = sum_i dX_i(s): total new notifications at reporting day s."""
    return np.asarray(dx, dtype=np.float64).sum(axis=0)


def weekday_activity(a_panel: np.ndarray, window: int = 56, period: int = 7, min_days: int = 14) -> np.ndarray:
    """omega_s = mean_{s' in [s-window, s), s' = s mod period} A(s') / mean_{s' in [s-window, s)} A(s').

    Only reporting days strictly before s enter, so omega_s is F_{s-1}-measurable.  Days with
    fewer than ``min_days`` of history, or no same-weekday day, or zero activity, get omega = 1.
    """
    T = len(a_panel)
    omega = np.ones(T, dtype=np.float64)
    for s in range(T):
        lo = max(0, s - window)
        if s - lo < min_days:
            continue
        seg = a_panel[lo:s]
        tot = float(seg.mean())
        if tot <= 0.0:
            continue
        idx = np.arange(lo, s)
        same = seg[(idx % period) == (s % period)]
        if len(same) == 0:
            continue
        omega[s] = float(same.mean()) / tot
    return omega


def closed_days(dx: np.ndarray, omega_closed: float = 0.05, window: int = 56, period: int = 7,
                is_weekly: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return (closed mask (T,), omega (T,)).  Weekly panels: omega == 1, nothing closed."""
    T = dx.shape[1]
    if is_weekly:
        return np.zeros(T, dtype=bool), np.ones(T)
    omega = weekday_activity(panel_arrivals(dx), window=window, period=period)
    return omega < omega_closed, omega
