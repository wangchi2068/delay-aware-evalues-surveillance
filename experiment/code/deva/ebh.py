"""e-BH, BH, Holm and the e-BH truncation map T_{m,alpha}."""

from __future__ import annotations

import numpy as np


def e_bh(e_vals: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, int]:
    """Apply e-BH to a 1D array of e-values; returns (rejected_mask, k_star)."""
    e_vals = np.asarray(e_vals, dtype=np.float64)
    m = len(e_vals)
    if m == 0:
        return np.zeros(0, dtype=bool), 0
    order = np.argsort(-e_vals, kind="mergesort")
    sorted_e = e_vals[order]
    ks = np.arange(1, m + 1, dtype=np.float64)
    thresholds = m / (alpha * ks)
    hits = np.where(sorted_e >= thresholds)[0]
    if len(hits) == 0:
        return np.zeros(m, dtype=bool), 0
    k_star = int(hits[-1] + 1)
    rejected = np.zeros(m, dtype=bool)
    rejected[order[:k_star]] = True
    return rejected, k_star


def truncation_map(x: np.ndarray, m: int, alpha: float) -> np.ndarray:
    """Exact e-BH floor truncation map T_{m,alpha}(x) (Wang & Ramdas 2022)."""
    out = np.zeros_like(x, dtype=np.float64)
    low = 1.0 / alpha
    high = m / alpha
    mask_mid = (x >= low) & (x < high)
    mask_hi = x >= high
    if np.any(mask_mid):
        k_req = np.ceil(m / (alpha * x[mask_mid]))
        out[mask_mid] = m / (alpha * k_req)
    if np.any(mask_hi):
        out[mask_hi] = high
    return out


def benjamini_hochberg(p_vals: np.ndarray, alpha: float) -> np.ndarray:
    """Standard BH step-up at level alpha over a 1D array of p-values."""
    m = len(p_vals)
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p_vals, kind="mergesort")
    sorted_p = p_vals[order]
    thresholds = alpha * np.arange(1, m + 1, dtype=np.float64) / m
    hits = np.where(sorted_p <= thresholds)[0]
    rej = np.zeros(m, dtype=bool)
    if len(hits) > 0:
        k_star = hits[-1] + 1
        rej[order[:k_star]] = True
    return rej


def holm_bonferroni(p_values: list) -> list:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = p_values[idx] * (m - rank)
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return [float(x) for x in adj]
