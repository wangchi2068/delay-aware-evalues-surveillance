"""Dependence-respecting bootstrap intervals (roadmap 3.3, review M7 / Minor 12).

``block_bootstrap_rates``: circular moving-block bootstrap over *reporting days* with all streams kept
together on each resampled day, so cross-state dependence (shared waves, shared reporting calendar) and
serial dependence up to the block length are preserved.  Replaces the 16-state independent bootstrap.

``cluster_bootstrap_detection``: resamples wave clusters of events (events whose onsets are within
``gap`` days are one cluster), for detection proportions.
"""

from __future__ import annotations

import numpy as np


def block_bootstrap_rates(alarms: np.ndarray, truth: np.ndarray, win_start: int, win_end: int,
                          block_len: int = 28, n_boot: int = 2000, seed: int = 42, level: float = 0.95) -> dict:
    a = alarms[:, win_start:win_end]
    t = truth[:, win_start:win_end]
    fa = (a & ~t).sum(axis=0).astype(np.float64)
    tot = a.sum(axis=0).astype(np.float64)
    ne = (~t).sum(axis=0).astype(np.float64)
    n = fa.size
    if n == 0:
        return {"fdp_ci": [0.0, 0.0], "far_ci": [0.0, 0.0], "block_len": block_len, "n_boot": 0}
    L = max(1, min(block_len, n))
    n_blocks = int(np.ceil(n / L))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]) % n
    idx = idx.reshape(n_boot, -1)[:, :n]
    fa_b, tot_b, ne_b = fa[idx].sum(axis=1), tot[idx].sum(axis=1), ne[idx].sum(axis=1)
    fdp_b = np.where(tot_b > 0, fa_b / np.maximum(tot_b, 1.0), 0.0)
    far_b = np.where(ne_b > 0, fa_b / np.maximum(ne_b, 1.0), 0.0)
    q = [(1 - level) / 2 * 100, (1 + level) / 2 * 100]
    return {
        "fdp": float(fa.sum() / tot.sum()) if tot.sum() > 0 else 0.0,
        "far": float(fa.sum() / ne.sum()) if ne.sum() > 0 else 0.0,
        "fdp_ci": [float(x) for x in np.percentile(fdp_b, q)],
        "far_ci": [float(x) for x in np.percentile(far_b, q)],
        "fdp_se": float(np.std(fdp_b, ddof=1)), "far_se": float(np.std(far_b, ddof=1)),
        "block_len": int(L), "n_boot": int(n_boot), "method": "circular moving-block bootstrap over days, streams kept together",
    }


def wave_clusters(onsets: np.ndarray, gap: int = 21) -> np.ndarray:
    """Cluster ids for events whose sorted onsets are within ``gap`` days of the previous one."""
    onsets = np.asarray(onsets)
    if onsets.size == 0:
        return np.zeros(0, dtype=int)
    order = np.argsort(onsets, kind="mergesort")
    ids = np.zeros(onsets.size, dtype=int)
    cid, last = 0, onsets[order[0]]
    for k in order:
        if onsets[k] - last > gap:
            cid += 1
        ids[k] = cid
        last = onsets[k]
    return ids


def cluster_bootstrap_detection(indicators: np.ndarray, cluster_ids: np.ndarray, n_boot: int = 5000,
                                seed: int = 7, level: float = 0.95) -> dict:
    ind = np.asarray(indicators, dtype=np.float64)
    cl = np.asarray(cluster_ids)
    if ind.size == 0:
        return {"rate": 0.0, "ci": [0.0, 0.0], "n_clusters": 0}
    uc = np.unique(cl)
    sums = np.array([ind[cl == c].sum() for c in uc])
    cnts = np.array([(cl == c).sum() for c in uc], dtype=np.float64)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uc), size=(n_boot, len(uc)))
    rates = sums[pick].sum(axis=1) / np.maximum(cnts[pick].sum(axis=1), 1.0)
    q = [(1 - level) / 2 * 100, (1 + level) / 2 * 100]
    return {"rate": float(ind.mean()), "ci": [float(x) for x in np.percentile(rates, q)], "n_clusters": int(len(uc)),
            "method": "wave-cluster bootstrap"}
