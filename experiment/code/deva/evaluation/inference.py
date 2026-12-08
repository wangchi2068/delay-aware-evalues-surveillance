"""Paired inference between detectors: sign-flip and LOO cluster tests, Newcombe CI, Kish clusters (77d7f28)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..ebh import holm_bonferroni  # noqa: F401  (re-export)


def kish_effective_clusters(cluster_sizes) -> float:
    """Kish effective number of clusters ``(sum n_i)^2 / sum n_i^2``."""
    sizes = np.asarray(cluster_sizes, dtype=np.float64)
    if sizes.size == 0 or np.sum(sizes ** 2) <= 0.0:
        return 0.0
    return float(np.sum(sizes) ** 2 / np.sum(sizes ** 2))


def _signflip_permutation_p(
    cluster_sum_diff: np.ndarray,
    cluster_sizes: np.ndarray,
    observed_diff: float,
    max_exact_clusters: int = 16,
    n_perm: int = 20000,
    seed: int = 7,
) -> tuple[float, str, int]:
    """Two-sided sign-flip permutation p-value on cluster-level paired contributions.

    Under the sharp null, the A/B labels of each matched cluster are exchangeable, so
    each cluster's signed contribution may be flipped. With ``N_c`` clusters the exact
    distribution enumerates all ``2**N_c`` sign assignments; larger designs fall back
    to Monte Carlo.
    """
    c_sum = np.asarray(cluster_sum_diff, dtype=np.float64)
    c_sizes = np.asarray(cluster_sizes, dtype=np.float64)
    n_clusters = int(c_sum.size)
    n_tot = float(c_sizes.sum())
    if n_clusters == 0 or n_tot <= 0.0:
        return 1.0, "degenerate", 0
    tol = 1e-12
    if n_clusters <= max_exact_clusters:
        codes = np.arange(1 << n_clusters, dtype=np.int64)[:, None]
        bits = (codes >> np.arange(n_clusters, dtype=np.int64)[None, :]) & 1
        signs = 1.0 - 2.0 * bits
        perm_stats = (signs @ c_sum) / n_tot
        p = float(np.mean(np.abs(perm_stats) >= abs(observed_diff) - tol))
        return p, "exact", int(1 << n_clusters)
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n_clusters))
    perm_stats = (signs @ c_sum) / n_tot
    exceed = int(np.sum(np.abs(perm_stats) >= abs(observed_diff) - tol))
    return float((1.0 + exceed) / (1.0 + n_perm)), "monte-carlo", int(n_perm)


def _leave_one_cluster_out(
    cluster_sum_diff: np.ndarray,
    cluster_sizes: np.ndarray,
    max_exact_clusters: int = 16,
    n_perm: int = 20000,
    seed: int = 7,
) -> dict:
    """Event-weighted paired difference and sign-flip p when each cluster is dropped."""
    c_sum = np.asarray(cluster_sum_diff, dtype=np.float64)
    c_sizes = np.asarray(cluster_sizes, dtype=np.float64)
    n_clusters = int(c_sum.size)
    diffs: list[float] = []
    pvals: list[float] = []
    for j in range(n_clusters):
        keep = np.ones(n_clusters, dtype=bool)
        keep[j] = False
        denom = float(c_sizes[keep].sum())
        if denom <= 0.0:
            continue
        diff_j = float(c_sum[keep].sum() / denom)
        p_j, _, _ = _signflip_permutation_p(
            c_sum[keep], c_sizes[keep], diff_j, max_exact_clusters, n_perm, seed
        )
        diffs.append(diff_j)
        pvals.append(p_j)
    return {
        "loo_diff": diffs,
        "loo_diff_min": float(min(diffs)) if diffs else 0.0,
        "loo_diff_max": float(max(diffs)) if diffs else 0.0,
        "loo_signflip_p": pvals,
        "loo_signflip_p_min": float(min(pvals)) if pvals else 1.0,
        "loo_signflip_p_max": float(max(pvals)) if pvals else 1.0,
    }


def newcombe_paired_ci(a: int, b: int, c: int, d: int, alpha: float = 0.05) -> list:
    """Exact Newcombe (1998) Method 10 hybrid score 95% CI for paired proportion difference.

    Table counts: a = both detect, b = A only, c = B only, d = neither.
    p_A = (a + b) / n, p_B = (a + c) / n, diff = (b - c) / n.
    """
    n = a + b + c + d
    if n == 0:
        return [0.0, 0.0]
    z = stats.norm.ppf(1.0 - alpha / 2.0)

    def _wilson(k: int) -> tuple[float, float, float]:
        p = k / n
        denom = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / denom
        half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
        return p, center - half, center + half

    p1, l1, u1 = _wilson(a + b)
    p2, l2, u2 = _wilson(a + c)
    diff = p1 - p2

    # Paired correlation phi (Newcombe 1998 Eq. 10)
    m1, m0, n1, n0 = a + b, c + d, a + c, b + d
    denom_phi = np.sqrt(float(m1) * float(m0) * float(n1) * float(n0))
    if denom_phi <= 0.0:
        phi = 0.0
    else:
        num = float(a * d - b * c)
        # Newcombe (1998) Method 10 applies continuity-style shrinkage only when ad - bc > 0
        num_adj = max(0.0, num - n / 2.0) if num > 0.0 else num
        phi = float(np.clip(num_adj / denom_phi, -1.0, 1.0))

    dl1, du1 = p1 - l1, u1 - p1
    dl2, du2 = p2 - l2, u2 - p2
    lo = diff - np.sqrt(max(0.0, dl1 * dl1 - 2.0 * phi * dl1 * du2 + du2 * du2))
    hi = diff + np.sqrt(max(0.0, du1 * du1 - 2.0 * phi * du1 * dl2 + dl2 * dl2))
    return [float(max(-1.0, lo)), float(min(1.0, hi))]


def paired_comparison(
    res_a: dict,
    res_b: dict,
    horizon: int = 14,
    cluster_gap: int = 21,
    n_boot: int = 1000,
    n_wave_boot: int = 10000,
    seed: int = 7,
    max_exact_clusters: int = 16,
    n_signflip: int = 20000,
) -> dict:
    """Paired detection comparison with wave-cluster bootstrap/tests, cluster sign-flip, and LOO.

    Existing wave-cluster bootstrap and cluster-robust ``t_{N_c-1}`` outputs are retained.
    New outputs add the exact cluster-label sign-flip permutation p-value (Monte Carlo
    when ``2**N_c`` is large), Kish effective cluster count, cluster sizes, and
    leave-one-cluster-out ranges for both the event-weighted difference and the
    sign-flip p-value.
    """
    ind_a = res_a[f"ind_{horizon}"].astype(np.float64)
    ind_b = res_b[f"ind_{horizon}"].astype(np.float64)
    a = int(np.sum((ind_a > 0.5) & (ind_b > 0.5)))
    b = int(np.sum((ind_a > 0.5) & ~(ind_b > 0.5)))
    c = int(np.sum(~(ind_a > 0.5) & (ind_b > 0.5)))
    d = int(np.sum(~(ind_a > 0.5) & ~(ind_b > 0.5)))
    if b + c == 0:
        p_mcnemar = 1.0
    else:
        p_mcnemar = float(stats.binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue)

    p_logrank = _logrank(
        res_a["delays_censored"], res_a["det_max_obs"],
        res_b["delays_censored"], res_b["det_max_obs"],
    )
    # Exact paired sign test on unambiguous earliest-detection orderings across shared events
    ta, oa = res_a["delays_censored"], res_a["det_max_obs"]
    tb, ob = res_b["delays_censored"], res_b["det_max_obs"]
    win_a = int(np.sum(oa & ((~ob) | (ta < tb))))
    win_b = int(np.sum(ob & ((~oa) | (tb < ta))))
    if win_a + win_b == 0:
        p_paired_delay = 1.0
    else:
        p_paired_delay = float(stats.binomtest(min(win_a, win_b), win_a + win_b, 0.5, alternative="two-sided").pvalue)

    # State-cluster bootstrap 95% CI for difference (det_a - det_b)
    ev_states = res_a["ev_states"]
    ev_onsets = res_a.get("ev_onsets", np.arange(len(ev_states)))
    K = res_a["n_states"]
    rng = np.random.default_rng(seed)
    diffs_boot = []
    if len(ev_states) > 0:
        state_idx_lists = [np.where(ev_states == s)[0] for s in range(K)]
        for _ in range(n_boot):
            pick_s = rng.integers(0, K, size=K)
            idx_cat = np.concatenate([state_idx_lists[s] for s in pick_s if len(state_idx_lists[s]) > 0])
            if len(idx_cat) > 0:
                diffs_boot.append(float(np.mean(ind_a[idx_cat]) - np.mean(ind_b[idx_cat])))
    cluster_ci = (
        [float(np.percentile(diffs_boot, 2.5)), float(np.percentile(diffs_boot, 97.5))]
        if diffs_boot
        else [0.0, 0.0]
    )

    # Temporal wave-cluster grouping & cluster-level inference (accounting for cross-state wave synchrony)
    wave_clusters = []
    if len(ev_onsets) > 0:
        order = np.argsort(ev_onsets)
        cur = [int(order[0])]
        for idx in order[1:]:
            if int(ev_onsets[idx]) - int(ev_onsets[cur[-1]]) <= cluster_gap:
                cur.append(int(idx))
            else:
                wave_clusters.append(np.array(cur, dtype=int))
                cur = [int(idx)]
        wave_clusters.append(np.array(cur, dtype=int))

    n_clusters = len(wave_clusters)
    diff_val = float(res_a[f"det_{horizon}"] - res_b[f"det_{horizon}"])
    c_sizes = np.array([len(c_idx) for c_idx in wave_clusters], dtype=np.float64)
    c_sum_diff = np.array(
        [float(np.sum(ind_a[c_idx] - ind_b[c_idx])) for c_idx in wave_clusters], dtype=np.float64
    )
    cluster_sizes = sorted(c_sizes.astype(int).tolist(), reverse=True)
    kish = kish_effective_clusters(c_sizes)
    if n_clusters >= 2:
        c_mean_diff = c_sum_diff / c_sizes
        pos_c = int(np.sum(c_mean_diff > 1e-12))
        neg_c = int(np.sum(c_mean_diff < -1e-12))
        p_cluster_sign = (
            float(stats.binomtest(min(pos_c, neg_c), pos_c + neg_c, 0.5, alternative="two-sided").pvalue)
            if (pos_c + neg_c) > 0
            else 1.0
        )
        # Event-weighted cluster-robust variance & t_{Nc-1} test matching the exact event-weighted diff & wave_boot_ci
        n_tot = float(np.sum(c_sizes))
        resid_c = c_sum_diff - diff_val * c_sizes
        var_weighted = (n_clusters / (n_clusters - 1.0)) * float(np.sum(resid_c ** 2)) / max(n_tot ** 2, 1e-12)
        se_weighted = float(np.sqrt(max(var_weighted, 0.0)))
        if se_weighted > 1e-12:
            t_weighted = diff_val / se_weighted
            p_wave_cluster = float(2.0 * stats.t.sf(abs(t_weighted), df=n_clusters - 1))
        else:
            p_wave_cluster = 1.0 if abs(diff_val) < 1e-12 else 0.0

        # Vectorized wave-cluster bootstrap (sampling clusters with replacement)
        picks = rng.integers(0, n_clusters, size=(n_wave_boot, n_clusters))
        boot_num = np.sum(c_sum_diff[picks], axis=1)
        boot_den = np.sum(c_sizes[picks], axis=1)
        boot_w = boot_num / np.maximum(boot_den, 1.0)
        wave_boot_ci = [float(np.percentile(boot_w, 2.5)), float(np.percentile(boot_w, 97.5))]

        # Exact/Monte-Carlo cluster-label sign-flip permutation and leave-one-cluster-out
        p_signflip, signflip_method, n_assign = _signflip_permutation_p(
            c_sum_diff, c_sizes, diff_val, max_exact_clusters, n_signflip, seed
        )
        loo = _leave_one_cluster_out(
            c_sum_diff, c_sizes, max_exact_clusters, n_signflip, seed
        )
    else:
        p_cluster_sign = 1.0
        p_wave_cluster = 1.0
        wave_boot_ci = [0.0, 0.0]
        p_signflip = 1.0
        signflip_method = "degenerate"
        n_assign = 0
        loo = {
            "loo_diff": [],
            "loo_diff_min": 0.0,
            "loo_diff_max": 0.0,
            "loo_signflip_p": [],
            "loo_signflip_p_min": 1.0,
            "loo_signflip_p_max": 1.0,
        }

    return {
        "det_a": res_a[f"det_{horizon}"],
        "det_b": res_b[f"det_{horizon}"],
        "a": a,
        "b": b,
        "c": c,
        "d": d,
        "diff": diff_val,
        "newcombe_ci": newcombe_paired_ci(a, b, c, d),
        "cluster_boot_ci": cluster_ci,
        "n_wave_clusters": n_clusters,
        "cluster_sizes": cluster_sizes,
        "kish_effective_clusters": kish,
        "wave_boot_ci": wave_boot_ci,
        "p_wave_cluster": p_wave_cluster,
        "p_cluster_sign": p_cluster_sign,
        "p_cluster_signflip": p_signflip,
        "p_cluster_perm": p_signflip,
        "signflip_method": signflip_method,
        "signflip_n_assignments": n_assign,
        "loo_diff": loo["loo_diff"],
        "loo_diff_min": loo["loo_diff_min"],
        "loo_diff_max": loo["loo_diff_max"],
        "loo_signflip_p": loo["loo_signflip_p"],
        "loo_signflip_p_min": loo["loo_signflip_p_min"],
        "loo_signflip_p_max": loo["loo_signflip_p_max"],
        "p_mcnemar": p_mcnemar,
        "p_logrank_delay": p_logrank,
        "p_paired_delay": p_paired_delay,
    }


def _logrank(*a, **k):
    from .metrics import logrank_delay_test
    return logrank_delay_test(*a, **k)
