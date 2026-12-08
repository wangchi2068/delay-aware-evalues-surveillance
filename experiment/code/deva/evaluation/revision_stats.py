"""Uncertainty and selection helpers added in revision r3.

``poisson_rate_ci``        exact (Garwood) 95% CI for a false-alarm rate per panel-year from a count (P2-4).
``poisson_ratio_ci``       exact conditional (Clopper-Pearson) CI for the ratio of two Poisson rates observed
                           over the same exposure, e.g. FA/yr of SB-DEVA-R over FA/yr of e-d-BH (P2-4).
``block_bootstrap_rate_ci`` moving-block bootstrap CI for a per-panel-year rate from a daily count series
                           (28-day blocks on daily panels, 4-week blocks on weekly panels) (P2-4).
``paired_block_ratio_ci``  the same resampling applied jointly to two daily series (ratio of totals).
``det_window``             detection inside an arbitrary window [t0 + lo, t0 + hi] around each onset; the
                           primary det_h counts only [t0, t0 + h] (S-11 sensitivity).
``mean_se``                mean and Monte Carlo standard error (ddof = 1) over replicates (S-10).
``paired_diff``            replicate-paired difference with SE and a percentile cluster-bootstrap CI (S-10).
``crossfit_select``        split-half cross-fitted recalibration of a grid parameter (P3-6).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def poisson_rate_ci(count: int, exposure: float, level: float = 0.95) -> list:
    a = 1.0 - level
    lo = 0.0 if count == 0 else stats.chi2.ppf(a / 2, 2 * count) / 2.0
    hi = stats.chi2.ppf(1 - a / 2, 2 * (count + 1)) / 2.0
    return [float(lo / exposure), float(hi / exposure)]


def poisson_ratio_ci(n_num: int, n_den: int, level: float = 0.95) -> dict:
    """Ratio of two Poisson means with equal exposure: conditional on n_num + n_den the numerator is
    Binomial(n, p) with p = R / (1 + R); invert the Clopper-Pearson interval for p."""
    n = n_num + n_den
    if n == 0:
        return {"ratio": None, "ci": [None, None]}
    a = 1.0 - level
    p_lo = 0.0 if n_num == 0 else stats.beta.ppf(a / 2, n_num, n - n_num + 1)
    p_hi = 1.0 if n_num == n else stats.beta.ppf(1 - a / 2, n_num + 1, n - n_num)
    to_r = lambda p: float(p / (1 - p)) if p < 1 else float("inf")
    return {"ratio": (float(n_num / n_den) if n_den > 0 else float("inf")),
            "ci": [to_r(p_lo), to_r(p_hi)]}


def _block_starts(n: int, block: int, rng) -> np.ndarray:
    n_blocks = int(np.ceil(n / block))
    return rng.integers(0, max(n - block + 1, 1), size=n_blocks)


def block_bootstrap_rate_ci(daily: np.ndarray, years: float, block: int = 28, n_boot: int = 2000,
                            seed: int = 20261208, level: float = 0.95) -> list:
    x = np.asarray(daily, dtype=np.float64)
    n = x.size
    if n == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    tot = np.empty(n_boot)
    for b in range(n_boot):
        st = _block_starts(n, block, rng)
        s = (cs[np.minimum(st + block, n)] - cs[st]).sum()
        tot[b] = s * n / (len(st) * min(block, n))     # rescale to the original length
    a = (1 - level) / 2
    return [float(np.quantile(tot, a) / years), float(np.quantile(tot, 1 - a) / years)]


def paired_block_ratio_ci(num_daily, den_daily, block: int = 28, n_boot: int = 2000, seed: int = 20261208,
                          level: float = 0.95) -> list:
    x = np.asarray(num_daily, dtype=np.float64)
    y = np.asarray(den_daily, dtype=np.float64)
    n = x.size
    rng = np.random.default_rng(seed)
    cx = np.concatenate([[0.0], np.cumsum(x)])
    cy = np.concatenate([[0.0], np.cumsum(y)])
    r = []
    for _ in range(n_boot):
        st = _block_starts(n, block, rng)
        e = np.minimum(st + block, n)
        sy = (cy[e] - cy[st]).sum()
        if sy > 0:
            r.append((cx[e] - cx[st]).sum() / sy)
    if not r:
        return [None, None]
    a = (1 - level) / 2
    return [float(np.quantile(r, a)), float(np.quantile(r, 1 - a))]


def det_window(alarms: np.ndarray, events: list, onset_start: int, onset_end: int, lo: int = -7,
               hi: int = 14, win_start: int | None = None) -> float:
    """Share of events (onset in [onset_start, onset_end)) with an alarm on their stream in [t0+lo, t0+hi]."""
    T = alarms.shape[1]
    w0_min = 0 if win_start is None else win_start
    evs = [ev for ev in events if onset_start <= ev["onset_idx"] < onset_end]
    if not evs:
        return 0.0
    hits = 0
    for ev in evs:
        t0 = ev["onset_idx"]
        a, b = max(w0_min, t0 + lo), min(T, t0 + hi + 1)
        if a < b and alarms[ev["state_idx"], a:b].any():
            hits += 1
    return float(hits / len(evs))


def mean_se(vals) -> tuple[float, float]:
    v = np.asarray(vals, dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan")
    se = float(np.std(v, ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan")
    return float(v.mean()), se


def paired_diff(a, b, n_boot: int = 10000, seed: int = 20261208) -> dict:
    """Replicate-paired difference a - b (each replicate is one independent panel = one cluster)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    m, se = mean_se(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boots = d[idx].mean(axis=1)
    return {"diff": m, "se": se, "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "p_one_sided_le0": float(np.mean(boots <= 0)), "n": int(d.size)}


def crossfit_select(per_rep: dict, reps_a: list, reps_b: list, err_key: str = "fdr", target: float = 0.04,
                    det_key: str = "det_14") -> dict:
    """Split-half cross-fitting of a grid parameter.

    ``per_rep[setting][rep] = {err_key: .., det_key: .., ...}``.  On each half the most liberal setting whose mean
    error is <= target (ties broken by detection, the in-sample rule of the original table) is selected; it is
    then evaluated on the *other* half.  Returns the two selections and the average out-of-half error/detection.
    """
    settings = sorted(per_rep)

    def _mean(s, reps, k):
        return float(np.mean([per_rep[s][r][k] for r in reps if r in per_rep[s]]))

    def _select(reps):
        elig = [s for s in settings if _mean(s, reps, err_key) <= target + 1e-12]
        if not elig:
            return None
        return max(elig, key=lambda s: (_mean(s, reps, det_key), _mean(s, reps, err_key)))

    out = {"halves": []}
    evals_err, evals_det, evals_n = [], [], []
    for fit, ev in ((reps_a, reps_b), (reps_b, reps_a)):
        s = _select(fit)
        rec = {"selected_setting": s}
        if s is not None:
            rec.update({"fit_" + err_key: _mean(s, fit, err_key), "fit_" + det_key: _mean(s, fit, det_key),
                        "eval_" + err_key: _mean(s, ev, err_key), "eval_" + det_key: _mean(s, ev, det_key)})
            evals_err.append(rec["eval_" + err_key])
            evals_det.append(rec["eval_" + det_key])
            evals_n.append(len(ev))
        out["halves"].append(rec)
    if len(evals_err) == 2:
        out[err_key] = float(np.mean(evals_err))
        out[det_key] = float(np.mean(evals_det))
        out["exceeds_target"] = bool(out[err_key] > target)
    else:
        out[err_key] = None
        out[det_key] = None
        out["exceeds_target"] = None
    return out
