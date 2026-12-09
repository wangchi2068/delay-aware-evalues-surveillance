"""Renewal-certified restarted e-d-BH (RC-e-d-BH) and the renewal ledger (revision r3, method innovation).

Decision rule (identical recursion to ``online.restarted_ed_bh``; what is new is the certificate, the ledger and
the a-priori level):

    M_i(s)  = (1 + M_i^+(s-1)) e_i(s)                       open reporting step s (closed steps: state unchanged)
    R_s     = e-BH_beta({M_j(s)})  [optionally intersected with {M_i(s) >= c_floor}  ->  DC-e-d-BH]
    D_i(s)  = M_i(s) 1{i in R_s}                            mass removed by the reset ("spent evidence")
    M_i^+(s) = M_i(s) 1{i not in R_s},     M_i^+(0) = 0.

Ledger identity (pathwise):  M_i^+(n) + sum_{s<=n} D_i(s) - n = sum_{s<=n} (1 + M_i^+(s-1)) (e_i(s) - 1).
Taking expectations, with c_i(s) = E[e_i(s) | F_{s-1}] and the drift excess
Delta_i(n) = sum_s E[(1 + M_i^+(s-1)) (c_i(s) - 1)]:

    E[M_i^+(n)] + sum_s E[D_i(s)] = n + Delta_i(n).

Because an e-BH rejection of i at step s requires M_i(s) >= K / (beta |R_s|),

    FDP_s <= (beta / K) sum_{i in H0} D_i(s),

so the time-averaged false discovery rate obeys (Proposition 4.5 of the manuscript)

    (1/n) sum_s E[FDP_s] <= (beta / K) sum_{i in H0} (1 + Delta_i(n) / n)  ->  beta |H0| / K  when every
    Delta_i(n) <= 0  (condition (H1-bar); implied by (H1): c_i(s) <= 1).

No independence across streams is needed.

Capped ledger (Prop R1'): with the G_{s-1}-measurable cap kappa_i(s) = K / (beta (1 + M_i^+(s-1))) and
e~ = min(e, kappa), the recursion run on e~ produces *identical* alarms and states (an unrejected state is always
< K / beta, and capping values >= K / beta changes no e-BH decision), while every rejection still satisfies
min(M, K / beta) >= K / (beta |R_s|).  Hence Prop R1 holds with Delta replaced by the capped excess
Delta~_i(n) = sum_s E[(1 + M^+(s-1)) (E[min(e, kappa) | G_{s-1}] - 1)] <= Delta_i(n), which is always finite
(``renewal_cap``).  With an additional floor c (``c_floor``) a rejection also removes at
least c, so the expected number of null alarms of stream i is <= (n + Delta_i(n)) / c (Prop R2); choosing
c = K n_year / B caps the expected null false alarms of the panel at B per year (``budget_threshold``).
"""

from __future__ import annotations

import numpy as np

from ..ebh import e_bh


def rc_ed_bh(e_panel: np.ndarray, beta: float = 0.05, start_idx: int = 0, skip: np.ndarray | None = None,
             c_floor: float | None = None, e_max: float | None = None) -> dict:
    """Restarted e-d-BH with the renewal ledger.

    Returns ``alarms`` (K, T) bool, ``score`` (K, T) = M(s) before the reset (carried on closed days),
    ``m_prev`` (K, T) = M^+(s-1) on open steps (the F_{s-1}-measurable weight of the drift excess; NaN on closed or
    pre-start steps), ``removed`` (K, T) = D(s), ``open`` (T,) bool mask of the steps that were processed, and the
    pathwise ``ledger`` (K,) = M^+(n) + sum_s D(s) - n_open and ``ledger_rhs`` (K,) = sum_s (1+M^+(s-1))(e(s)-1)
    (equal up to floating-point error).  With ``c_floor=None`` the alarms coincide with
    ``detectors.online.restarted_ed_bh`` (tested)."""
    e_panel = np.asarray(e_panel, dtype=np.float64)
    K, T = e_panel.shape
    M_plus = np.zeros(K, dtype=np.float64)
    alarms = np.zeros((K, T), dtype=bool)
    score = np.zeros((K, T), dtype=np.float64)
    m_prev = np.full((K, T), np.nan)
    removed = np.zeros((K, T), dtype=np.float64)
    is_open = np.zeros(T, dtype=bool)
    rhs = np.zeros(K, dtype=np.float64)
    for t in range(start_idx, T):
        if skip is not None and skip[t]:
            score[:, t] = M_plus
            continue
        is_open[t] = True
        m_prev[:, t] = M_plus
        e_t = e_panel[:, t]
        if e_max is not None:
            e_t = np.minimum(e_t, float(e_max))
        rhs += (1.0 + M_plus) * (e_t - 1.0)
        M = e_t * (1.0 + M_plus)
        score[:, t] = M
        rej, _ = e_bh(M, alpha=beta)
        if c_floor is not None:
            rej = rej & (M >= c_floor)
        alarms[:, t] = rej
        removed[:, t] = np.where(rej, M, 0.0)
        M_plus = np.where(rej, 0.0, M)
    n_open = int(is_open.sum())
    ledger = M_plus + removed.sum(axis=1) - n_open
    return {"alarms": alarms, "score": score, "m_prev": m_prev, "removed": removed, "open": is_open,
            "m_plus_final": M_plus, "ledger": ledger, "ledger_rhs": rhs, "n_open": n_open}


def renewal_cap(m_prev: np.ndarray, K: int, beta: float, c_floor: float | None = None) -> np.ndarray:
    """kappa_i(s) = max(K / beta, c_floor) / (1 + M_i^+(s-1)): the step e-value can be capped at kappa without
    changing any decision of RC-e-d-BH (or DC-e-d-BH with ``c_floor``); see the module doc (Prop R1')."""
    top = float(K) / float(beta) if c_floor is None else max(float(K) / float(beta), float(c_floor))
    return top / (1.0 + np.asarray(m_prev, dtype=np.float64))


def dc_ed_bh(e_panel: np.ndarray, beta: float, c_floor: float, start_idx: int = 0,
             skip: np.ndarray | None = None) -> dict:
    """Doubly certified e-d-BH: reject i at s iff e-BH_beta rejects i and M_i(s) >= c_floor (R1 and R2 both hold)."""
    return rc_ed_bh(e_panel, beta=beta, start_idx=start_idx, skip=skip, c_floor=c_floor)


def budget_threshold(K: int, steps_per_year: float, budget_per_year: float) -> float:
    """Prop R2 floor c = K n_year / B: expected null false alarms of the panel <= B per year under (H1-bar)."""
    if budget_per_year <= 0:
        raise ValueError("budget must be positive")
    return float(K) * float(steps_per_year) / float(budget_per_year)


def renewal_fdr_bound(beta: float, k_null: int, K: int, excess_per_step: float = 0.0) -> float:
    """Right-hand side of Prop R1, (beta/K) sum_{i in H0} (1 + Delta_i/n) with a common Delta_i/n."""
    return float(beta) * float(k_null) / float(K) * (1.0 + float(excess_per_step))


def drift_excess(m_prev: np.ndarray, cond_mean: np.ndarray, open_mask: np.ndarray | None = None) -> np.ndarray:
    """Per-stream realised compensator sum_s (1 + M^+(s-1)) (c(s) - 1) over open steps.

    ``m_prev`` and ``cond_mean`` are (K, T); entries outside ``open_mask`` (or NaN in either array) are ignored.
    Its expectation is Delta_i(n); averaging over independent replicates estimates Delta_i(n) without bias."""
    w = 1.0 + np.asarray(m_prev, dtype=np.float64)
    c = np.asarray(cond_mean, dtype=np.float64)
    term = w * (c - 1.0)
    ok = np.isfinite(term)
    if open_mask is not None:
        ok &= np.asarray(open_mask, dtype=bool)[None, :]
    return np.where(ok, term, 0.0).sum(axis=1)


def time_averaged_fdp(alarms: np.ndarray, null_mask: np.ndarray, open_mask: np.ndarray) -> float:
    """Average over open steps of |R_s & H0| / max(|R_s|, 1)."""
    a = np.asarray(alarms, dtype=bool)[:, np.asarray(open_mask, dtype=bool)]
    fa = a[np.asarray(null_mask, dtype=bool)].sum(axis=0)
    tot = a.sum(axis=0)
    if a.shape[1] == 0:
        return 0.0
    return float(np.mean(np.where(tot > 0, fa / np.maximum(tot, 1), 0.0)))
