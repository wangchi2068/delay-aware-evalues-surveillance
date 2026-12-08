"""Online / anytime-valid comparators built on the same per-day panel of step e-values.

``e_lond``             e-LOND (Xu & Ramdas, AISTATS 2024) over the stream of (day, state) hypotheses in a
                       fixed order, alpha_j = alpha * gamma_j * (D_{j-1} + 1) with a summable gamma sequence
                       (sum gamma_j <= 1), reject if e_j >= 1 / alpha_j.  Controls online FDR over all tested
                       hypotheses under arbitrary dependence.  (Replaces ``e_lond_legacy``, whose
                       gamma_t = w0 / (t + 1) is not summable, so its guarantee was not established;
                       deviations.md U-09 / D-005.)
``e_lond_legacy``      the 77d7f28 implementation, kept only to reproduce extra_baselines.json.
``online_ebh_legacy``  the 77d7f28 "online e-BH" reference (alpha_t = alpha / (t + 1)).
``sr_e_detector``      Shiryaev-Roberts e-detector (Shin, Ramdas & Rinaldo 2024) per stream, no discounting
                       and no boosting: R_i(t) = e_i(t) (1 + R_i(t-1)).  R_i(t) is dominated by a sum of
                       nonnegative supermartingales started at each time, so by Ville's inequality
                       P(tau_i <= t) <= t / c and, by a union bound over K streams, the panel ARL is at least
                       about c / (2K).  The drivers use c = 2 K arl, i.e. a guaranteed panel ARL of about ``arl``
                       days (code review F5).  Reset to 0 after an alarm.
``eprocess_ebh``       e-BH at every reporting time applied to per-stream e-processes
                       E_i(t) = sum_{j<=t} w_j prod_{k=j}^{t} e_i(k) with w_j = 1 / (j (j + 1)) (a mixture over
                       change-point start times, an e-process under the no-change null), so the e-BH guarantee
                       holds at any stopping time (in the spirit of Dandapanthula & Ramdas 2025).
"""

from __future__ import annotations

import numpy as np

from ..ebh import e_bh

_GAMMA_C = 0.07720838


def lord_gamma(n: int) -> np.ndarray:
    """gamma_j = c log(max(j, 2)) / (j exp(sqrt(log j))), j = 1..n (Javanmard & Montanari 2018);
    sum over all j >= 1 is <= 1."""
    j = np.arange(1, n + 1, dtype=np.float64)
    return _GAMMA_C * np.log(np.maximum(j, 2.0)) / (j * np.exp(np.sqrt(np.log(j))))


def e_lond(e_panel: np.ndarray, alpha: float = 0.05, start_idx: int = 0,
           skip: np.ndarray | None = None) -> np.ndarray:
    """e-LOND over hypotheses ordered (day, state).  e_panel (K, T) -> alarms (K, T).

    ``skip`` (r3, S-15): closed reporting days carry no hypothesis at all.  Before r3 the drivers passed closed
    days as e = 1 hypotheses, which consumed gamma_j (and hence alpha-wealth) without any chance of rejection.
    """
    K, T = e_panel.shape
    alarms = np.zeros((K, T), dtype=bool)
    days = [t for t in range(start_idx, T) if skip is None or not skip[t]]
    n_hyp = K * len(days)
    gamma = lord_gamma(max(n_hyp, 1))
    n_disc = 0
    j = 0
    for t in days:
        for i in range(K):
            a_j = alpha * gamma[j] * (n_disc + 1)
            if e_panel[i, t] >= 1.0 / a_j:
                alarms[i, t] = True
                n_disc += 1
            j += 1
    return alarms


def e_lond_legacy(e_by_day: list, alpha: float = 0.05, w0: float = 0.5, start_idx: int = 0) -> np.ndarray:
    """77d7f28 version: alpha_t = alpha w0 max(n_rej, 1) / (t + 1), e-BH per day (gamma not summable)."""
    T = len(e_by_day)
    K = len(e_by_day[0]) if T else 0
    alarms = np.zeros((T, K), dtype=bool)
    n_rej = 0
    for t in range(T):
        if t < start_idx or K == 0:
            continue
        alpha_t = alpha * w0 * max(n_rej, 1) / (t - start_idx + 1)
        e_t = np.asarray(e_by_day[t], dtype=np.float64)
        if alpha_t <= 0:
            continue
        rej, _ = e_bh(e_t, alpha=min(alpha_t, 1.0))
        alarms[t] = rej
        n_rej += int(rej.sum())
    return alarms.T


def online_ebh_legacy(e_by_day: list, alpha: float = 0.05, start_idx: int = 0) -> np.ndarray:
    """77d7f28 reference: alpha_t = alpha / (t + 1), e-BH per day."""
    T = len(e_by_day)
    K = len(e_by_day[0]) if T else 0
    alarms = np.zeros((T, K), dtype=bool)
    for t in range(T):
        if t < start_idx or K == 0:
            continue
        alpha_t = alpha / (t - start_idx + 1)
        e_t = np.asarray(e_by_day[t], dtype=np.float64)
        rej, _ = e_bh(e_t, alpha=min(alpha_t, 1.0))
        alarms[t] = rej
    return alarms.T


def sr_e_detector(e_panel: np.ndarray, threshold: float, start_idx: int = 0,
                  skip: np.ndarray | None = None, reset: bool = True) -> dict:
    """Per-stream Shiryaev-Roberts e-detector; alarm when R_i(t) >= threshold.  ``skip`` days keep R."""
    K, T = e_panel.shape
    R = np.zeros(K)
    alarms = np.zeros((K, T), dtype=bool)
    score = np.zeros((K, T))
    for t in range(start_idx, T):
        if skip is not None and skip[t]:
            score[:, t] = R
            continue
        R = e_panel[:, t] * (1.0 + R)
        score[:, t] = R
        hit = R >= threshold
        alarms[:, t] = hit
        if reset:
            R = np.where(hit, 0.0, R)
    return {"alarms": alarms, "score": score}


def eprocess_ebh(e_panel: np.ndarray, alpha: float = 0.05, start_idx: int = 0,
                 skip: np.ndarray | None = None) -> dict:
    """e-BH across streams on the start-time-mixture e-processes (see module doc)."""
    K, T = e_panel.shape
    # The mixture e-process can exceed the float range after a long wave (a product of hundreds of large e-values);
    # it is propagated on the log scale and capped only for the e-BH step, where any value above the largest
    # threshold K / alpha rejects anyway.
    logS = np.full(K, -np.inf)
    alarms = np.zeros((K, T), dtype=bool)
    score = np.zeros((K, T))
    cap = np.log(1e300)
    j = 0
    with np.errstate(divide="ignore"):
        log_e = np.log(np.maximum(e_panel, 0.0))
    for t in range(start_idx, T):
        if skip is not None and skip[t]:
            score[:, t] = np.exp(np.minimum(logS, cap))
            continue
        j += 1
        log_w = -np.log(j * (j + 1.0))
        logS = log_e[:, t] + np.logaddexp(logS, log_w)
        S = np.exp(np.minimum(logS, cap))
        score[:, t] = S
        rej, _ = e_bh(S, alpha=alpha)
        alarms[:, t] = rej
    return {"alarms": alarms, "score": score}


def restarted_ed_bh(e_panel: np.ndarray, beta: float = 0.005, start_idx: int = 0,
                    skip: np.ndarray | None = None, reset: bool = True) -> dict:
    """Calendar-aware multi-stream e-d-BH (Dandapanthula & Ramdas 2025): SR e-detector
    accumulating over open steps (skipping closed days unchanged) + cross-stream e-BH at level
    ``beta`` + per-stream reset to 0 after rejection."""
    K, T = e_panel.shape
    R = np.zeros(K, dtype=np.float64)
    alarms = np.zeros((K, T), dtype=bool)
    score = np.zeros((K, T), dtype=np.float64)
    for t in range(start_idx, T):
        if skip is not None and skip[t]:
            score[:, t] = R
            continue
        R = e_panel[:, t] * (1.0 + R)
        score[:, t] = R
        rej, _ = e_bh(R, alpha=beta)
        alarms[:, t] = rej
        if reset:
            R = np.where(rej, 0.0, R)
    return {"alarms": alarms, "score": score}
