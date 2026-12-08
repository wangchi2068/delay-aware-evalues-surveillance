#!/usr/bin/env python
"""Missing comparators requested by the peer review (W4/W6/W8).

Implements, on the identical causal nuisance estimates as the paper:

* ``AVG-LAGS-R``   : per-state average of the W+1 single-day robust e-values, e-BH over K.
* ``E-LOND``       : online e-value FDR procedure (Xu & Ramdas, AISTATS 2024) applied to the
                     per-day panel of arrival-sum e-values, alpha split over calendar days.
* ``ONLINE-EBH``   : simple online e-BH variant (same per-day e-value panel, e-BH over the
                     current day's K values with a running alpha spend) as a reference point.
* ``B6=AVG-null``  : not a detector; documents that no stored alarm array exists for B6.

The point of the first comparator is the minimal repair the reviewer asked for: it isolates
what sequential accumulation and conditional boosting add beyond "stop testing K(W+1)
hypotheses and average over lags".  It uses the same e_rob machinery as DEVA-1d.

Run:
    python experiment/legacy/extra_baselines.py
Output:
    experiment/results/extra_baselines.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from deva_core import (  # noqa: E402
    _compute_rob_e_vec,
    calibrate_ambiguity_band,
    e_bh,
    estimate_causal_components,
    run_sb_deva,
)
from eval_metrics import (  # noqa: E402
    build_events_daily,
    build_truth_matrix,
    evaluate_detector,
    evaluate_episode_metrics,
)
from run_empirical import (  # noqa: E402
    _tune_baselines_on_dev,
)

RES_DIR = ROOT / "results"


# --------------------------------------------------------------------------------------
# Comparator 1: average the W+1 per-lag robust e-values within each state
# --------------------------------------------------------------------------------------
def run_avg_lags(
    Y: np.ndarray,
    comp: dict,
    band: tuple[np.ndarray, np.ndarray],
    alpha: float = 0.05,
    W: int = 9,
) -> dict:
    """Per-state average of per-lag robust e-values, then e-BH across the K states.

    This is the direct analogue of MS-DEVA-R (which averages across window *scales*) but
    averaging across reference-day *lags*, which is the minimal repair for the K(W+1)
    multiplicity complaint in the review (W4).
    """
    K, T, D = Y.shape
    pi_hat, mu0, r_1 = comp["pi_hat"], comp["mu0"], comp["r_scales"][1]
    qL, qU = band
    alarms = np.zeros((K, T), dtype=bool)
    state_score = np.ones((K, T), dtype=np.float64)

    for s in range(T):
        t_lo = max(0, s - W)
        ts = np.arange(t_lo, s + 1)
        ds = np.minimum(s - ts, D - 1)
        ys = Y[:, ts, ds]
        pis = pi_hat[:, s, ds]
        mus = mu0[:, ts]
        rs = np.broadcast_to(r_1[:, s : s + 1], (K, len(ts)))
        p_lo = np.clip(pis * np.exp(qL[ds])[None, :], 1e-3, 1.0)
        p_hi = np.clip(pis * np.exp(qU[ds])[None, :], 1e-3, 1.0)
        e_mat = _compute_rob_e_vec(
            ys.ravel(), mus.ravel(), p_lo.ravel(), p_hi.ravel(), pis.ravel(), rs.ravel()
        ).reshape(K, len(ts))
        e_state = e_mat.mean(axis=1)
        state_score[:, s] = e_state
        rej, _ = e_bh(e_state, alpha=alpha)
        alarms[:, s] = rej
    return {"alarms": alarms, "state_score": state_score}


# --------------------------------------------------------------------------------------
# Comparator 2: e-LOND (Xu & Ramdas 2024)
# --------------------------------------------------------------------------------------
def run_e_lond(
    e_by_day: list[np.ndarray],
    alpha: float = 0.05,
    w0: float = 0.5,
    start_idx: int = 0,
) -> np.ndarray:
    """e-LOND: alpha_t = alpha * w0 * |R_{<t}|/(t+1), reject e >= m/alpha_t.

    ``e_by_day`` is a list of length T of K-vectors of e-values for the current day's panel.
    The wealth is the running count of rejections.  This follows the e-LOND form in
    Xu & Ramdas (2024) with the standard initial wealth parameter w0 in (0,1).
    """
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
    return alarms.T  # (K, T)


def run_online_ebh(
    e_by_day: list[np.ndarray], alpha: float = 0.05, start_idx: int = 0
) -> np.ndarray:
    """Online e-BH reference: spend alpha_t = alpha/(t+1) cumulative over days."""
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


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
def main() -> None:
    t_all = time.perf_counter()
    rki = np.load(ROOT / "data" / "rki_states.npz")
    Y, fc, dates, states = rki["Y"], rki["final_counts"], rki["dates"], rki["states"]
    K, T, D = Y.shape

    dev_start = int(np.searchsorted(dates, "2021-08-14"))
    dev_end = int(np.searchsorted(dates, "2023-01-01"))
    ho_start = dev_end
    ho_end = int(np.searchsorted(dates, "2024-12-01"))
    ho_onset_end = int(np.searchsorted(dates, "2024-10-15"))

    events_dev = build_events_daily(fc, dates, win_start=dev_start, win_end=dev_end)
    events_ho = build_events_daily(fc, dates, win_start=ho_start, win_end=ho_end)
    truth_dev = build_truth_matrix(events_dev, K, T, dev_start, dev_end)
    truth_ho = build_truth_matrix(events_ho, K, T, ho_start, ho_end)

    comp = estimate_causal_components(
        Y, scales=(1, 3, 7, 14), baseline_mode="deva_unbiased", is_weekly=False
    )
    band = calibrate_ambiguity_band(Y, comp["pi_hat"], dev_end_idx=dev_end, d_mature=60)

    print("running AVG-LAGS-R ...", flush=True)
    avg_lags = run_avg_lags(Y, comp, band=band, alpha=0.05, W=9)

    print("running reference SB-DEVA-R ...", flush=True)
    sb = run_sb_deva(
        Y, comp, band=band, robust=True, boosted=True, alpha=0.05,
        lambdas=(0.0, 0.70, 0.88), d_inc=7, is_weekly=False,
    )

    # Per-day arrival-sum e-values drive the online comparators.  Reuse SB-DEVA-R's robust
    # per-step e-value so that only the multiplicity/online layer changes.
    from deva_core import _compute_rob_e_vec as _rob  # local alias

    pi_hat, mu0, r1 = comp["pi_hat"], comp["mu0"], comp["r_scales"][1]
    d_inc = 7
    dx = np.zeros((K, T))
    mu_dx = np.ones((K, T))
    r_dx = np.full((K, T), 20.0)
    for s in range(d_inc, T):
        tot_y = Y[:, s, 0].copy()
        tot_m = pi_hat[:, s, 0] * mu0[:, s]
        sum_m2 = tot_m ** 2
        for d in range(1, d_inc + 1):
            inc_y = np.maximum(0.0, Y[:, s - d, d] - Y[:, s - d, d - 1])
            p_d = np.maximum(0.0, pi_hat[:, s, d] - pi_hat[:, s, d - 1])
            m_d = p_d * mu0[:, s - d]
            tot_y += inc_y
            tot_m += m_d
            sum_m2 += m_d ** 2
        dx[:, s] = tot_y
        mu_dx[:, s] = np.maximum(tot_m, 0.05)
        eff = np.clip((tot_m ** 2) / np.maximum(sum_m2, 1e-6), 1.0, 4.0)
        r_dx[:, s] = np.minimum(r1[:, s] * (0.65 * eff + 0.35), 120.0)
    p_lo = float(np.clip(np.exp(band[0][d_inc]), 0.65, 0.98))
    p_hi = float(np.clip(np.exp(band[1][d_inc]), 1.02, 1.30))
    e_days = []
    for s in range(T):
        e_days.append(
            _rob(
                dx[:, s], mu_dx[:, s], np.full(K, p_lo), np.full(K, p_hi),
                np.ones(K), r_dx[:, s],
            )
        )

    lond = run_e_lond(e_days, alpha=0.05, start_idx=35)
    oebh = run_online_ebh(e_days, alpha=0.05, start_idx=35)

    out = {
        "dataset": "RKI COVID-19, held-out 2023-01-01..2024-11-30, onsets <= 2024-10-14",
        "alpha": 0.05,
        "methods": {},
    }
    detector_alarms = {
        "AVG-LAGS-R": avg_lags["alarms"],
        "E-LOND": lond,
        "ONLINE-EBH": oebh,
        "SB-DEVA-R (reference)": sb["alarms"],
    }
    for name, alm in detector_alarms.items():
        ev = evaluate_detector(
            alm, events_ho, truth_ho, ho_start, ho_end,
            onset_start=ho_start, onset_end=ho_onset_end,
        )
        ep = evaluate_episode_metrics(alm, events_ho, truth_ho, ho_start, ho_end)
        out["methods"][name] = {
            "det_7": ev["det_7"],
            "det_14": ev["det_14"],
            "det_21": ev["det_21"],
            "fdp": ev["fdp"],
            "far_outside": ev["far_outside"],
            "total_alarms": ev["total_alarms"],
            "false_alarms": ev["false_alarms"],
            "km_median_delay": ev["km_median_delay"],
            "episode_fdp": ep["episode_fdp"],
            "n_episodes": ep["n_episodes"],
        }
        print(
            f"  {name:22s} det14={ev['det_14']:.3f} FDP={ev['fdp']:.3f} "
            f"FAR={ev['far_outside']*100:.2f}% epFDP={ep['episode_fdp']:.3f} "
            f"KM={ev['km_median_delay']}",
            flush=True,
        )

    out["wall_seconds"] = float(time.perf_counter() - t_all)
    out["notes"] = {
        "AVG-LAGS-R": "per-state mean of W+1=10 single-day robust e-values, e-BH over K=16",
        "E-LOND": "Xu & Ramdas (2024) e-LOND on arrival-sum e-values, w0=0.5, start day 35",
        "ONLINE-EBH": "online e-BH reference, alpha_t=alpha/(t+1) on arrival-sum e-values",
        "shared_panel": "all online comparators use the same per-day robust e-values as SB-DEVA-R",
    }
    RES_DIR.mkdir(parents=True, exist_ok=True)
    (RES_DIR / "extra_baselines.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {RES_DIR / 'extra_baselines.json'}", flush=True)


if __name__ == "__main__":
    main()
