"""Shared helpers for experiment drivers: RKI loading/splits, simulation replicate evaluation."""

from __future__ import annotations

import json

import numpy as np

from ..config import LEGACY, SBDevaConfig
from ..ebh import truncation_map
from ..evaluation.events import build_events_daily, build_events_weekly, build_truth_matrix
from ..evaluation.metrics import evaluate_detector
from ..paths import DATA_DIR

# Split specification (dates are the 77d7f28 split; one place only).
RKI_SPLIT = {"dev_start": "2021-08-14", "dev_end": "2023-01-01", "ho_end": "2024-12-01", "onset_end": "2024-10-15"}
FLU_SPLIT = {"dev_start": "2022-03-01", "dev_end": "2023-07-01", "ho_end": "2025-12-21", "onset_end": "2025-11-16"}
SIM = {"T": 420, "D": 41, "eval_start": 110, "onset_end_offset": 25}

# 77d7f28 simulation band settings for the legacy configuration (run_simulation.py:171)
LEGACY_SIM = LEGACY.with_(name="legacy", band_d_mature=35, band_min_pooled=100.0)


def weekday_index(dates) -> np.ndarray:
    """Mon = 0 .. Sun = 6 for ISO date strings."""
    d = np.array(dates, dtype="datetime64[D]")
    return ((d.astype(np.int64) + 3) % 7).astype(int)


def load_rki(name: str = "rki_states.npz") -> dict:
    z = np.load(DATA_DIR / name)
    dates = z["dates"]
    idx = {k: int(np.searchsorted(dates, v)) for k, v in RKI_SPLIT.items()}
    return {"Y": z["Y"], "fc": z["final_counts"], "dates": dates,
            "names": z["states"] if "states" in z.files else z["streams"], **idx}


def load_influenza() -> dict:
    z = np.load(DATA_DIR / "survstat_influenza.npz")
    dates = z["dates"]
    idx = {k: int(np.searchsorted(dates, v)) for k, v in FLU_SPLIT.items()}
    return {"Y": z["Y"], "fc": z["final_counts"], "dates": dates, "names": z["states"], **idx}


def mask_after(Y: np.ndarray, s_end: int) -> np.ndarray:
    """Truncate to reporting days < s_end and zero every cell (t, d) reported on or after s_end."""
    Yd = Y[:, :s_end, :].copy()
    T, D = Yd.shape[1], Yd.shape[2]
    t = np.arange(T)[:, None]
    d = np.arange(D)[None, :]
    Yd[:, (t + d) >= s_end] = 0.0
    return Yd


def rki_dev_events(R: dict, weekly: bool = False):
    K, T = R["fc"].shape
    build = build_events_weekly if weekly else build_events_daily
    ev = build(R["fc"], R["dates"], win_start=R["dev_start"], win_end=R["dev_end"])
    truth = build_truth_matrix(ev, K, T, R["dev_start"], R["dev_end"])
    return ev, truth


def null_run_metrics(out: dict, eval_start: int, closed_true: np.ndarray | None, K: int, alpha: float) -> dict:
    a = out["alarms"][:, eval_start:]
    day = a.any(axis=0)
    res = {"fwer_all": float(day.mean()), "cell_rate": float(a.mean()), "n_alarms": int(a.sum()),
           "alarm_days": np.where(day)[0].astype(int).tolist()}
    if closed_true is not None:
        op = ~closed_true[eval_start:]
        res["fwer_open"] = float(day[op].mean()) if op.any() else 0.0
        res["alarms_on_closed_days"] = int(a[:, ~op].sum())
    tested = out["state_score"][:, eval_start:] > 0
    A = out["A_prev"][:, eval_start:]
    res["mean_e_step"] = float(out["e_step"][:, eval_start:][tested].mean()) if tested.any() else None
    tvals = truncation_map(out["state_score"][:, eval_start:][tested], K, alpha)
    res["mean_T_over_A"] = float(np.mean(tvals / A[tested])) if tested.any() else None
    res["mean_A_prev"] = float(A.mean())
    res["mean_boost"] = float(out["boost_factors"][:, eval_start:][tested].mean()) if tested.any() else None
    if "boost_violation" in out:
        res["boost_max_rel_violation"] = out["boost_violation"]["max_rel_violation"]
        res["boost_status"] = out["boost_violation"]["status_counts"]
    if out.get("phi_lo") is not None:
        res["phi_lo_mean"] = float(np.mean(out["phi_lo"][eval_start:]))
        res["phi_hi_mean"] = float(np.mean(out["phi_hi"][eval_start:]))
    res["n_closed_detected"] = int(out["closed"][eval_start:].sum())
    return res


def outbreak_run_metrics(out: dict, events: list, truth: np.ndarray, eval_start: int, eval_end: int,
                         onset_end: int) -> dict:
    alm = out["alarms"]
    ev = evaluate_detector(alm, events, truth, eval_start, eval_end, onset_start=eval_start,
                           onset_end=onset_end, horizons=(7, 14, 21), n_boot=0)
    aw, tw = alm[:, eval_start:eval_end], truth[:, eval_start:eval_end]
    fp_s = (aw & ~tw).sum(axis=0)
    r_s = aw.sum(axis=0)
    return {"det_7": ev["det_7"], "det_14": ev["det_14"], "det_21": ev["det_21"], "fdp": ev["fdp"],
            "far": ev["far_outside"], "per_day_fdr": float(np.mean(np.where(r_s > 0, fp_s / np.maximum(r_s, 1), 0.0))),
            "nonelev_fwer": float((fp_s > 0).mean()), "n_events": ev["n_events"], "alarms": ev["total_alarms"],
            "median_delay": ev["median_delay"]}


def cfg_summary(cfg: SBDevaConfig) -> dict:
    return json.loads(json.dumps(cfg.to_dict()))

def load_survstat_extra(name: str) -> dict:
    """Load one of the three additional SurvStat panels (weekly).

    The split is fractional because the panels have different lengths: the first 60% of weeks are the
    development block, the last four weeks are reserved for reporting delay, and onsets stop four weeks
    before the end.  No held-out reference date is used for tuning.
    """
    z = np.load(DATA_DIR / f"survstat_{name}.npz")
    dates = z["dates"]
    T = len(dates)
    dev_end = int(round(0.60 * T))
    ho_end = max(dev_end + 8, T - 4)
    onset_end = max(dev_end + 4, ho_end - 4)
    return {
        "Y": z["Y"], "fc": z["final_counts"], "dates": dates, "names": z["states"],
        "dev_start": 0, "dev_end": dev_end, "ho_end": ho_end, "onset_end": onset_end,
    }
