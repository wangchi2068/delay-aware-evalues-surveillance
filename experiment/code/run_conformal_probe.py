"""Minimal calendar-aware conformal e-BH prototype.

Per stream and weekday, the score is the lag-0 provisional count.  At each open day the
conformal p-value of the current score is its rank among the stream's past scores on the
same weekday (rolling window).  A p-to-e calibrator turns the p-value into an e-value
increment, and the product is a conformal e-process.  e-BH is applied across streams at
each day.  This is a prototype, not a pre-registered result.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from deva.config import config_from_dict
from deva.detectors.sb_deva import CalibSpec
from deva.ebh import e_bh
from deva.experiments.ablation_reset_boost import front_end
from deva.experiments.factorial_frontier import _gen_mixed_panel, _score_mixed
from deva.experiments.innovation_rc import EVAL_START, gen_semisyn_null_truth, load_primary_config
from deva.nuisance.components import estimate_causal_components

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiment" / "results"
K, T, D = 50, 420, 41
ES = EVAL_START
BETA = 0.05
KAPPA = 0.5
WINDOW = 26
MIN_CAL = 4
CAP = 1e6
CFG = config_from_dict(load_primary_config().to_dict())


def _scores(Y: np.ndarray) -> np.ndarray:
    comp = estimate_causal_components(Y)
    fe = front_end(Y, comp, CFG, CalibSpec(35, ES))
    return np.log1p(np.asarray(fe["e"], dtype=np.float64))


def _pvalue(y: float, cal: list[float]) -> float:
    if len(cal) < MIN_CAL:
        return 1.0
    return (1.0 + sum(1.0 for z in cal if z >= y)) / (len(cal) + 1.0)


def _conformal_alarms(Z: np.ndarray, beta: float = BETA) -> np.ndarray:
    K, T = Z.shape
    alarms = np.zeros((K, T), dtype=bool)
    E = np.ones(K, dtype=np.float64)
    all_hist: list[list[float]] = [[] for _ in range(K)]
    pool: list[list[float]] = [[] for _ in range(7)]
    for s in range(ES, T):
        w = s % 7
        for i in range(K):
            h = all_hist[i]
            med = float(np.median(h)) if len(h) >= MIN_CAL else 0.0
            mad = float(np.median(np.abs(np.asarray(h) - med))) if len(h) >= MIN_CAL else 1.0
            z = (float(Z[i, s]) - med) / max(mad, 1e-6)
            cal = pool[w][-WINDOW * K:]
            p = _pvalue(z, cal)
            e = KAPPA * (p ** (KAPPA - 1.0)) if p > 0 else CAP
            E[i] = min(E[i] * e, CAP)
            pool[w].append(z)
            all_hist[i].append(float(Z[i, s]))
        rej, _ = e_bh(E, alpha=beta)
        alarms[:, s] = rej
    return alarms


def _run(mode: str, r: float, reps: int, seed0: int, closed=None) -> list:
    rows = []
    for rep in range(reps):
        seed = seed0 + rep
        if mode == "null":
            Y, _, _ = gen_semisyn_null_truth(np.random.default_rng(seed), K, T, D, r, "ar1_drift")
            events, truth, null_mask = [], np.zeros((K, T), bool), np.ones(K, bool)
            skip = np.zeros(T, bool)
        else:
            Y, _, _, events, truth, null_mask = _gen_mixed_panel(seed, K, 40, r, closed_wd=closed, T=T)
            skip = np.zeros(T, bool)
        Z = _scores(Y)
        alm = _conformal_alarms(Z)
        sc = _score_mixed(alm, null_mask, events, truth, ES, T, skip) if mode != "null" else {
            "fdr_open": float(np.mean([alm[:, s].any() for s in range(ES, T)])),
            "det_14": 0.0, "eop": float(alm[:, ES:].sum() / max((T - ES), 1)),
        }
        rows.append({"mode": mode, "r": r, "rep": rep, "seed": seed, **sc})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args()
    t0 = time.perf_counter()
    out = {"meta": {"note": "calendar-aware conformal e-BH prototype; not pre-registered",
                    "K": K, "T": T, "beta": BETA, "kappa": KAPPA, "window": WINDOW, "min_cal": MIN_CAL,
                    "score": "log1p(model step e-value)",
                    "command": "python experiment/code/run_conformal_probe.py " + f"--reps {args.reps} --tag {args.tag}"},
           "rows": []}
    out["rows"] += _run("null", 1.0, args.reps, 865000)
    out["rows"] += _run("mixed", 1.0, args.reps, 800000 + 1000 * 3)
    out["rows"] += _run("mixed", 5.0, args.reps, 800000 + 1000 * 1)
    out["rows"] += _run("mixed", 20.0, args.reps, 800000 + 1000 * 2)
    out["meta"]["seconds"] = time.perf_counter() - t0
    (RES / f"conformal_probe_{args.tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for mode, r in (("null", 1.0), ("mixed", 1.0), ("mixed", 5.0), ("mixed", 20.0)):
        xs = [x for x in out["rows"] if x["mode"] == mode and x["r"] == r]
        f = [x["fdr_open"] for x in xs]
        d = [x["det_14"] for x in xs]
        print(f"{mode} r={r}: n={len(xs)} FDR={np.mean(f):.4f} det={np.mean(d):.4f} "
              f"FDR<=5%={sum(v <= 0.05 for v in f)}/{len(f)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
