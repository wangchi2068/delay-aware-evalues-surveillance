"""Dispersion-robust classical baseline for the S10 closure panels.

The manuscript's classical comparators use thresholds tuned on the real development split and then
transported to the simulated panels.  At r <= 5 the simulated null is more overdispersed than the
calibration panel, so the transported thresholds are invalid under the null.  This script calibrates
the same classical p-values on *null panels generated at the same r and calendar*, targeting a 5%
per-day null-familywise error rate, and compares the resulting robust thresholds with the fixed
(transported) ones on the shared S10 test panels.

Outputs ``experiment/results/robust_classical.json`` with per-replicate rows and a summary.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from deva.baselines.calendar_wrappers import (
    alarms_from_bundle,
    compute_classical_pvalues_bundle,
)
from deva.experiments.factorial_frontier import _gen_mixed_panel, _score_mixed
from deva.experiments.innovation_rc import score_null
from deva.nuisance.components import estimate_causal_components
from deva.simulation.dgp import EVAL_START, generate_triangle
from deva.utils.provenance import provenance, require_clean_tree

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiment" / "results"
K, T, D = 50, 420, 41
K_NULL = 40
CLOSED = None
ES = EVAL_START
GRIDS = {
    "B4_farrington": (1e-7, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2.5e-2),
    "B4_Agg": (1e-7, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2.5e-2),
    "B5_nbexc": (1e-6, 1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 2.5e-2),
}
FIXED = {"B4_farrington": 1e-3, "B4_Agg": 1e-3, "B5_nbexc": 5e-3}
R_INDEX = {2: 1, 5: 2, 20: 3}
TARGET_FWER = 0.05


def _bundle(Y):
    comp = estimate_causal_components(Y)
    bun = compute_classical_pvalues_bundle(Y, comp, calendar=True, is_weekly=False, w_agg=7)
    return bun


def _calibrate(r: float, n_cal: int, seed0: int) -> dict:
    ci = R_INDEX[int(r)]
    per = {m: {v: [] for v in GRIDS[m]} for m in GRIDS}
    for rep in range(n_cal):
        seed = seed0 + 1000 * ci + rep
        Y, _, _, _, _, null_mask = _gen_mixed_panel(seed, K, K_NULL, r, closed_wd=CLOSED, T=T)
        bun = _bundle(Y)
        skip = bun["skip"]
        for m, grid in GRIDS.items():
            for v in grid:
                alm = alarms_from_bundle(bun, m, v, Y)
                aw = alm[null_mask][:, ES:T]
                any_fa = aw.any(axis=0)
                op = ~np.asarray(skip, dtype=bool)[ES:T]
                per[m][v].append(float(any_fa[op].mean()) if op.any() else 0.0)
    chosen = {}
    table = {}
    for m, grid in GRIDS.items():
        means = {v: float(np.mean(per[m][v])) for v in grid}
        ok = [v for v in grid if means[v] <= TARGET_FWER]
        chosen[m] = max(ok) if ok else min(grid)
        table[m] = {"mean_fwer_open": means, "chosen": chosen[m]}
    return {"chosen": chosen, "table": table}


def _test(r: float, reps: int, seed0: int, robust: dict) -> list:
    ci = R_INDEX[int(r)]
    rows = []
    for rep in range(reps):
        seed = seed0 + 1000 * ci + rep
        Y, _, _, events, truth, null_mask = _gen_mixed_panel(seed, K, K_NULL, r, closed_wd=CLOSED, T=T)
        bun = _bundle(Y)
        skip = bun["skip"]
        for m in GRIDS:
            for label, v in (("robust", robust[m]), ("fixed", FIXED[m])):
                alm = alarms_from_bundle(bun, m, v, Y)
                sc = _score_mixed(alm, null_mask, events, truth, ES, T, skip)
                rows.append({
                    "r": r, "rep": rep, "seed": seed, "method": m, "arm": label, "setting": v,
                    "det_14": sc["det_14"], "fdr_open": sc["fdr_open"], "fwer_open": sc["fwer_open"],
                    "eop": sc["eop"], "n_open": sc["n_open"],
                })
    return rows


def _summary(rows: list) -> dict:
    out = {}
    for r in sorted({x["r"] for x in rows}):
        out[str(r)] = {}
        for m in GRIDS:
            out[str(r)][m] = {}
            for label in ("robust", "fixed"):
                xs = [x for x in rows if x["r"] == r and x["method"] == m and x["arm"] == label]
                d = {}
                for k in ("det_14", "fdr_open", "fwer_open", "eop"):
                    vals = [x[k] for x in xs]
                    d[k] = float(np.mean(vals))
                    d[k + "_se"] = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
                d["setting"] = float(xs[0]["setting"]) if xs else None
                d["n"] = len(xs)
                out[str(r)][m][label] = d
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--cal-reps", type=int, default=12)
    ap.add_argument("--seed0", type=int, default=62000)
    ap.add_argument("--cal-seed0", type=int, default=96000)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    require_clean_tree(args.allow_dirty)
    t0 = time.perf_counter()
    cmd = ("python experiment/code/run_robust_classical.py "
           + " ".join(f"--{k.replace('_', '-')} {v}" for k, v in vars(args).items() if k != "allow_dirty"))
    out = {"meta": provenance(cmd, extra={
        "K": K, "T": T, "k_null": K_NULL, "closed_weekdays": list(CLOSED) if CLOSED else None, "target_fwer": TARGET_FWER,
        "note": "post-hoc dispersion-robust classical calibration; not part of the pre-registered test"}),
        "calibration": {}, "rows": []}
    for r in (2, 5, 20):
        cal = _calibrate(float(r), args.cal_reps, args.cal_seed0)
        out["calibration"][str(r)] = cal
        out["rows"].extend(_test(float(r), args.reps, args.seed0, cal["chosen"]))
        print(f"[robust] r={r} calibrated {cal['chosen']}", flush=True)
    out["summary"] = _summary(out["rows"])
    out["meta"]["seconds"] = time.perf_counter() - t0
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / f"robust_classical_{args.tag}.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {p} in {out['meta']['seconds']:.1f}s")
    for r, mr in out["summary"].items():
        print(f"r={r}")
        for m, mr2 in mr.items():
            print(f"  {m}: robust det={mr2['robust']['det_14']:.3f} fdr={mr2['robust']['fdr_open']:.4f} "
                  f"(setting {mr2['robust']['setting']}) | fixed det={mr2['fixed']['det_14']:.3f} "
                  f"fdr={mr2['fixed']['fdr_open']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
