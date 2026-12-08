"""E1 (wave-free null grid), E2 (stress scenarios + band frontier) and E3 (S1-S9) simulation drivers.

All three use ``deva.simulation.runner.evaluate_replicate`` with per-replicate rows persisted to JSONL
(resumable).  SB-DEVA-R v2 is the configuration locked at Gate 0 (experiment/config/sbdeva_v2.json);
the legacy configuration is the 77d7f28 shipped SB-DEVA-R.  Classical thresholds are calibrated with the
77d7f28 rule on separate calibration replicates (seeds 90000+); for null cells the S2-calibrated
thresholds are used (as for "S1_at_S2_cal" in the first submission).

  E1  null_grid_audit_v2.json   K in {16, 50} x r in {1, 2, 5, 10, 20}, seeds 1000 + rep (77d7f28 scheme)
  E2  stress_simulations.json   S10-S14 (deva.simulation.scenarios.STRESS) + band frontier q_U 0.75..0.95
  E3  simulation_s1_s9_v2.json  S1-S9, seeds 1000 * (idx + 1) + rep (77d7f28 scheme)
"""

from __future__ import annotations

import argparse
import time

from ..config import load_primary_config
from ..paths import RESULTS_DIR, results_path
from ..simulation.runner import CLASSICAL, ONLINE, aggregate_replicates, calibrate_classical, evaluate_replicate
from ..simulation.scenarios import SCENARIOS, STRESS
from ..utils.jsonio import dump_json
from ..utils.parallel import run_tasks
from ..utils.provenance import provenance
from .common import LEGACY_SIM

V2, LEG = "SB-DEVA-R v2", "SB-DEVA-R legacy"


def _sb_configs(primary, extra: dict | None = None) -> dict:
    d = {V2: primary.to_dict(), LEG: LEGACY_SIM.to_dict()}
    if extra:
        d.update({k: v.to_dict() for k, v in extra.items()})
    return d


def _rows_path(name: str, rows_dir):
    from pathlib import Path
    base = Path(rows_dir) if rows_dir else RESULTS_DIR / "raw"
    base.mkdir(parents=True, exist_ok=True)
    return base / f"{name}.jsonl"


def run_e1(reps: int, workers: int, rows_dir=None, quick=False) -> dict:
    primary = load_primary_config()
    th = calibrate_classical(SCENARIOS["S2"], workers=workers)
    methods = [V2, LEG, *ONLINE, *CLASSICAL]
    tasks = []
    cells = [(K, r) for K in (16, 50) for r in (1.0, 2.0, 5.0, 10.0, 20.0)]
    for K, r in cells:
        sc = dict(SCENARIOS["S1"], K=K, r=r)
        for rep in range(reps):
            tasks.append({"key": f"E1|K{K}_r{int(r)}|{rep}", "seed": 1000 + rep, "scenario": sc,
                          "scenario_name": f"K{K}_r{int(r)}", "methods": methods, "sb_configs": _sb_configs(primary),
                          "thresholds": th, "online_source": V2})
    rows = run_tasks(evaluate_replicate, tasks, _rows_path("e1_null_grid", rows_dir), workers=workers)
    cells_out = {}
    for K, r in cells:
        name = f"K{K}_r{int(r)}"
        sub = [x for x in rows if x["scenario"] == name]
        agg = aggregate_replicates(sub)
        import numpy as np
        agg["_r1_diag"] = {k: float(np.mean([x["r1_diag"][k] for x in sub])) for k in sub[0]["r1_diag"]} if sub else {}
        cells_out[name] = agg
    return {"cells": cells_out, "thresholds_S2_calibrated": th, "reps": reps,
            "primary_config": primary.to_dict(), "methods": methods}


def run_e1_clip(reps: int, workers: int, rows_dir=None, lower: float = 0.5) -> dict:
    """U-06 (review Minor 5): the wave-free null at small r with the lower clip of r_hat_1 relaxed from 2 to
    ``lower`` (v2 and legacy only; same seeds as E1, so cells are paired with null_grid_audit_v2.json)."""
    import numpy as np
    primary = load_primary_config()
    methods = [V2, LEG]
    cells = [(16, r) for r in (1.0, 2.0, 5.0)]
    tasks = []
    for K, r in cells:
        sc = dict(SCENARIOS["S1"], K=K, r=r)
        for rep in range(reps):
            tasks.append({"key": f"E1clip|K{K}_r{int(r)}|{rep}", "seed": 1000 + rep, "scenario": sc,
                          "scenario_name": f"K{K}_r{int(r)}", "methods": methods, "sb_configs": _sb_configs(primary),
                          "r1_clip": (lower, 250.0)})
    rows = run_tasks(evaluate_replicate, tasks, _rows_path("e1_r1clip", rows_dir), workers=workers)
    out = {}
    for K, r in cells:
        name = f"K{K}_r{int(r)}"
        sub = [x for x in rows if x["scenario"] == name]
        agg = aggregate_replicates(sub)
        agg["_r1_diag"] = {k: float(np.mean([x["r1_diag"][k] for x in sub])) for k in sub[0]["r1_diag"]} if sub else {}
        out[name] = agg
    return {"cells": out, "r1_clip": [lower, 250.0], "reps": reps, "primary_config": primary.to_dict(), "methods": methods}


def run_e3(reps: int | None, workers: int, rows_dir=None) -> dict:
    primary = load_primary_config()
    extra = {"SB-DEVA-P v2": primary.with_(name="plug-in", robust=False)}
    out = {}
    methods_base = [V2, LEG, "SB-DEVA-P v2", "MS-DEVA-R", "DEVA-1d-R", "DEVA-1d-P", "B1_naive", *CLASSICAL, *ONLINE]
    tasks, cal = [], {}
    for idx, (sn, sc) in enumerate(SCENARIOS.items()):
        cal[sn] = calibrate_classical(sc, workers=workers)
        n = reps or sc["reps"]
        for rep in range(n):
            tasks.append({"key": f"E3|{sn}|{rep}", "seed": 1000 * (idx + 1) + rep, "scenario": sc, "scenario_name": sn,
                          "methods": methods_base, "sb_configs": _sb_configs(primary, extra), "thresholds": cal[sn],
                          "online_source": V2})
    for rep in range(reps or SCENARIOS["S1"]["reps"]):
        tasks.append({"key": f"E3|S1_at_S2_cal|{rep}", "seed": 1000 + rep, "scenario": SCENARIOS["S1"],
                      "scenario_name": "S1_at_S2_cal", "methods": methods_base, "sb_configs": _sb_configs(primary, extra),
                      "thresholds": cal["S2"], "online_source": V2})
    rows = run_tasks(evaluate_replicate, tasks, _rows_path("e3_s1_s9", rows_dir), workers=workers)
    for sn in list(SCENARIOS) + ["S1_at_S2_cal"]:
        sub = [x for x in rows if x["scenario"] == sn]
        out[sn] = {"desc": SCENARIOS.get(sn, SCENARIOS["S1"])["desc"], "calibrated": cal.get(sn, cal["S2"]),
                   "methods": aggregate_replicates(sub), "reps": len(sub)}
    return {"scenarios": out, "primary_config": primary.to_dict()}


def run_e2(reps: int | None, workers: int, rows_dir=None, frontier_reps: int = 60) -> dict:
    primary = load_primary_config()
    methods = [V2, LEG, "B7_prov_bh", "B8_bayes_nowcast", "B4_farrington", "B5_nbexc", "e-LOND"]
    tasks, cal = [], {}
    for j, (sn, sc) in enumerate(STRESS.items()):
        cal_sc = sc if sc["n_waves"] > 0 else dict(sc, n_waves=4)
        cal[sn] = calibrate_classical(cal_sc, workers=workers)
        for rep in range(reps or sc["reps"]):
            tasks.append({"key": f"E2|{sn}|{rep}", "seed": 600000 + 10000 * j + rep, "scenario": sc, "scenario_name": sn,
                          "methods": methods, "sb_configs": _sb_configs(primary), "thresholds": cal[sn], "online_source": V2})
    # band frontier (roadmap 2.3 / M10)
    fr_cfgs = {f"q{q:.2f}": primary.with_(name=f"q{q:.2f}", band_q=(round(1 - q, 2), q)) for q in (0.75, 0.80, 0.85, 0.90, 0.95)}
    fr_cells = {"null_r20": dict(SCENARIOS["S1"], r=20.0), "null_r5": dict(SCENARIOS["S1"], r=5.0),
                "null_r2": dict(SCENARIOS["S1"], r=2.0), "S2": SCENARIOS["S2"], "S8": SCENARIOS["S8"]}
    for j, (cn, sc) in enumerate(fr_cells.items()):
        for rep in range(frontier_reps):
            tasks.append({"key": f"E2F|{cn}|{rep}", "seed": 650000 + 10000 * j + rep, "scenario": sc,
                          "scenario_name": f"frontier_{cn}", "methods": list(fr_cfgs),
                          "sb_configs": {k: v.to_dict() for k, v in fr_cfgs.items()}})
    rows = run_tasks(evaluate_replicate, tasks, _rows_path("e2_stress", rows_dir), workers=workers)
    scen = {sn: {"desc": STRESS[sn]["desc"], "calibrated": cal[sn],
                 "methods": aggregate_replicates([x for x in rows if x["scenario"] == sn])} for sn in STRESS}
    frontier = {cn: aggregate_replicates([x for x in rows if x["scenario"] == f"frontier_{cn}"]) for cn in fr_cells}
    return {"scenarios": scen, "band_frontier": frontier, "primary_config": primary.to_dict()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["E1", "E1clip", "E2", "E3"], required=True)
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rows-dir", default=None, help="directory for the per-replicate JSONL rows (resumable)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    if args.exp == "E1":
        res = run_e1(args.reps or 200, args.workers, args.rows_dir)
        name = "null_grid_audit_v2.json"
    elif args.exp == "E1clip":
        res = run_e1_clip(args.reps or 200, args.workers, args.rows_dir)
        name = "null_grid_r1clip_v2.json"
    elif args.exp == "E2":
        res = run_e2(args.reps, args.workers, args.rows_dir, frontier_reps=args.reps or 60)
        name = "stress_simulations.json"
    else:
        res = run_e3(args.reps, args.workers, args.rows_dir)
        name = "simulation_s1_s9_v2.json"
    res["meta"] = provenance(f"python experiment/code/run_simulation.py --exp {args.exp}",
                             extra={"wall_seconds": time.perf_counter() - t0, "workers": args.workers})
    out = args.out or results_path(name)
    dump_json(res, out)
    print(f"[{args.exp}] wrote {out} in {time.perf_counter() - t0:.0f}s")
    return 0
