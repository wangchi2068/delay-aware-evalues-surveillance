"""Gate 0: lock SB-DEVA-R v2 without RKI held-out data (roadmap 2.2 step 3, Gate 0).

Rule (written before running): the selection rule text is embedded in gate0_stageA.json / gate0_stageB.json.
Stages:
  A  kernels V2-CondProp (c_win 0.5, 1.0) and V2-UncondR1 with the global one-step band q = (0.05, 0.95)
  B  band variants of the Stage-A winner (global q_U 0.75, 0.80, 0.85, 0.90; weekday q_U 0.95;
     noise-corrected global q_U 0.95, amendment 2)
Data: wave-free null grid, Sunday/Monday closure null, S2/S8, RKI development split (truncated, held-out zeroed).

Usage:
  python experiment/code/gate0.py --stage A --workers 8 --rows <rows.jsonl> --out experiment/results/gate0_stageA.json
  python experiment/code/gate0.py --stage B --winner V2-CondProp-c1.0 ...
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from ..config import V2_CANDIDATES, SBDevaConfig
from ..detectors.sb_deva import CalibSpec, dense_violation_sample, run_sbdeva_config
from ..nuisance.components import estimate_causal_components
from ..paths import results_path
from ..simulation.dgp import generate_triangle
from ..utils.jsonio import dump_json
from ..utils.parallel import run_tasks
from ..utils.provenance import provenance
from .common import (LEGACY_SIM, SIM, load_rki, mask_after, null_run_metrics, outbreak_run_metrics,
                     rki_dev_events, weekday_index)

NULL_CELLS = [(K, r) for K in (16, 50) for r in (1.0, 2.0, 5.0, 10.0, 20.0)]
CLOSURE_CELLS = [5.0, 20.0]
SCENARIOS = {"S2": {"levels": (3.0, 150.0)}, "S8": {"levels": (2.0, 20.0)}}
LIMIT_ALL, LIMIT_MAIN = 0.055, 0.050
MAIN_CELLS = {"null_K16_r5", "null_K16_r20", "closure_K16_r5"}
GATED_R = {2.0, 5.0, 10.0, 20.0}


def candidate_registry(stage: str, winner: str | None) -> dict[str, SBDevaConfig]:
    if stage == "A":
        reg = {k: V2_CANDIDATES[k] for k in ("V2-CondProp-c0.5", "V2-CondProp-c1.0", "V2-UncondR1")}
    else:
        base = V2_CANDIDATES[winner]
        reg = {
            f"{winner}|global-q0.75": base.with_(name=f"{winner}|global-q0.75", band_q=(0.25, 0.75)),
            f"{winner}|global-q0.80": base.with_(name=f"{winner}|global-q0.80", band_q=(0.20, 0.80)),
            f"{winner}|global-q0.85": base.with_(name=f"{winner}|global-q0.85", band_q=(0.15, 0.85)),
            f"{winner}|global-q0.90": base.with_(name=f"{winner}|global-q0.90", band_q=(0.10, 0.90)),
            f"{winner}|weekday-q0.95": base.with_(name=f"{winner}|weekday-q0.95", band_mode="onestep_weekday"),
            f"{winner}|noisecorr-q0.95": base.with_(name=f"{winner}|noisecorr-q0.95", band_noise_correct=True),
        }
    return reg


def _cfgs(names: list, stage: str, winner: str | None) -> dict:
    reg = candidate_registry(stage, winner)
    reg["legacy"] = LEGACY_SIM
    return {n: reg[n] for n in names}


def sim_task(task: dict) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(task["seed"])
    closed_wd = tuple(task.get("closed_weekdays", ()))
    Y, fc, dates, events, truth = generate_triangle(
        rng, K=task["K"], T=SIM["T"], D=SIM["D"], level_range=tuple(task["levels"]), r_true=task["r"],
        n_waves=task["n_waves"], closed_weekdays=closed_wd)
    comp = estimate_causal_components(Y)
    es = SIM["eval_start"]
    closed_true = np.isin(np.arange(SIM["T"]) % 7, closed_wd) if closed_wd else None
    row = {"key": task["key"], "cell": task["cell"], "rep": task["rep"], "seed": task["seed"], "methods": {}}
    r1 = comp["r_scales"][1][:, es:]
    row["r1_diag"] = {"median": float(np.median(r1)), "share_lower_clip": float(np.mean(r1 <= 2.0 + 1e-12)),
                      "share_upper_clip": float(np.mean(r1 >= 250.0 - 1e-9))}
    for name, cfg in _cfgs(task["methods"], task["stage"], task.get("winner")).items():
        out = run_sbdeva_config(Y, comp, cfg, CalibSpec(35, es))
        if task["n_waves"] == 0:
            m = null_run_metrics(out, es, closed_true, task["K"], cfg.alpha)
            if task["rep"] < 5:
                m["dense_check"] = dense_violation_sample(out, task["K"], cfg.alpha, n_cells=200, seed=task["seed"])
        else:
            m = outbreak_run_metrics(out, events, truth, es, SIM["T"], SIM["T"] - SIM["onset_end_offset"])
            m["boost_max_rel_violation"] = out.get("boost_violation", {}).get("max_rel_violation")
        m["band"] = {"phi_lo": float(np.mean(out["phi_lo"][es:])), "phi_hi": float(np.mean(out["phi_hi"][es:]))} \
            if out.get("phi_lo") is not None else None
        row["methods"][name] = m
    row["seconds"] = time.perf_counter() - t0
    return row


def rki_dev_task(task: dict) -> dict:
    t0 = time.perf_counter()
    R = load_rki()
    Yd = mask_after(R["Y"], R["dev_end"])
    ev, truth = rki_dev_events(R)
    truth = truth[:, : R["dev_end"]]
    comp = estimate_causal_components(Yd)
    cfg = _cfgs([task["method"]], task["stage"], task.get("winner"))[task["method"]]
    if task["method"] == "legacy":
        from ..config import LEGACY
        cfg = LEGACY
    out = run_sbdeva_config(Yd, comp, cfg, CalibSpec(R["dev_start"], R["dev_end"], use_cells=~truth))
    m = outbreak_run_metrics(out, ev, truth, R["dev_start"], R["dev_end"], R["dev_end"])
    wd = weekday_index(R["dates"][: R["dev_end"]])
    a, t = out["alarms"][:, R["dev_start"]:], truth[:, R["dev_start"]:]
    w = wd[R["dev_start"]:]
    m["far_by_weekday"] = {int(k): float((a[:, w == k] & ~t[:, w == k]).sum() / max((~t[:, w == k]).sum(), 1))
                           for k in range(7)}
    m["closed_days_detected_by_weekday"] = {int(k): int(out["closed"][R["dev_start"]:][w == k].sum()) for k in range(7)}
    m["band"] = out["band"] if isinstance(out["band"], dict) else None
    m["boost_max_rel_violation"] = out.get("boost_violation", {}).get("max_rel_violation")
    return {"key": task["key"], "cell": "rki_dev", "method": task["method"], "metrics": m,
            "seconds": time.perf_counter() - t0}


def build_tasks(stage: str, winner: str | None, reps: dict) -> list:
    methods = list(candidate_registry(stage, winner).keys())
    ref_methods = methods + (["legacy"] if stage == "A" else [])
    tasks = []
    for ci, (K, r) in enumerate(NULL_CELLS):
        n = reps["k16"] if K == 16 else reps["k50"]
        legacy_here = stage == "A" and K == 16 and r in (2.0, 5.0, 20.0)
        for rep in range(n):
            tasks.append({"key": f"{stage}|null_K{K}_r{int(r)}|{rep}", "stage": stage, "winner": winner,
                          "cell": f"null_K{K}_r{int(r)}", "rep": rep, "seed": 700000 + 10000 * ci + rep, "K": K,
                          "r": r, "levels": (3.0, 150.0), "n_waves": 0,
                          "methods": ref_methods if legacy_here else methods})
    for cj, r in enumerate(CLOSURE_CELLS):
        for rep in range(reps["closure"]):
            tasks.append({"key": f"{stage}|closure_K16_r{int(r)}|{rep}", "stage": stage, "winner": winner,
                          "cell": f"closure_K16_r{int(r)}", "rep": rep, "seed": 700000 + 10000 * (20 + cj) + rep,
                          "K": 16, "r": r, "levels": (3.0, 150.0), "n_waves": 0, "closed_weekdays": (6, 0),
                          "methods": ref_methods if stage == "A" else methods})
    for sj, (sn, sc) in enumerate(SCENARIOS.items()):
        for rep in range(reps["scen"]):
            tasks.append({"key": f"{stage}|{sn}|{rep}", "stage": stage, "winner": winner, "cell": sn, "rep": rep,
                          "seed": 800000 + 10000 * sj + rep, "K": 16, "r": 20.0, "levels": sc["levels"],
                          "n_waves": 4, "methods": ref_methods})
    for mth in ref_methods:
        tasks.append({"key": f"{stage}|rki_dev|{mth}", "stage": stage, "winner": winner, "cell": "rki_dev",
                      "method": mth, "kind": "rki"})
    return tasks


def _dispatch(task):
    return rki_dev_task(task) if task.get("kind") == "rki" else sim_task(task)


def aggregate(rows: list, methods: list) -> dict:
    cells: dict = {}
    for row in rows:
        if row["cell"] == "rki_dev":
            cells.setdefault("rki_dev", {})[row["method"]] = row["metrics"]
            continue
        for mth, m in row["methods"].items():
            cells.setdefault(row["cell"], {}).setdefault(mth, []).append(m)
    agg: dict = {}
    for cell, per in cells.items():
        if cell == "rki_dev":
            agg[cell] = per
            continue
        agg[cell] = {}
        for mth, lst in per.items():
            n = len(lst)
            out = {"n_reps": n}
            for key in ("fwer_all", "fwer_open", "cell_rate", "mean_e_step", "mean_T_over_A", "mean_A_prev",
                        "mean_boost", "det_7", "det_14", "det_21", "fdp", "far", "per_day_fdr", "nonelev_fwer"):
                vals = [x[key] for x in lst if x.get(key) is not None]
                if vals:
                    out[key] = float(np.mean(vals))
                    out[key + "_se"] = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else None
            viols = [x.get("boost_max_rel_violation") for x in lst if x.get("boost_max_rel_violation") is not None]
            out["boost_max_rel_violation"] = float(max(viols)) if viols else None
            dense = [x["dense_check"]["max_rel_violation"] for x in lst
                     if x.get("dense_check") and x["dense_check"].get("max_rel_violation") is not None]
            out["dense_check_max_rel_violation"] = float(max(dense)) if dense else None
            if "fwer_all" in out:
                out["fwer_gate"] = max(out["fwer_all"], out.get("fwer_open", 0.0))
            bands = [x["band"] for x in lst if x.get("band")]
            if bands:
                out["band_mean"] = {"phi_lo": float(np.mean([b["phi_lo"] for b in bands])),
                                    "phi_hi": float(np.mean([b["phi_hi"] for b in bands]))}
            agg[cell][mth] = out
    return agg


def evaluate_rule(agg: dict, methods: list) -> dict:
    verdict = {}
    for mth in methods:
        checks, exceed = [], []
        viol = []
        for cell, per in agg.items():
            if cell == "rki_dev" or mth not in per:
                continue
            m = per[mth]
            if m.get("boost_max_rel_violation") is not None:
                viol.append(m["boost_max_rel_violation"])
            if m.get("dense_check_max_rel_violation") is not None:
                viol.append(m["dense_check_max_rel_violation"])
            if "fwer_gate" not in m:
                continue
            r = float(cell.split("_r")[-1])
            if r not in GATED_R:
                continue
            lim = LIMIT_MAIN if cell in MAIN_CELLS else LIMIT_ALL
            checks.append({"cell": cell, "fwer": m["fwer_gate"], "limit": lim, "pass": m["fwer_gate"] <= lim})
            exceed.append(m["fwer_gate"] - lim)
        vmax = max(viol) if viol else None
        power = [agg[s][mth]["det_14"] for s in ("S2", "S8") if s in agg and mth in agg[s]]
        verdict[mth] = {
            "fwer_checks": checks, "all_fwer_pass": all(c["pass"] for c in checks) and len(checks) > 0,
            "max_exceedance": float(max(exceed)) if exceed else None,
            "max_boost_violation": vmax, "boost_pass": (vmax is not None and vmax <= 1e-8),
            "mean_det14_S2_S8": float(np.mean(power)) if power else None,
            "rki_dev_det14": agg.get("rki_dev", {}).get(mth, {}).get("det_14"),
        }
        verdict[mth]["pass"] = verdict[mth]["all_fwer_pass"] and verdict[mth]["boost_pass"]
    simplicity = {"V2-UncondR1": 0, "V2-CondProp-c1.0": 1, "V2-CondProp-c0.5": 2}
    passing = [m for m in methods if verdict[m]["pass"]]
    if passing:
        best = max(verdict[m]["mean_det14_S2_S8"] for m in passing)
        near = [m for m in passing if verdict[m]["mean_det14_S2_S8"] >= best - 0.01]
        if any("|" in m for m in near):
            # Stage B (selection_rule.md): ties within 0.01 -> the wider (more conservative) band, measured by the
            # mean simulated band width phi_hi / phi_lo on S2.  The Stage-A winner with its own q = 0.95 band is
            # compared with these variants in gate0/final_decision.py (code review F2).
            def _w(m):
                bm = agg.get("S2", {}).get(m, {}).get("band_mean")
                return bm["phi_hi"] / bm["phi_lo"] if bm else 0.0
            near.sort(key=lambda m: -_w(m))
        else:
            if len(near) > 1:
                rb = max((verdict[m]["rki_dev_det14"] or 0.0) for m in near)
                near = [m for m in near if (verdict[m]["rki_dev_det14"] or 0.0) >= rb - 1e-12]
            near.sort(key=lambda m: (simplicity.get(m, 9), m))
        chosen, how = near[0], "best power among candidates meeting all criteria"
    else:
        chosen = min(methods, key=lambda m: verdict[m]["max_exceedance"] if verdict[m]["max_exceedance"] is not None else 9)
        how = "no candidate met all criteria: smallest maximum exceedance"
    return {"per_method": verdict, "chosen": chosen, "how": how, "passing": passing}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "B"], required=True)
    ap.add_argument("--winner", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reps-k16", type=int, default=120)
    ap.add_argument("--reps-k50", type=int, default=60)
    ap.add_argument("--reps-closure", type=int, default=120)
    ap.add_argument("--reps-scen", type=int, default=40)
    ap.add_argument("--rows", required=True, help="JSONL with one row per finished task (resumable)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--rule", default=None, help="path of the pre-registered selection rule (copied into the JSON)")
    args = ap.parse_args(argv)
    reps = {"k16": args.reps_k16, "k50": args.reps_k50, "closure": args.reps_closure, "scen": args.reps_scen}
    tasks = build_tasks(args.stage, args.winner, reps)
    # longest tasks first (K = 50 cells) for better load balance
    tasks.sort(key=lambda t: -(t.get("K", 16) * (1 + 5 * (t.get("kind") == "rki"))))
    t0 = time.perf_counter()
    rows = run_tasks(_dispatch, tasks, args.rows, workers=args.workers)
    methods = list(candidate_registry(args.stage, args.winner).keys())
    agg = aggregate(rows, methods)
    decision = evaluate_rule(agg, methods)
    payload = {
        "meta": provenance(f"python experiment/code/gate0.py --stage {args.stage}"
                           + (f" --winner {args.winner}" if args.winner else ""),
                           extra={"reps": reps, "wall_seconds": time.perf_counter() - t0, "n_rows": len(rows),
                                  "limits": {"all": LIMIT_ALL, "main": LIMIT_MAIN, "main_cells": sorted(MAIN_CELLS)},
                                  "heldout_policy": "RKI triangle truncated at 2023-01-01 and cells reported on/after it zeroed"}),
        "candidates": {k: v.to_dict() for k, v in candidate_registry(args.stage, args.winner).items()},
        "cells": agg,
        "decision": decision,
    }
    if args.rule:
        with open(args.rule, encoding="utf-8") as fh:
            payload["selection_rule_text"] = fh.read()
    out = args.out or results_path(f"gate0_stage{args.stage}.json")
    dump_json(payload, out)
    print(f"[gate0] stage {args.stage}: chosen {decision['chosen']} ({decision['how']}); wrote {out}")
    return 0
