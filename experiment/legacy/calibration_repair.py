"""Calibration-repair experiment for SB-DEVA-R: global-null FWER under overdispersion.

Runs the wave-free global-null grid (r = 20, 5, 2; K=16; T=420; ref delays) and the two
power scenarios S2 (reference) and S8 (small counts) under a set of PRE-DECLARED repair
strategies.  Nothing here edits ``deva_core.py`` or ``run_simulation.py``; all strategy
mechanics live in ``repair/deva_repair.py``.

Usage (from repo root, 4 workers max):
    python experiment/legacy/calibration_repair.py            # full run
    python experiment/legacy/calibration_repair.py --quick    # 6 reps smoke
    python experiment/legacy/calibration_repair.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
REPAIR_DIR = HERE / "repair"
if str(REPAIR_DIR) not in sys.path:
    sys.path.insert(0, str(REPAIR_DIR))

from deva_core import (  # noqa: E402
    calibrate_ambiguity_band,
    estimate_causal_components,
    run_sb_deva,
)
from deva_repair import (  # noqa: E402
    build_dx,
    calibrate_dx_band,
    run_sb_deva_variant,
)
from eval_metrics import evaluate_detector  # noqa: E402
from run_simulation import SCENARIOS, generate_triangle  # noqa: E402

ROOT = HERE.parent
RES_DIR = ROOT / "results"

ALPHA = 0.05
EVAL_START = 110
LAMBDAS = (0.0, 0.70, 0.88)
D_INC = 7
N_WORKERS = 4

# Pre-declared strategy configurations.  One configuration per strategy; no tuning
# against the FWER grid below (the choices were fixed before the grid was run).
STRATEGIES: dict[str, dict] = {
    "S0_current": {"desc": "current SB-DEVA-R (baseline)", "kwargs": {}},
    "S1_shared": {"desc": "r_dx = r1 (shared-frailty exact shape)", "kwargs": {"r_dx_mode": "shared"}},
    "S2_indep": {"desc": "r_dx = r1 * eff_mult (independent ref-date exact shape)", "kwargs": {"r_dx_mode": "indep"}},
    "S3_dxband": {"desc": "band from dev-split one-step-ahead dX error (pooled 5/95%)", "kwargs": {"band_mode": "dx"}},
    "S4_r1half": {"desc": "conservative r1 (x0.5), base r_dx shape", "kwargs": {"r1_mult": 0.5}},
    "S5_boostinfl": {"desc": "boost constraint uses mu x 1.15 (nuisance inflation)", "kwargs": {"boost_mu_inflate": 1.15}},
    "S6_shared_r1half": {"desc": "S1 + S4 combined", "kwargs": {"r_dx_mode": "shared", "r1_mult": 0.5}},
    "S7_indep_dxband": {"desc": "S2 + S3 combined", "kwargs": {"r_dx_mode": "indep", "band_mode": "dx"}},
}

NULL_RS = (20.0, 5.0, 2.0)
NULL_LEVELS = (3.0, 150.0)
NULL_REPS = 24
POWER_SCENARIOS = ("S2", "S8")
POWER_REPS = 20


def _seed_tag(r_true: float, rep: int) -> int:
    return int(20000 + 1000 * int(r_true) + rep)


def _band_for(strategy: dict, Y: np.ndarray, comp: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    mode = strategy["kwargs"].get("band_mode", "core")
    if mode == "dx":
        qL, qU, info = calibrate_dx_band(Y, comp, dev_end_idx=EVAL_START, d_inc=D_INC)
        return qL, qU, info
    band = calibrate_ambiguity_band(
        Y, comp["pi_hat"], dev_end_idx=EVAL_START, d_mature=35, min_pooled_obs=100.0
    )
    return band[0], band[1], {"mode": "core"}


def _run_one(task: dict) -> dict:
    kind = task["kind"]
    strat_name = task["strategy"]
    strat = STRATEGIES[strat_name]
    kw = {k: v for k, v in strat["kwargs"].items() if k != "band_mode"}

    if kind == "null":
        r_true = task["r_true"]
        rng = np.random.default_rng(task["seed"])
        Y, fc, dates, true_events, true_elev = generate_triangle(
            rng, K=16, T=420, D=41, level_range=NULL_LEVELS,
            r_true=r_true, n_waves=0, delay_kind="ref", shift_at_60=1.0,
        )
    else:
        cfg = SCENARIOS[task["scenario"]]
        rng = np.random.default_rng(task["seed"])
        Y, fc, dates, true_events, true_elev = generate_triangle(
            rng, K=cfg["K"], T=cfg["T"], D=41,
            level_range=cfg["levels"], r_true=cfg["r"], n_waves=cfg["n_waves"],
            delay_kind=cfg["delay"], shift_at_60=cfg["shift"],
        )

    comp = estimate_causal_components(Y, scales=(1, 3, 7, 14), baseline_mode="deva_unbiased", is_weekly=False)
    qL, qU, binfo = _band_for(strat, Y, comp)
    band = (qL, qU)

    t0 = time.perf_counter()
    out = run_sb_deva_variant(
        Y, comp, band=band, robust=True, boosted=True, alpha=ALPHA,
        lambdas=LAMBDAS, d_inc=D_INC, return_parts=(kind == "null"), **kw,
    )
    secs = time.perf_counter() - t0
    alarms = out["alarms"]

    if kind == "null":
        target_T = 420
        win = alarms[:, EVAL_START:target_T]
        per_day = win.any(axis=0)
        r1 = comp["r_scales"][1][:, EVAL_START:target_T]
        r_dx = out["r_dx"][:, EVAL_START:target_T]
        boost = out["boost_factors"][:, EVAL_START:target_T]
        A = out["A_prev"][:, EVAL_START:target_T]
        vacuous = A >= (16 / ALPHA)
        return {
            "kind": "null",
            "strategy": strat_name,
            "r_true": r_true,
            "seed": task["seed"],
            "per_day_fwer": float(per_day.mean()),
            "n_alarm_days": int(per_day.sum()),
            "n_days": int(per_day.size),
            "alarm_rate": float(win.mean()),
            "r1_median": float(np.median(r1)),
            "r_dx_median": float(np.median(r_dx)),
            "boost_median": float(np.median(boost)),
            "boost_p99": float(np.quantile(boost, 0.99)),
            "frac_cells_vacuous_A": float(vacuous.mean()),
            "frac_alarmdays_vacuous_A": float(
                per_day[vacuous.any(axis=0)].mean() if vacuous.any() else 0.0
            ),
            "band_phi": [float(np.exp(qL[D_INC])), float(np.exp(qU[D_INC]))],
            "band_info": binfo,
            "secs": secs,
        }

    ev = evaluate_detector(
        alarms, true_events, true_elev, EVAL_START, Y.shape[1],
        onset_start=EVAL_START, onset_end=Y.shape[1] - 25, horizons=(7, 14, 21), n_boot=0,
    )
    alm_w = alarms[:, EVAL_START:]
    tru_w = true_elev[:, EVAL_START:]
    fp_s = (alm_w & ~tru_w).sum(axis=0)
    tot_s = alm_w.sum(axis=0)
    per_day_fdr = float(np.mean(np.where(tot_s > 0, fp_s / np.maximum(tot_s, 1), 0.0)))
    return {
        "kind": "power",
        "strategy": strat_name,
        "scenario": task["scenario"],
        "seed": task["seed"],
        "det_7": ev["det_7"],
        "det_14": ev["det_14"],
        "det_21": ev["det_21"],
        "fdp": ev["fdp"],
        "far": ev["far_outside"],
        "panel_fwer": float((fp_s > 0).mean()),
        "per_day_fdr": per_day_fdr,
        "median_delay": ev["median_delay"],
        "total_alarms": ev["total_alarms"],
        "n_events": ev["n_events"],
        "band_phi": [float(np.exp(qL[D_INC])), float(np.exp(qU[D_INC]))],
        "secs": secs,
    }


def _agg(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"mean": None, "se": None, "max": None, "n": 0}
    se = float(np.std(a, ddof=1) / np.sqrt(a.size)) if a.size > 1 else 0.0
    return {"mean": float(a.mean()), "se": se, "max": float(a.max()), "n": int(a.size)}


def _summarise(rows: list[dict], n_reps: int) -> dict:
    out: dict = {"strategies": {}}
    for name in STRATEGIES:
        srows = [r for r in rows if r["strategy"] == name]
        if not srows:
            continue
        entry: dict = {
            "desc": STRATEGIES[name]["desc"],
            "config": {k: v for k, v in STRATEGIES[name]["kwargs"].items()},
            "null": {},
            "power": {},
        }
        for r_true in NULL_RS:
            sub = [r for r in srows if r["kind"] == "null" and r["r_true"] == r_true]
            if not sub:
                continue
            entry["null"][f"r{int(r_true)}"] = {
                "fwer": _agg([r["per_day_fwer"] for r in sub]),
                "alarm_rate": _agg([r["alarm_rate"] for r in sub]),
                "r1_median": float(np.median([r["r1_median"] for r in sub])),
                "r_dx_median": float(np.median([r["r_dx_median"] for r in sub])),
                "boost_median": float(np.median([r["boost_median"] for r in sub])),
                "boost_p99": float(np.median([r["boost_p99"] for r in sub])),
                "frac_cells_vacuous_A": float(np.mean([r["frac_cells_vacuous_A"] for r in sub])),
                "band_phi_median": [
                    float(np.median([r["band_phi"][0] for r in sub])),
                    float(np.median([r["band_phi"][1] for r in sub])),
                ],
                "reps": len(sub),
            }
        for scen in POWER_SCENARIOS:
            sub = [r for r in srows if r["kind"] == "power" and r.get("scenario") == scen]
            if not sub:
                continue
            ok = [r for r in sub if r["n_events"] > 0]
            entry["power"][scen] = {
                "det_7": _agg([r["det_7"] for r in ok]),
                "det_14": _agg([r["det_14"] for r in ok]),
                "det_21": _agg([r["det_21"] for r in ok]),
                "fdp": _agg([r["fdp"] for r in ok]),
                "far": _agg([r["far"] for r in ok]),
                "per_day_fdr": _agg([r["per_day_fdr"] for r in ok]),
                "median_delay": float(np.median([r["median_delay"] for r in ok if r["median_delay"] is not None]))
                if any(r["median_delay"] is not None for r in ok) else None,
                "n_events_mean": float(np.mean([r["n_events"] for r in sub])),
                "reps": len(ok),
            }
        entry["secs_per_rep"] = float(np.mean([r["secs"] for r in srows]))
        out["strategies"][name] = entry
    out["meta"] = {
        "alpha": ALPHA,
        "eval_start": EVAL_START,
        "null_reps": n_reps,
        "null_grid_r": list(NULL_RS),
        "power_scenarios": list(POWER_SCENARIOS),
        "power_reps": POWER_REPS,
        "d_inc": D_INC,
        "lambdas": list(LAMBDAS),
        "n_workers": N_WORKERS,
        "null_level_range": list(NULL_LEVELS),
    }
    return out


def _verdict(summary: dict) -> dict:
    """Pre-declared acceptance rule: r5 <= 0.06, r2 <= 0.06, det_14 S2 >= 0.90, S8 >= 0.70."""
    rows, best = [], None
    for name, e in summary["strategies"].items():
        f5 = e["null"]["r5"]["fwer"]["mean"]
        f2 = e["null"]["r2"]["fwer"]["mean"]
        d2 = e["power"]["S2"]["det_14"]["mean"]
        d8 = e["power"]["S8"]["det_14"]["mean"]
        feasible = bool(f5 <= 0.06 and f2 <= 0.06 and d2 >= 0.90 and d8 >= 0.70)
        row = {
            "strategy": name,
            "fwer_r5": f5,
            "fwer_r2": f2,
            "det_14_S2": d2,
            "det_14_S8": d8,
            "feasible": feasible,
            "excess": max(f5 - 0.05, 0.0) + max(f2 - 0.05, 0.0),
        }
        rows.append(row)
        if best is None or (row["excess"], -(d2 + d8)) < (best["excess"], -(best["det_14_S2"] + best["det_14_S8"])):
            best = row
    return {
        "acceptance_rule": "r5<=0.06 and r2<=0.06 and det_14(S2)>=0.90 and det_14(S8)>=0.70",
        "rows": rows,
        "any_feasible": any(r["feasible"] for r in rows),
        "closest": best,
    }


def self_test() -> None:
    """1) variant with defaults reproduces deva_core.run_sb_deva; 2) band-vacuity diagnostic."""
    rng = np.random.default_rng(999)
    Y, *_ = generate_triangle(
        rng, K=16, T=420, D=41, level_range=(3.0, 150.0), r_true=5.0, n_waves=0,
        delay_kind="ref", shift_at_60=1.0,
    )
    comp = estimate_causal_components(Y, scales=(1, 3, 7, 14), baseline_mode="deva_unbiased")
    band = calibrate_ambiguity_band(Y, comp["pi_hat"], dev_end_idx=110, d_mature=35, min_pooled_obs=100.0)
    ref = run_sb_deva(Y, comp, band=band, robust=True, boosted=True, alpha=ALPHA, lambdas=LAMBDAS, d_inc=D_INC)
    var = run_sb_deva_variant(Y, comp, band=band, robust=True, boosted=True, alpha=ALPHA, lambdas=LAMBDAS, d_inc=D_INC)
    assert np.array_equal(ref["alarms"], var["alarms"]), "variant must reproduce core alarms"
    assert np.allclose(ref["state_score"], var["state_score"]), "variant must reproduce core scores"
    print("[self-test] variant == core: OK")

    bp = build_dx(Y, comp, d_inc=D_INC)
    r_now = np.minimum(bp["r1"] * (0.65 * bp["eff_mult"] + 0.35), 120.0)
    for mode in ("shared", "indep"):
        r_m = np.minimum(
            bp["r1"] * (bp["eff_mult"] if mode == "indep" else 1.0), 120.0
        )
        print(f"[self-test] r_dx {mode}: median={np.median(r_m[:, 110:]):.2f} vs current {np.median(r_now[:, 110:]):.2f}")
    qL, qU, info = calibrate_dx_band(Y, comp, dev_end_idx=110, d_inc=D_INC)
    print(f"[self-test] dX band phi=({np.exp(qL[0]):.3f},{np.exp(qU[0]):.3f}) info={info}")

    # Band vacuity: core boost at A_prev >= K/alpha returns b_max by construction.
    from deva_core import compute_conditional_boost_factor
    b_vac = compute_conditional_boost_factor(400.0, 5.0, 9.0, m=16, alpha=ALPHA, pi_band_ratio=(0.65, 1.30))
    b_tight = compute_conditional_boost_factor(2.0, 5.0, 9.0, m=16, alpha=ALPHA, pi_band_ratio=(0.65, 1.30))
    print(f"[self-test] boost at A=400 -> {b_vac:.2f} (b_max), at A=2 -> {b_tight:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="6 reps / 4 reps smoke test")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--workers", type=int, default=N_WORKERS)
    ap.add_argument("--out", type=str, default=str(RES_DIR / "calibration_repair.json"))
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    global NULL_REPS, POWER_REPS
    if args.quick:
        NULL_REPS, POWER_REPS = 6, 4
    n_workers = max(1, min(4, args.workers))

    tasks: list[dict] = []
    for name in STRATEGIES:
        for r_true in NULL_RS:
            for rep in range(NULL_REPS):
                tasks.append({
                    "kind": "null", "strategy": name, "r_true": r_true,
                    "seed": _seed_tag(r_true, rep),
                })
    for name in STRATEGIES:
        for scen in POWER_SCENARIOS:
            for rep in range(POWER_REPS):
                idx = list(SCENARIOS).index(scen) + 1
                tasks.append({
                    "kind": "power", "strategy": name, "scenario": scen,
                    "seed": 30000 + 1000 * idx + rep,
                })

    t0 = time.perf_counter()
    print(f"[calib-repair] {len(tasks)} tasks, workers={n_workers}", flush=True)
    rows: list[dict] = []
    with Pool(processes=n_workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_run_one, tasks, chunksize=1), 1):
            rows.append(r)
            if i % 20 == 0 or i == len(tasks):
                el = time.perf_counter() - t0
                print(f"  {i}/{len(tasks)} done ({el:.0f}s, eta {el / i * (len(tasks) - i):.0f}s)", flush=True)

    summary = _summarise(rows, NULL_REPS)
    summary["verdict"] = _verdict(summary)
    summary["meta"]["wall_seconds"] = float(time.perf_counter() - t0)
    summary["raw"] = rows

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[calib-repair] wrote {out_path}")

    print("\n=== per-day global-null FWER (%) ===")
    hdr = f"{'strategy':22s}" + "".join(f"{'r' + str(int(r)):>12s}" for r in NULL_RS) \
          + f"{'S2 det14':>12s}{'S8 det14':>12s}{'S2 FDP':>10s}{'S8 FDP':>10s}"
    print(hdr)
    for name, e in summary["strategies"].items():
        cells = ""
        for r_true in NULL_RS:
            a = e["null"][f"r{int(r_true)}"]["fwer"]
            cells += f"{a['mean'] * 100:7.2f}({a['se'] * 100:3.1f})"
        p2, p8 = e["power"]["S2"], e["power"]["S8"]
        print(
            f"{name:22s}{cells}"
            f"{p2['det_14']['mean']:12.3f}{p8['det_14']['mean']:12.3f}"
            f"{p2['fdp']['mean'] * 100:10.2f}{p8['fdp']['mean'] * 100:10.2f}"
        )
    print(f"\nany feasible: {summary['verdict']['any_feasible']}  closest: {summary['verdict']['closest']}")


if __name__ == "__main__":
    main()
