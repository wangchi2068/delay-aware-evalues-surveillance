"""mu0 repair: the wave-free FWER inflation is driven by the baseline, not by pi-hat.

Corrected single-component decomposition (6 seeds per cell, wave-free).
Replacing only mu0 by its true value moves the per-day FWER from 14.84% to 1.40% at r=5 and
from 29.73% to 6.02% at r=2. Replacing only pi-hat by the truth does nothing. So the
shipped baseline `[s-49, s-15)` with a two-half damped-trend projection is the weak link:
its sampling error on a ~35-day window is large relative to the count level, and the
distribution has a 5-95% ratio span of roughly 0.71-1.26 at r=5 (0.63-1.37 at r=2).

Three pre-declared repairs, each a post-processing step on the mu0 array (deva_core.py is
not edited):

* ``long_window`` : re-estimate the local level on a longer causal window and shrink the
                   shipped value toward it (pooled-state geometric shrinkage).
* ``floor``      : add a relative-error floor, mu0 <- mu0 * (1 + z * se_rel), which inflates
                   the null mean conservatively instead of leaving it noisy.
* ``both``       : long-window shrinkage plus the floor.

Run:
    python experiment/legacy/mu0_repair.py --quick
    python experiment/legacy/mu0_repair.py
Output:
    experiment/results/mu0_repair.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from deva_core import (  # noqa: E402
    calibrate_ambiguity_band,
    estimate_causal_components,
    run_sb_deva,
)
from eval_metrics import evaluate_detector  # noqa: E402
from run_simulation import SCENARIOS, generate_triangle  # noqa: E402

RES_DIR = ROOT / "results"
ALPHA = 0.05
EVAL_START = 110
D_INC = 7
LAMBDAS = (0.0, 0.70, 0.88)
NULL_RS = (20.0, 5.0, 2.0)
NULL_REPS = 20
POWER_REPS = 16
SHRINK = 0.5      # weight on the long-window level when shrinking
LONG_WIN = 70     # causal baseline window in days for the long-window re-estimate
FLOOR_Z = 0.5     # multiplier on the relative standard error for the floor repair


# --------------------------------------------------------------------------------------
# mu0 post-processing
# --------------------------------------------------------------------------------------
def long_window_level(Y: np.ndarray, pi_hat: np.ndarray, s: int, win: int = LONG_WIN) -> np.ndarray:
    """Causal level estimate on ``[s-win-15, s-15)`` in thinned units, per state.

    Only cells with ``u + d <= s - 1`` are read, so the estimate stays F_{s-1}-measurable.
    """
    K, T, D = Y.shape
    hi = max(1, s - 15)
    lo = max(0, hi - win)
    if hi <= lo + 3:
        return np.full(K, np.nan)
    us = np.arange(lo, hi)
    ds = np.minimum((s - 1) - us, D - 1)
    pis = np.maximum(pi_hat[:, s, ds], 0.05)
    zh = Y[:, us, ds] / pis
    # de-seasonalise by the per-state mean over the window, then take the level
    return zh.mean(axis=1)


def apply_long_window_shrink(Y: np.ndarray, comp: dict, shrink: float = SHRINK) -> dict:
    K, T, D = Y.shape
    out = {k: v for k, v in comp.items()}
    mu = comp["mu0"].copy()
    pi_hat = comp["pi_hat"]
    for s in range(T):
        lvl = long_window_level(Y, pi_hat, s)
        ok = np.isfinite(lvl) & (lvl > 0)
        if not np.any(ok):
            continue
        # geometric shrinkage of the shipped value toward the longer-window level
        ratio = np.exp(shrink * np.log(np.maximum(lvl[ok], 1e-3) / np.maximum(mu[ok, s], 1e-3)))
        mu[ok, s] = mu[ok, s] * np.clip(ratio, 0.5, 2.0)
    out["mu0"] = mu
    return out


def apply_mu_floor(comp: dict, z: float = FLOOR_Z) -> dict:
    """Inflate mu0 by a relative standard-error floor, state-adaptively.

    The relative standard error of a count mean on a ~35-day window is about
    1/sqrt(35 * mu_prov); the floor multiplies mu0 by (1 + z * se_rel) so low-count states
    get a larger conservative inflation. This widens the null without touching pi-hat.
    """
    out = {k: v for k, v in comp.items()}
    mu = comp["mu0"].copy()
    se_rel = 1.0 / np.sqrt(np.maximum(35.0 * mu, 1.0))
    out["mu0"] = np.maximum(mu * (1.0 + z * se_rel), 0.1)
    return out


def _m1(Y, comp):
    return apply_long_window_shrink(Y, comp)


def _m2(Y, comp):
    return apply_mu_floor(comp)


def _m3(Y, comp):
    return apply_mu_floor(apply_long_window_shrink(Y, comp))


# each entry takes (Y, comp) explicitly so the dispatch never guesses the argument order
STRATEGIES = {
    "M0_raw": {"desc": "shipped mu0", "fn": None},
    "M1_longwin": {"desc": f"shrink mu0 toward a {LONG_WIN}-day causal level (w={SHRINK})",
                   "fn": _m1},
    "M2_floor": {"desc": f"mu0 x (1 + {FLOOR_Z}/sqrt(35 mu))", "fn": _m2},
    "M3_both": {"desc": "M1 then M2", "fn": _m3},
}


def _comp_with(Y: np.ndarray, comp: dict, name: str) -> dict:
    fn = STRATEGIES[name]["fn"]
    if fn is None:
        return comp
    return fn(Y, comp)


def _null_task(args: tuple) -> dict:
    name, r_true, seed = args
    rng = np.random.default_rng(seed)
    Y, fc, dates, ev, elev = generate_triangle(
        rng, K=16, T=420, D=41, level_range=(3.0, 150.0),
        r_true=r_true, n_waves=0, delay_kind="ref", shift_at_60=1.0,
    )
    comp = estimate_causal_components(Y, scales=(1, 3, 7, 14), baseline_mode="deva_unbiased")
    comp = _comp_with(Y, comp, name)
    band = calibrate_ambiguity_band(Y, comp["pi_hat"], dev_end_idx=EVAL_START, d_mature=35,
                                    min_pooled_obs=100.0)
    out = run_sb_deva(Y, comp, band=band, robust=True, boosted=True, alpha=ALPHA,
                      lambdas=LAMBDAS, d_inc=D_INC)
    per_day = out["alarms"][:, EVAL_START:].any(axis=0)
    return {"kind": "null", "strategy": name, "r_true": r_true, "seed": seed,
            "fwer": float(per_day.mean())}


def _power_task(args: tuple) -> dict:
    name, scen, seed = args
    cfg = SCENARIOS[scen]
    rng = np.random.default_rng(seed)
    Y, fc, dates, true_events, true_elev = generate_triangle(
        rng, K=cfg["K"], T=cfg["T"], D=41, level_range=cfg["levels"],
        r_true=cfg["r"], n_waves=cfg["n_waves"], delay_kind=cfg["delay"],
        shift_at_60=cfg["shift"],
    )
    comp = estimate_causal_components(Y, scales=(1, 3, 7, 14), baseline_mode="deva_unbiased")
    comp = _comp_with(Y, comp, name)
    band = calibrate_ambiguity_band(Y, comp["pi_hat"], dev_end_idx=EVAL_START, d_mature=35,
                                    min_pooled_obs=100.0)
    out = run_sb_deva(Y, comp, band=band, robust=True, boosted=True, alpha=ALPHA,
                      lambdas=LAMBDAS, d_inc=D_INC)
    ev = evaluate_detector(out["alarms"], true_events, true_elev, EVAL_START, Y.shape[1],
                           onset_start=EVAL_START, onset_end=Y.shape[1] - 25,
                           horizons=(7, 14, 21), n_boot=0)
    return {"kind": "power", "strategy": name, "scenario": scen, "seed": seed,
            "det_14": ev["det_14"], "fdp": ev["fdp"], "far": ev["far_outside"]}


def _agg(rows: list[dict], key: str) -> dict:
    v = np.array([r[key] for r in rows], dtype=float)
    return {"mean": float(v.mean()),
            "se": float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(RES_DIR / "mu0_repair.json"))
    args = ap.parse_args()

    global NULL_REPS, POWER_REPS
    if args.quick:
        NULL_REPS, POWER_REPS = 6, 6

    null_tasks = [(n, r, 60000 + 1000 * i + rep)
                  for i, r in enumerate(NULL_RS) for n in STRATEGIES for rep in range(NULL_REPS)]
    power_tasks = [(n, s, 70000 + 1000 * j + rep)
                   for j, s in enumerate(("S2", "S8")) for n in STRATEGIES for rep in range(POWER_REPS)]

    t0 = time.perf_counter()
    rows: list[dict] = []
    with Pool(processes=max(1, min(4, args.workers))) as pool:
        for i, r in enumerate(pool.imap_unordered(_null_task, null_tasks, chunksize=1), 1):
            rows.append(r)
            if i % 20 == 0 or i == len(null_tasks):
                print(f"  null {i}/{len(null_tasks)} ({time.perf_counter()-t0:.0f}s)", flush=True)
        for i, r in enumerate(pool.imap_unordered(_power_task, power_tasks, chunksize=1), 1):
            rows.append(r)
            if i % 20 == 0 or i == len(power_tasks):
                print(f"  power {i}/{len(power_tasks)} ({time.perf_counter()-t0:.0f}s)", flush=True)

    out = {"meta": {"alpha": ALPHA, "eval_start": EVAL_START, "null_rs": list(NULL_RS),
                    "null_reps": NULL_REPS, "power_reps": POWER_REPS,
                    "shrink": SHRINK, "long_win": LONG_WIN, "floor_z": FLOOR_Z,
                    "wall_seconds": float(time.perf_counter() - t0)},
           "strategies": {}, "raw": rows}
    for name, spec in STRATEGIES.items():
        e = {"desc": spec["desc"], "null": {}, "power": {}}
        for r in NULL_RS:
            sub = [x for x in rows if x["kind"] == "null" and x["strategy"] == name and x["r_true"] == r]
            if sub:
                e["null"][str(r)] = _agg(sub, "fwer")
        for scen in ("S2", "S8"):
            sub = [x for x in rows if x["kind"] == "power" and x["strategy"] == name and x["scenario"] == scen]
            if sub:
                e["power"][scen] = {"det_14": _agg(sub, "det_14"), "fdp": _agg(sub, "fdp"),
                                    "far": _agg(sub, "far")}
        out["strategies"][name] = e

    RES_DIR.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))

    print("\n=== per-day global-null FWER (%) ===")
    print(f"{'strategy':12s} {'r20':>8s} {'r5':>8s} {'r2':>8s} {'S2 det14':>9s} {'S8 det14':>9s} {'S2 FDP':>7s}")
    for name, e in out["strategies"].items():
        def g(r):
            v = e["null"].get(str(r))
            return f"{v['mean']*100:.2f}" if v else "-"
        s2 = e["power"].get("S2", {}).get("det_14", {}).get("mean")
        s8 = e["power"].get("S8", {}).get("det_14", {}).get("mean")
        f2 = e["power"].get("S2", {}).get("fdp", {}).get("mean")
        print(f"{name:12s} {g(20):>8s} {g(5):>8s} {g(2):>8s} "
              f"{(f'{s2:.3f}' if s2 else '-'):>9s} {(f'{s8:.3f}' if s8 else '-'):>9s} "
              f"{(f'{f2*100:.2f}%' if f2 else '-'):>7s}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
