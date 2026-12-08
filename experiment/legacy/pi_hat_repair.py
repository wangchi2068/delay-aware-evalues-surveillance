"""pi-hat repair: smoothing / monotone-constraining the incremental arrival fractions.

The wave-free null-grid audit (`null_grid_audit.json`) decomposes the FWER inflation:
with true mu0 and true r but estimated pi-hat, the per-day FWER is 23.84% at r=5 and
40.76% at r=2, whereas with true pi-hat it is 0.73%/1.46%. The Delta-X mean is a weighted
sum of adjacent differences p_d = pi_d - pi_{d-1}, so the discrete derivative amplifies the
estimation noise in pi-hat.

Three pre-declared repairs, each applied inside `estimate_causal_components` only through a
post-processing step on its `pi_hat` output (the shared module is not edited):

* ``diff_smooth``   : smooth the incremental curve p_d with a width-3 moving average on the
                      cumulative curve (equivalent to smoothing pi_d itself before differencing).
* ``concave``       : enforce pi_d non-decreasing and concave in d (isotonic + chord cap), which
                      the true delay CDF satisfies.
* ``both``          : smooth then enforce monotone concavity.

Run:
    python experiment/legacy/pi_hat_repair.py --quick
    python experiment/legacy/pi_hat_repair.py
Output:
    experiment/results/pi_hat_repair.json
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


# --------------------------------------------------------------------------------------
# pi-hat post-processing
# --------------------------------------------------------------------------------------
def smooth_delay_curve(pi: np.ndarray, width: int = 3) -> np.ndarray:
    """Moving average along the delay axis, preserving monotonicity from the left.

    ``pi`` has shape (K, T, D). The residual at the first lag (d=0) is left untouched
    because it is the reference-day completeness, which the band does not smooth.
    """
    K, T, D = pi.shape
    out = pi.copy()
    if D < 3 or width < 3:
        return out
    half = width // 2
    pad = np.pad(pi, ((0, 0), (0, 0), (half, half)), mode="edge")
    kernel = np.ones(width) / width
    sm = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), 2, pad)
    out[:, :, 1:] = sm[:, :, 1:]
    out[:, :, 0] = pi[:, :, 0]
    return np.maximum.accumulate(np.clip(out, 1e-3, 1.0), axis=2)


def enforce_concave_cdf(pi: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators for non-decreasing concavity, then a chord cap.

    A delay CDF pi_d is non-decreasing and concave in d. For each series we first run
    isotonic regression on the increments p_d (which must be non-increasing), then cap each
    value by the linear chord from the endpoints.
    """
    K, T, D = pi.shape
    out = pi.copy()
    inc = np.diff(np.concatenate([np.zeros((K, T, 1)), pi], axis=2), axis=2)  # p_d, d=0..D-1
    inc = np.maximum(inc, 0.0)
    # isotonic (non-increasing) via PAVA on the negated increments, along d
    dec = -inc
    flat = dec.reshape(-1, D)
    for row in range(flat.shape[0]):
        y = flat[row]
        # simple PAVA
        val: list[float] = []
        cnt: list[int] = []
        for v in y:
            val.append(float(v))
            cnt.append(1)
            while len(val) >= 2 and val[-2] > val[-1]:
                c = cnt[-2] + cnt[-1]
                vv = (val[-2] * cnt[-2] + val[-1] * cnt[-1]) / c
                val = val[:-2] + [vv]
                cnt = cnt[:-2] + [c]
        fitted = np.concatenate([np.full(c, v) for v, c in zip(val, cnt)])
        flat[row] = np.minimum(fitted, 0.0)
    inc = np.maximum(-flat.reshape(K, T, D), 0.0)
    cum = np.cumsum(inc, axis=2)
    tot = np.maximum(cum[:, :, -1], 1e-6)
    # chord cap: pi_d <= d/(D-1) * pi_{D-1}
    d = np.arange(D, dtype=np.float64)[None, None, :]
    chord = (d / max(D - 1, 1)) * tot[:, :, None]
    cum = np.minimum(cum, np.maximum(chord, cum * 0.999))
    out = np.maximum.accumulate(np.clip(cum / tot[:, :, None], 1e-3, 1.0), axis=2)
    return out


STRATEGIES = {
    "P0_raw": {"desc": "shipped pi-hat", "fn": None},
    "P1_smooth3": {"desc": "width-3 moving average on pi_d (d>=1)", "fn": smooth_delay_curve},
    "P2_concave": {"desc": "non-decreasing concave CDF with chord cap", "fn": enforce_concave_cdf},
    "P3_both": {"desc": "smooth then concave", "fn": lambda p: enforce_concave_cdf(smooth_delay_curve(p))},
}


def _comp_with(comp: dict, name: str) -> dict:
    fn = STRATEGIES[name]["fn"]
    if fn is None:
        return comp
    out = dict(comp)
    out["pi_hat"] = fn(comp["pi_hat"])
    return out


def _null_task(args: tuple) -> dict:
    name, r_true, seed = args
    rng = np.random.default_rng(seed)
    Y, fc, dates, ev, elev = generate_triangle(
        rng, K=16, T=420, D=41, level_range=(3.0, 150.0),
        r_true=r_true, n_waves=0, delay_kind="ref", shift_at_60=1.0,
    )
    comp = estimate_causal_components(Y, scales=(1, 3, 7, 14), baseline_mode="deva_unbiased")
    comp = _comp_with(comp, name)
    band = calibrate_ambiguity_band(Y, comp["pi_hat"], dev_end_idx=EVAL_START, d_mature=35,
                                    min_pooled_obs=100.0)
    out = run_sb_deva(Y, comp, band=band, robust=True, boosted=True, alpha=ALPHA,
                      lambdas=LAMBDAS, d_inc=D_INC)
    per_day = out["alarms"][:, EVAL_START:].any(axis=0)
    return {
        "kind": "null", "strategy": name, "r_true": r_true, "seed": seed,
        "fwer": float(per_day.mean()), "max_over_s": float(per_day.mean()),
    }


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
    comp = _comp_with(comp, name)
    band = calibrate_ambiguity_band(Y, comp["pi_hat"], dev_end_idx=EVAL_START, d_mature=35,
                                    min_pooled_obs=100.0)
    out = run_sb_deva(Y, comp, band=band, robust=True, boosted=True, alpha=ALPHA,
                      lambdas=LAMBDAS, d_inc=D_INC)
    ev = evaluate_detector(
        out["alarms"], true_events, true_elev, EVAL_START, Y.shape[1],
        onset_start=EVAL_START, onset_end=Y.shape[1] - 25, horizons=(7, 14, 21), n_boot=0,
    )
    return {
        "kind": "power", "strategy": name, "scenario": scen, "seed": seed,
        "det_14": ev["det_14"], "fdp": ev["fdp"], "far": ev["far_outside"],
    }


def _agg(rows: list[dict], key: str) -> dict:
    v = np.array([r[key] for r in rows], dtype=float)
    return {"mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(RES_DIR / "pi_hat_repair.json"))
    args = ap.parse_args()

    global NULL_REPS, POWER_REPS
    if args.quick:
        NULL_REPS, POWER_REPS = 6, 6

    null_tasks = [
        (name, r, 40000 + 1000 * i + rep)
        for i, r in enumerate(NULL_RS)
        for name in STRATEGIES
        for rep in range(NULL_REPS)
    ]
    power_tasks = [
        (name, scen, 50000 + 1000 * j + rep)
        for j, scen in enumerate(("S2", "S8"))
        for name in STRATEGIES
        for rep in range(POWER_REPS)
    ]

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

    out: dict = {"meta": {
        "alpha": ALPHA, "eval_start": EVAL_START, "null_rs": list(NULL_RS),
        "null_reps": NULL_REPS, "power_reps": POWER_REPS,
        "wall_seconds": float(time.perf_counter() - t0),
    }, "strategies": {}, "raw": rows}

    for name, spec in STRATEGIES.items():
        entry = {"desc": spec["desc"], "null": {}, "power": {}}
        for r in NULL_RS:
            sub = [x for x in rows if x["kind"] == "null" and x["strategy"] == name and x["r_true"] == r]
            if sub:
                entry["null"][str(r)] = _agg(sub, "fwer")
        for scen in ("S2", "S8"):
            sub = [x for x in rows if x["kind"] == "power" and x["strategy"] == name and x["scenario"] == scen]
            if sub:
                entry["power"][scen] = {
                    "det_14": _agg(sub, "det_14"),
                    "fdp": _agg(sub, "fdp"),
                    "far": _agg(sub, "far"),
                }
        out["strategies"][name] = entry

    RES_DIR.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))

    print("\n=== per-day global-null FWER (%) ===")
    print(f"{'strategy':14s} {'r20':>8s} {'r5':>8s} {'r2':>8s} {'S2 det14':>9s} {'S8 det14':>9s} {'S2 FDP':>7s}")
    for name, e in out["strategies"].items():
        def g(r):
            v = e["null"].get(str(r))
            return f"{v['mean']*100:.2f}" if v else "-"
        s2 = e["power"].get("S2", {}).get("det_14", {}).get("mean")
        s8 = e["power"].get("S8", {}).get("det_14", {}).get("mean")
        f2 = e["power"].get("S2", {}).get("fdp", {}).get("mean")
        print(f"{name:14s} {g(20):>8s} {g(5):>8s} {g(2):>8s} "
              f"{(f'{s2:.3f}' if s2 else '-'):>9s} {(f'{s8:.3f}' if s8 else '-'):>9s} "
              f"{(f'{f2*100:.2f}%' if f2 else '-'):>7s}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
