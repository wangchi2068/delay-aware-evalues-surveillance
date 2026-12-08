"""Reset x boost/discount ablation of the e-value decision back-ends (revision r3, review item P2-1).

The manuscript attributes the lower RKI alarm burden of restarted e-d-BH (Arm B) relative to SB-DEVA-R (Arm C)
to *resetting* rejected streams, but Arms B and C differ in three ways at once: the accumulator (undiscounted
Shiryaev-Roberts sum R = e (1 + R) vs the lambda-discounted, capped mixture A = mean_l[(1-l) + l min(E_l, C)]),
conditional boosting, and reset after rejection.  This module runs every combination on the *same* step
e-values (same front-end, same panels):

    accumulator in {SR, discount}  x  boost in {off, on}  x  reset in {off, on}

Arm B = (SR, off, on) and Arm C = (discount, on, off); the review's 2x2 (reset x boost/discount) is the
sub-design {SR+no boost, discount+boost} x reset.  Boosting on the SR accumulator uses the same conditional
boost as SB-DEVA-R with the predictable multiplier A = 1 + R(s-1) (largest b with
sup_phi E[T(b (1+R) e)] <= 1 + R).  Reset sets R to 0 (SR) or every E_l to its initial value 1 (discount).
Each arm is run over a common level grid, so arms can be compared both at equal nominal level and at matched
realised FDR (monotone interpolation of the mean frontier).

Mixed panels: K = 50, K0/K = 0.80, r in {2, 5, 20}, the main-comparison seed block of ``seeds.py`` (identical
panels to the matched-FDR frontier).  Real data: RKI validation split (det14, FA/yr with exact Poisson and
28-day block-bootstrap CIs, total alarms/yr, quiet-cell FAR).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from ..boost import _boost_core
from ..config import config_from_dict, load_primary_config
from ..detectors.sb_deva import CalibSpec, run_sbdeva_config
from ..ebh import e_bh
from ..evalues import RHO_GRID
from ..evaluation.revision_stats import mean_se, paired_diff
from ..nuisance.components import estimate_causal_components
from ..paths import RESULTS_DIR, results_path
from ..simulation.dgp import EVAL_START
from ..utils.jsonio import clean, dump_json
from ..utils.parallel import _init_worker, read_jsonl
from ..utils.provenance import provenance, require_clean_tree
from .seeds import SEED_FORMULA, factorial_seed

ARMS = [(acc, boost, reset) for acc in ("sr", "discount") for boost in (False, True) for reset in (False, True)]
LEVELS = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20)
CELLS = (("r2_k0_80", 2.0), ("r5_k0_80", 5.0), ("r20_k0_80", 20.0))


def arm_name(acc: str, boost: bool, reset: bool) -> str:
    return f"{'SR' if acc == 'sr' else 'Disc'}|{'boost' if boost else 'noboost'}|{'reset' if reset else 'noreset'}"


ARM_LABELS = {
    arm_name("sr", False, True): "Arm B: restarted e-d-BH",
    arm_name("discount", True, False): "Arm C: SB-DEVA-R",
}


def ablation_engine(e: np.ndarray, mu: np.ndarray, r: np.ndarray, phi_lo, phi_hi, closed: np.ndarray, *,
                    accumulator: str, boost: bool, reset: bool, level: float, start: int,
                    lambdas=(0.0, 0.70, 0.88), cap: float = 500.0, b_max: float = 80.0, n_bisect: int = 18,
                    rho_grid=RHO_GRID) -> dict:
    """One decision back-end on precomputed step e-values ``e`` (K, T).  Returns alarms and boost counts.

    (SR, no boost, reset) reproduces ``detectors.online.restarted_ed_bh``; (discount, boost, no reset) reproduces
    ``detectors.sb_deva.run_engine`` (tested in test_revision_r3_ablation.py)."""
    K, T = e.shape
    alarms = np.zeros((K, T), dtype=bool)
    R = np.zeros(K)
    E_lam = np.ones((len(lambdas), K))
    is_closed = np.zeros(T, dtype=bool) if closed is None else np.asarray(closed, dtype=bool)
    n_boost_gt1 = 0
    for s in range(start, T):
        if is_closed[s]:
            continue
        if accumulator == "sr":
            prev = 1.0 + R
        else:
            prev = np.mean([(1.0 - lam) + lam * np.minimum(E_lam[li], cap) for li, lam in enumerate(lambdas)], axis=0)
        e_s = e[:, s]
        if boost:
            rat = (float(phi_lo[s]), float(phi_hi[s])) if phi_lo is not None else None
            b = np.array([_boost_core(prev[i], mu[i, s], r[i, s], K, level, rho_grid, rat, b_max, n_bisect).b
                          for i in range(K)])
            n_boost_gt1 += int(np.sum(b > 1.0 + 1e-12))
        else:
            b = 1.0
        stat = b * prev * e_s
        if accumulator == "sr":
            R = e_s * (1.0 + R)
        else:
            for li, lam in enumerate(lambdas):
                E_lam[li] = e_s * ((1.0 - lam) + lam * np.minimum(E_lam[li], cap))
        rej, _ = e_bh(stat, alpha=level)
        alarms[:, s] = rej
        if reset and rej.any():
            if accumulator == "sr":
                R = np.where(rej, 0.0, R)
            else:
                E_lam[:, rej] = 1.0
    return {"alarms": alarms, "n_boost_gt1": n_boost_gt1}


def front_end(Y: np.ndarray, comp: dict, cfg, calib: CalibSpec, is_weekly: bool = False) -> dict:
    """Step e-values, predictive arrays, band and closed days of the locked front-end (no boosting needed)."""
    out = run_sbdeva_config(Y, comp, cfg.with_(boosted=False, track_boost=False), calib, is_weekly=is_weekly)
    return {"e": out["e_step"], "mu": out["mu_dx"], "r": out["r_dx"], "phi_lo": out["phi_lo"],
            "phi_hi": out["phi_hi"], "closed": out["closed"]}


def run_arms(fe: dict, cfg, start: int, levels=LEVELS, arms=ARMS):
    for acc, boost, reset in arms:
        for lv in levels:
            res = ablation_engine(fe["e"], fe["mu"], fe["r"], fe["phi_lo"], fe["phi_hi"], fe["closed"],
                                  accumulator=acc, boost=boost, reset=reset, level=lv, start=start,
                                  lambdas=tuple(cfg.lambdas), cap=cfg.cap, b_max=cfg.b_max, n_bisect=cfg.n_bisect)
            yield arm_name(acc, boost, reset), lv, res


# ----------------------------------------------------------------------------------------------
# Mixed panels
# ----------------------------------------------------------------------------------------------
def _eval_rep(task: dict) -> dict:
    from .factorial_frontier import _gen_mixed_panel, _score_mixed
    seed, K, k_null, r_true = task["seed"], task["K"], task["k_null"], task["r_true"]
    T, es = 420, EVAL_START
    cfg = config_from_dict(task["v2_cfg"])
    Y, fc, dates, events, truth, null_mask = _gen_mixed_panel(seed, K, k_null, r_true, closed_wd=None, T=T)
    comp = estimate_causal_components(Y)
    fe = front_end(Y, comp, cfg, CalibSpec(35, es))
    out = {"key": task["key"], "cell": task["cell"], "seed": seed, "rep": task["rep"], "arms": {}}
    for nm, lv, res in run_arms(fe, cfg, es):
        sc = _score_mixed(res["alarms"], null_mask, events, truth, es, T, fe["closed"])
        sc["n_boost_gt1"] = res["n_boost_gt1"]
        out["arms"].setdefault(nm, {})[f"{lv:g}"] = sc
    return out


def interp_det_at_fdr(pts: list, target: float):
    """Monotone (in level) linear interpolation of mean det_14 at mean FDR = target along the level grid;
    None when the target lies outside the attained FDR range."""
    f = np.array([p["fdr"] for p in pts])
    d = np.array([p["det_14"] for p in pts])
    order = np.argsort(f)
    f, d = f[order], d[order]
    if target < f[0] - 1e-12 or target > f[-1] + 1e-12:
        return None
    return float(np.interp(target, f, d))


def aggregate(rows: list) -> dict:
    res = {}
    for cell, _ in CELLS:
        sub = sorted([x for x in rows if x["cell"] == cell], key=lambda x: x["rep"])
        if not sub:
            continue
        cd = {"reps": len(sub), "seeds": [x["seed"] for x in sub], "arms": {}}
        for nm in sub[0]["arms"]:
            pts = []
            for lv in sub[0]["arms"][nm]:
                vals = [x["arms"][nm][lv] for x in sub]
                pt = {"level": float(lv)}
                for k in ("fdr", "fdr_open", "fwer_all", "eop", "det_14", "det_14_early7", "n_boost_gt1"):
                    pt[k], pt[k + "_se"] = mean_se([v[k] for v in vals])
                pts.append(pt)
            cd["arms"][nm] = {"label": ARM_LABELS.get(nm, nm), "points": pts}
        # matched-FDR comparison: common targets inside every arm's attained range
        lo = max(min(p["fdr"] for p in a["points"]) for a in cd["arms"].values())
        hi = min(max(p["fdr"] for p in a["points"]) for a in cd["arms"].values())
        targets = [t for t in (0.005, 0.01, 0.015, 0.02, 0.03, 0.04) if lo - 1e-12 <= t <= hi + 1e-12]
        cd["matched_fdr_targets"] = targets
        cd["attained_fdr_common_range"] = [lo, hi]
        cd["det14_at_matched_fdr"] = {nm: {f"{t:g}": interp_det_at_fdr(a["points"], t) for t in targets}
                                      for nm, a in cd["arms"].items()}
        # replicate-paired reset effect at each nominal level (same panels, same level)
        cd["paired_reset_effect"] = {}
        for acc in ("sr", "discount"):
            for boost in (False, True):
                on, off = arm_name(acc, boost, True), arm_name(acc, boost, False)
                eff = {}
                for lv in sub[0]["arms"][on]:
                    eff[lv] = {k: paired_diff([x["arms"][on][lv][k] for x in sub], [x["arms"][off][lv][k] for x in sub],
                                              n_boot=4000)
                               for k in ("det_14", "eop", "fdr")}
                cd["paired_reset_effect"][f"{'SR' if acc == 'sr' else 'Disc'}|{'boost' if boost else 'noboost'}"] = eff
        res[cell] = cd
    return res


def run_mixed(reps: int, workers: int, tag: str) -> dict:
    primary = load_primary_config()
    K = 50
    tasks = []
    for cell, r_true in CELLS:
        for rep in range(reps):
            tasks.append({"key": f"ABL|{cell}|{rep}", "cell": cell, "rep": rep, "seed": factorial_seed(cell, rep),
                          "K": K, "k_null": int(round(K * 0.80)), "r_true": r_true, "v2_cfg": primary.to_dict()})
    jp = RESULTS_DIR / "raw" / f"ablation_reset_boost_{tag}.jsonl"
    jp.parent.mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in read_jsonl(jp) if "key" in r}
    todo = [t for t in tasks if t["key"] not in done]
    # interleave cells so that a truncated run still covers all three cells
    todo.sort(key=lambda t: (t["rep"], t["cell"]))
    print(f"[ablation] mixed tasks={len(tasks)} done={len(done)} todo={len(todo)} workers={workers}", flush=True)
    if todo:
        w = max(1, min(workers, os.cpu_count() or 1, len(todo)))
        with open(jp, "a", encoding="utf-8") as fh:
            if w == 1:
                for t in todo:
                    fh.write(json.dumps(clean(_eval_rep(t))) + "\n")
                    fh.flush()
            else:
                ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
                with ctx.Pool(w, initializer=_init_worker) as pool:
                    for k, row in enumerate(pool.imap_unordered(_eval_rep, todo)):
                        fh.write(json.dumps(clean(row)) + "\n")
                        fh.flush()
                        if (k + 1) % max(1, len(todo) // 20) == 0 or k + 1 == len(todo):
                            print(f"[ablation] mixed {k + 1}/{len(todo)} done", flush=True)
    keys = {t["key"] for t in tasks}
    return aggregate([r for r in read_jsonl(jp) if r.get("key") in keys])


# ----------------------------------------------------------------------------------------------
# RKI
# ----------------------------------------------------------------------------------------------
def run_rki(levels=LEVELS) -> dict:
    from .common import load_rki, weekday_index
    from .empirical import QUIET_L, _panel_setup
    from .factorial_frontier import _summarize_real
    from ..evaluation.surveillance import quiet_cells
    P = load_rki()
    S = _panel_setup(P, False)
    Y = P["Y"]
    ds, de, he = P["dev_start"], P["dev_end"], P["ho_end"]
    prim = load_primary_config()
    comp = estimate_causal_components(Y, scales=S["scales"], is_weekly=False)
    fe = front_end(Y, comp, prim, CalibSpec(ds, de, use_cells=~S["truth_dev"]))
    wd = weekday_index(P["dates"])
    truth_all = S["truth_dev"] | S["truth_ho"]
    quiet = {L: quiet_cells(truth_all, L, de, he) for L in QUIET_L}
    out = {}
    for nm, lv, res in run_arms(fe, prim, prim.start_daily, levels=levels):
        sm = _summarize_real(res["alarms"], S, P, wd, False, quiet, truth_all)
        sm["n_boost_gt1"] = res["n_boost_gt1"]
        out.setdefault(nm, []).append({"level": lv, **sm})
        print(f"[ablation] RKI {nm} level={lv:g}: det14={sm['heldout']['det_14']:.2f} FA/yr={sm['fa_per_year']:.1f}",
              flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--part", choices=["mixed", "rki", "both"], default="both")
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)
    require_clean_tree(args.allow_dirty)
    t0 = time.perf_counter()
    out_path = results_path(f"ablation_reset_boost_{args.tag}" + ("" if args.part == "both" else f"_{args.part}") + ".json")
    payload = {"meta": None, "levels": list(LEVELS), "arms": [arm_name(*a) for a in ARMS], "arm_labels": ARM_LABELS}
    if args.part in ("rki", "both"):
        payload["rki"] = run_rki()
        payload["meta"] = provenance(f"python experiment/code/run_ablation_reset_boost.py --part {args.part} "
                                     f"--reps {args.reps} --workers {args.workers} --tag {args.tag}",
                                     extra={"seed_formula": SEED_FORMULA})
        dump_json(payload, out_path)          # incremental: RKI part persisted before the simulation part
    if args.part in ("mixed", "both"):
        payload["mixed_panels"] = run_mixed(args.reps, args.workers, args.tag)
    payload["meta"] = provenance(f"python experiment/code/run_ablation_reset_boost.py --part {args.part} "
                                 f"--reps {args.reps} --workers {args.workers} --tag {args.tag}",
                                 extra={"seed_formula": SEED_FORMULA,
                                        "denominators": "fdr over all evaluation days; eop/fdr_open over the engine's open days"})
    payload["seconds"] = time.perf_counter() - t0
    dump_json(payload, out_path)
    print(f"Saved {out_path} in {payload['seconds']:.1f}s")
    return 0
