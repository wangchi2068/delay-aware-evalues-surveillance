"""Mixed null/non-null panels (DGP-fixed H0) & calendar-aware restarted e-d-BH (Review B M3, M4, C9)."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from ..baselines.classical import (
    compute_b4_agg_pvalues, compute_b4_pvalues, compute_b5_nbexc_pvalues,
    run_b4_farrington, run_b5_nbexc, run_b7_provisional_bh,
)
from ..baselines.nowcast import compute_b8_pvalues, run_b8_bayes_nowcast
from ..config import config_from_dict, load_primary_config, weekly_variant
from ..detectors.online import e_lond, restarted_ed_bh, sr_e_detector
from ..detectors.sb_deva import CalibSpec, run_sbdeva_config
from ..evaluation.metrics import evaluate_detector
from ..evaluation.surveillance import false_alarm_episodes, false_alarm_rate_per_year
from ..nuisance.components import estimate_causal_components
from ..paths import RESULTS_DIR, results_path
from ..simulation.dgp import EVAL_START, generate_triangle
from ..simulation.runner import calibrate_classical
from ..simulation.scenarios import SCENARIOS
from ..utils.jsonio import clean, dump_json
from ..utils.parallel import _init_worker, read_jsonl
from ..evaluation.revision_stats import det_window, mean_se, paired_diff
from ..utils.provenance import provenance, require_clean_tree
from .seeds import SEED_FORMULA, cell_name, mixed_seed
from .common import LEGACY_SIM, load_influenza, load_rki, weekday_index
from .empirical import _panel_setup


def _generate_mixed_panel(seed: int, K: int, k_null: int, r_true: float, T: int = 420):
    """DGP-fixed mixed panel: first k_null streams strictly wave-free (H0), remaining K-k_null have 4 waves."""
    rng_null = np.random.default_rng(seed)
    Y0, fc0, dates, _, _ = generate_triangle(rng_null, K=K, T=T, D=41, r_true=r_true, n_waves=0, delay_kind="ref")
    rng_alt = np.random.default_rng(seed + 500000)
    Y1, fc1, _, ev1, tru1 = generate_triangle(rng_alt, K=K, T=T, D=41, r_true=r_true, n_waves=4, delay_kind="ref")
    Y = Y0.copy()
    fc = fc0.copy()
    Y[k_null:] = Y1[k_null:]
    fc[k_null:] = fc1[k_null:]
    truth = np.zeros((K, T), dtype=bool)
    truth[k_null:] = tru1[k_null:]
    events = [ev for ev in ev1 if ev["state_idx"] >= k_null]
    null_mask = np.zeros(K, dtype=bool)
    null_mask[:k_null] = True
    return Y, fc, dates, events, truth, null_mask


def _eval_mixed_rep(task: dict) -> dict:
    seed = task["seed"]
    K = task["K"]
    k_null = task["k_null"]
    r_true = task["r_true"]
    T = 420
    es = EVAL_START
    onset_end = T - 25
    th = task["thresholds"]
    v2_cfg = config_from_dict(task["v2_cfg"])
    leg_cfg = config_from_dict(task["leg_cfg"])

    Y, fc, dates, events, truth, null_mask = _generate_mixed_panel(seed, K, k_null, r_true, T=T)
    comp = estimate_causal_components(Y)

    out_v2 = run_sbdeva_config(Y, comp, v2_cfg, CalibSpec(35, es))
    out_leg = run_sbdeva_config(Y, comp, leg_cfg, CalibSpec(35, es))
    e_v2, skip = out_v2["e_step"], out_v2["closed"]

    alarms = {
        "SB-DEVA-R v2": out_v2["alarms"],
        "SB-DEVA-R legacy": out_leg["alarms"],
        "e-d-BH (beta=0.002)": restarted_ed_bh(e_v2, beta=0.002, start_idx=es, skip=skip)["alarms"],
        "e-d-BH (beta=0.005)": restarted_ed_bh(e_v2, beta=0.005, start_idx=es, skip=skip)["alarms"],
        "e-d-BH (beta=0.01)": restarted_ed_bh(e_v2, beta=0.01, start_idx=es, skip=skip)["alarms"],
        "e-d-BH (beta=0.02)": restarted_ed_bh(e_v2, beta=0.02, start_idx=es, skip=skip)["alarms"],
        "SR-e-detector": sr_e_detector(e_v2, threshold=2.0 * K * 20.0, start_idx=es, skip=skip)["alarms"],
        "B4_farrington": run_b4_farrington(compute_b4_pvalues(Y, comp), alpha=th["b4_alpha"])["alarms"],
        "B4_Agg": run_b4_farrington(compute_b4_agg_pvalues(Y, comp, w_agg=7), alpha=th["b4_agg_alpha"])["alarms"],
        "B5_nbexc": run_b5_nbexc(compute_b5_nbexc_pvalues(Y, comp), thresh=th["b5_thr"])["alarms"],
        "B7_prov_bh": run_b7_provisional_bh(Y, comp, alpha=0.05)["alarms"],
        "B8_bayes_nowcast": run_b8_bayes_nowcast(compute_b8_pvalues(Y, comp)["pvals"], alpha=th["b8_alpha"])["alarms"],
    }

    res = {"key": task["key"], "cell": task["cell"], "seed": seed, "rep": task.get("rep"), "methods": {}}
    n_open = int((~skip[es:T]).sum()) if skip is not None else (T - es)
    for nm, alm in alarms.items():
        aw = alm[:, es:T]
        # DGP-fixed null FDR: false discoveries are rejections strictly inside null_mask (first k_null streams!)
        fa_null = aw[null_mask].sum(axis=0)
        tot_rej = aw.sum(axis=0)
        per_day_fdr_dgp = float(np.mean(np.where(tot_rej > 0, fa_null / np.maximum(tot_rej, 1), 0.0)))
        null_fwer = float((fa_null > 0).mean())
        eop_open = float(fa_null.sum() / max(n_open, 1))
        fa_yr = float(fa_null.sum() * (365.25 / (T - es)))
        ev = evaluate_detector(alm, events, truth, es, T, onset_start=es, onset_end=onset_end, horizons=(14,), n_boot=0)
        res["methods"][nm] = {
            "per_day_fdr_dgp": per_day_fdr_dgp,
            "null_fwer": null_fwer,
            "eop_open": eop_open,
            "fa_null_per_year": fa_yr,
            "det_14": ev["det_14"],
            "det_14_early7": det_window(alm, events, es, onset_end, lo=-7, hi=14, win_start=es),
        }
    return res


def _run_tasks_xplat(fn, tasks: list, jsonl_path, workers: int) -> list:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in read_jsonl(jsonl_path) if "key" in r}
    todo = [t for t in tasks if t["key"] not in done]
    print(f"[mixed_panel] {len(tasks)} tasks, {len(done)} done, {len(todo)} to run, workers={workers}", flush=True)
    if todo:
        w = max(1, min(workers, os.cpu_count() or 1, len(todo)))
        with open(jsonl_path, "a", encoding="utf-8") as fh:
            if w == 1:
                for k, t in enumerate(todo):
                    row = fn(t)
                    fh.write(json.dumps(clean(row)) + "\n")
                    fh.flush()
            else:
                ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
                with ctx.Pool(w, initializer=_init_worker) as pool:
                    for k, row in enumerate(pool.imap_unordered(fn, todo)):
                        fh.write(json.dumps(clean(row)) + "\n")
                        fh.flush()
                        if (k + 1) % max(1, len(todo) // 18) == 0 or k + 1 == len(todo):
                            print(f"[mixed_panel] {k + 1}/{len(todo)} done", flush=True)
    keys = {t["key"] for t in tasks}
    return [r for r in read_jsonl(jsonl_path) if r.get("key") in keys]


def run_mixed_grid(reps: int, workers: int, tag: str = "v3") -> dict:
    primary = load_primary_config()
    ng_p = RESULTS_DIR / "null_grid_audit_v2.json"
    if ng_p.exists():
        th = json.loads(ng_p.read_text(encoding="utf-8")).get("thresholds_S2_calibrated")
    else:
        th = None
    if not th:
        th = calibrate_classical(SCENARIOS["S2"], workers=1)
    K = 50
    cells = [(r, frac) for r in (2.0, 5.0, 20.0) for frac in (0.50, 0.80, 0.95)]
    tasks = []
    for r_true, frac in cells:
        k_null = int(round(K * frac))
        cname = cell_name(r_true, frac)
        for rep in range(reps):
            tasks.append({
                "key": f"MIX|{cname}|{rep}",
                "cell": cname,
                "rep": rep,
                # r3, P2-3: shared main-comparison block (K0/K=0.80 cells = the factorial-frontier panels);
                # pre-r3 seed was 30000 + rep + 1000 round(100 K0/K), independent of the frontier table.
                "seed": mixed_seed(r_true, frac, rep),
                "K": K,
                "k_null": k_null,
                "r_true": r_true,
                "thresholds": th,
                "v2_cfg": primary.to_dict(),
                "leg_cfg": LEGACY_SIM.to_dict(),
            })
    raw_rows = _run_tasks_xplat(_eval_mixed_rep, tasks, results_path("raw") / f"mixed_panel_edbh_{tag}.jsonl", workers=workers)
    out = {}
    for r_true, frac in cells:
        k_null = int(round(K * frac))
        cname = f"r{int(r_true)}_k0_{int(round(frac*100))}"
        sub = sorted([x for x in raw_rows if x["cell"] == cname], key=lambda x: int(x["key"].rsplit("|", 1)[1]))
        methods = list(sub[0]["methods"].keys()) if sub else []
        agg = {}
        for m in methods:
            vals = [x["methods"][m] for x in sub]
            agg[m] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
            agg[m]["per_day_fdr_se"] = mean_se([v["per_day_fdr_dgp"] for v in vals])[1]
            agg[m]["det_14_se"] = mean_se([v["det_14"] for v in vals])[1]          # r3, S-10
            agg[m]["eop_open_se"] = mean_se([v["eop_open"] for v in vals])[1]
        paired = {}
        if sub and "e-d-BH (beta=0.01)" in methods:
            a_vals = [x["methods"]["e-d-BH (beta=0.01)"]["det_14"] for x in sub]
            for m in ("SB-DEVA-R v2", "SR-e-detector", "e-d-BH (beta=0.005)", "B4_Agg", "B8_bayes_nowcast"):
                if m in methods:
                    paired[m] = paired_diff(a_vals, [x["methods"][m]["det_14"] for x in sub])
        out[cname] = {
            "K": K, "k_null": k_null, "k0_frac": frac, "r_true": r_true,
            "alpha_k0_over_K": 0.05 * frac,
            "reps": len(sub),
            "seeds": [int(x["seed"]) for x in sub if "seed" in x],
            "methods": agg,
            "paired_det14_edbh001_minus": paired,
        }
    return out


def eval_edbh_on_real_panels(primary) -> dict:
    """Evaluate calendar-aware restarted e-d-BH alongside v2, SR-e-detector, e-LOND on RKI & Influenza."""
    out = {}
    for pname, P, weekly in [("RKI", load_rki(), False), ("Influenza", load_influenza(), True)]:
        S = _panel_setup(P, weekly)
        Y, K, T = P["Y"], S["K"], S["T"]
        ds, de, he, oe = P["dev_start"], P["dev_end"], P["ho_end"], P["onset_end"]
        comp = estimate_causal_components(Y, scales=S["scales"], is_weekly=weekly)
        calib = CalibSpec(ds, de, use_cells=~S["truth_dev"])
        cfg = weekly_variant(primary) if weekly else primary
        v2 = run_sbdeva_config(Y, comp, cfg, calib, is_weekly=weekly)
        e_v2, skip = v2["e_step"], v2["closed"]
        start = 6 if weekly else 35
        n_open_ho = int((~skip[de:he]).sum()) if skip is not None else (he - de)
        arl = 52.0 if weekly else 20.0

        cands = {
            "SB-DEVA-R v2": v2["alarms"],
            "SR-e-detector": sr_e_detector(e_v2, threshold=2.0 * K * arl, start_idx=start, skip=skip)["alarms"],
            # r3, S-15: closed days are not hypotheses (previously e = 1 placeholders that consumed alpha-wealth)
            "e-LOND": e_lond(e_v2, alpha=0.05, start_idx=start, skip=skip),
            "e-LOND (closed days as e=1, pre-r3)": e_lond(np.where(skip[None, :], 1.0, e_v2), alpha=0.05,
                                                          start_idx=start),
        }
        for beta in (0.001, 0.002, 0.005, 0.01, 0.02):
            cands[f"e-d-BH (beta={beta})"] = restarted_ed_bh(e_v2, beta=beta, start_idx=start, skip=skip)["alarms"]

        panel_res = {}
        for nm, alm in cands.items():
            ev = evaluate_detector(alm, S["ev_ho"], S["truth_ho"], de, he, onset_start=de, onset_end=oe,
                                   horizons=S["horizons"], max_horizon=S["max_h"], n_boot=0)
            fyr = false_alarm_rate_per_year(alm, S["truth_ho"], de, he, days_per_year=S["days_per_year"])
            ep = false_alarm_episodes(alm, S["truth_ho"], de, he, days_per_year=S["days_per_year"], merge_gap=1 if weekly else 2)
            h_key = f"det_{S['primary_h']}"
            panel_res[nm] = {
                "det": ev[h_key],
                "fdp": ev["fdp"],
                "far": ev["far_outside"],
                "false_alarms": ev["false_alarms"],
                "total_alarms": ev["total_alarms"],
                "fa_per_year": fyr["per_panel_year"],
                "episodes_per_year": ep["false_episodes_per_panel_year"],
                "eop_per_open_step": float(ev["false_alarms"] / max(n_open_ho, 1)),
                "km_delay": ev["km_median_delay"],
            }
        out[pname] = panel_res
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="v3", help="version tag of the output JSON and raw JSONL (r3: v3)")
    ap.add_argument("--allow-dirty", action="store_true", help="permit a run from an uncommitted code tree")
    args = ap.parse_args(argv)
    require_clean_tree(args.allow_dirty)
    t0 = time.perf_counter()

    primary = load_primary_config()
    mixed = run_mixed_grid(reps=args.reps, workers=args.workers, tag=args.tag)
    print("=== Mixed null/non-null panel (K=50) summary ===")
    for cname, cd in mixed.items():
        m = cd["methods"]
        print(f"{cname} (target<= {cd['alpha_k0_over_K']*100:.2f}%): "
              f"v2 FDR={m['SB-DEVA-R v2']['per_day_fdr_dgp']*100:.2f}% (det={m['SB-DEVA-R v2']['det_14']:.2f}), "
              f"edBH(0.005)={m['e-d-BH (beta=0.005)']['per_day_fdr_dgp']*100:.2f}% (det={m['e-d-BH (beta=0.005)']['det_14']:.2f}), "
              f"B4={m['B4_farrington']['per_day_fdr_dgp']*100:.2f}%, B8={m['B8_bayes_nowcast']['per_day_fdr_dgp']*100:.2f}%")

    real_edbh = eval_edbh_on_real_panels(primary)
    print("\n=== Calendar-aware restarted e-d-BH on held-out RKI & Influenza ===")
    for pname, pres in real_edbh.items():
        print(f"Panel: {pname}")
        for nm, st in pres.items():
            print(f"  {nm:22s}: det={st['det']:.3f}, FDP={st['fdp']*100:4.1f}%, FAR={st['far']*100:5.2f}%, FA/yr={st['fa_per_year']:5.1f}, Ep/yr={st['episodes_per_year']:4.1f}")

    payload = {
        "meta": provenance(f"python experiment/code/run_mixed_panel_edbh.py --reps {args.reps} --workers {args.workers} --tag {args.tag}",
                           extra={"seed_formula": SEED_FORMULA,
                                  "seed_note": ("r3: K0/K=0.80 cells reuse the factorial-frontier panels (same seeds), so "
                                                "this table and the matched-FDR frontier are computed on identical draws")}),
        "mixed_panel": mixed,
        "real_panels_edbh": real_edbh,
        "seconds": time.perf_counter() - t0,
    }
    out = args.out or results_path(f"mixed_panel_edbh_{args.tag}.json")
    dump_json(payload, out)
    print(f"\nSaved {out} in {payload['seconds']:.1f}s")
    return 0
