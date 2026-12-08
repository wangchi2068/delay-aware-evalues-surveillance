"""Independent dense-grid check of the boost constraint for the locked SB-DEVA-R v2 (review Minor 4, Gate 4 G4).

The bisection in deva.boost stops at a boost whose own constraint value is at most A (1 - 1e-8), so its reported
violations are <= -1e-8 by construction. This script re-evaluates sup_phi E_phi[T(b A e)] for boosted cells with
deva.boost.boost_violation: 401 band points, a summation range up to the 1 - 1e-14 quantile and the residual mass
bounded by K / alpha. A value <= 0 means the constraint holds.

  RKI:        the final v2 run over the whole panel (band calibrated on the development split), 1,000 random cells
              with an active boost (seed 0).
  Null grid:  the first ``--reps`` E1 replicates (seeds 1000 + rep, as in null_grid_audit_v2.json) of every cell
              K in {16, 50} x r in {1, 2, 5, 10, 20}, 100 random boosted cells per replicate.

Run from the repository root:  python experiment/code/diagnose_boost_dense.py [--reps 5] [--workers 4]
Writes experiment/results/boost_dense_check.json.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import _single_thread  # noqa: F401  (one BLAS thread; must precede numpy)

import numpy as np

sys.path.insert(0, "experiment/code")
from deva.config import load_primary_config  # noqa: E402
from deva.detectors.sb_deva import CalibSpec, dense_violation_sample, run_sbdeva_config  # noqa: E402
from deva.experiments.common import load_rki  # noqa: E402
from deva.experiments.empirical import _panel_setup  # noqa: E402
from deva.nuisance.components import estimate_causal_components  # noqa: E402
from deva.paths import results_path  # noqa: E402
from deva.simulation.dgp import EVAL_START, generate_triangle  # noqa: E402
from deva.simulation.scenarios import SCENARIOS, generator_kwargs  # noqa: E402
from deva.utils.jsonio import dump_json  # noqa: E402
from deva.utils.provenance import provenance  # noqa: E402


def _null_task(args):
    K, r, rep, n_cells = args
    cfg = load_primary_config()
    sc = dict(SCENARIOS["S1"], K=K, r=r)
    Y = generate_triangle(np.random.default_rng(1000 + rep), return_truth=True, **generator_kwargs(sc))[0]
    comp = estimate_causal_components(Y)
    out = run_sbdeva_config(Y, comp, cfg, CalibSpec(35, EVAL_START))
    d = dense_violation_sample(out, K, cfg.alpha, n_cells=n_cells, seed=rep)
    return {"cell": f"K{K}_r{int(r)}", "rep": rep, "n": d["n"], "max_rel_violation": d["max_rel_violation"],
            "bisection_max_rel_violation": out["boost_violation"]["max_rel_violation"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rki-cells", type=int, default=1000)
    ap.add_argument("--null-cells", type=int, default=100)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    cfg = load_primary_config()

    P = load_rki()
    S = _panel_setup(P, False)
    comp = estimate_causal_components(P["Y"], scales=S["scales"])
    out = run_sbdeva_config(P["Y"], comp, cfg, CalibSpec(P["dev_start"], P["dev_end"], use_cells=~S["truth_dev"]))
    rki = dense_violation_sample(out, P["Y"].shape[0], cfg.alpha, n_cells=a.rki_cells, seed=0)
    rki["bisection_max_rel_violation"] = out["boost_violation"]["max_rel_violation"]
    rki["n_boosted_cells"] = out["boost_violation"]["n_cells"]
    print(f"RKI: dense max {rki['max_rel_violation']:.3e} over {rki['n']} cells "
          f"(bisection max {rki['bisection_max_rel_violation']:.3e})", flush=True)

    tasks = [(K, r, rep, a.null_cells) for K in (16, 50) for r in (1.0, 2.0, 5.0, 10.0, 20.0) for rep in range(a.reps)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(_null_task, tasks))
    cells = {}
    for row in rows:
        c = cells.setdefault(row["cell"], {"reps": 0, "n_checked": 0, "max_rel_violation": -np.inf})
        c["reps"] += 1
        c["n_checked"] += row["n"]
        if row["max_rel_violation"] is not None:
            c["max_rel_violation"] = max(c["max_rel_violation"], row["max_rel_violation"])
    overall = max(c["max_rel_violation"] for c in cells.values())
    print(f"null grid: dense max {overall:.3e} over {sum(c['n_checked'] for c in cells.values())} cells", flush=True)
    res = {"meta": provenance(" ".join(["python", "experiment/code/diagnose_boost_dense.py", *(argv or sys.argv[1:])])),
           "method": "deva.boost.boost_violation: 401 band points, summation to the 1 - 1e-14 quantile, residual mass "
                     "bounded by K / alpha; value <= 0 means the boost constraint holds",
           "rki": rki, "null_grid": {"cells": cells, "max_rel_violation": overall, "reps_per_cell": a.reps,
                                     "cells_per_replicate": a.null_cells, "rows": rows},
           "seconds": time.perf_counter() - t0}
    dump_json(res, results_path("boost_dense_check.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
