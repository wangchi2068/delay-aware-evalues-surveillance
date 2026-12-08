#!/usr/bin/env python
"""Single-component oracle decomposition of the wave-free global-null FWER.

The shipped `null_grid_audit.py` has an ``oracle_pi`` mode that replaces pi-hat by its true
value *and* zeroes the ambiguity band at the same time, so it does not isolate pi-hat. This
script replaces exactly one nuisance at a time and keeps the causally estimated band
everywhere (except in the ``all_true`` cell, where both the nuisance and the band are exact).

Output: experiment/results/null_grid_decomposition.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
ROOT = HERE.parent

import null_grid_audit as A  # noqa: E402
from repair.deva_repair import run_sb_deva_variant  # noqa: E402
from deva_core import (  # noqa: E402
    calibrate_ambiguity_band,
    estimate_causal_components,
    run_sb_deva,
)

K, T, EVAL = 16, 420, 110
SEEDS = list(range(41000, 41006))
RS = (20.0, 5.0, 2.0)


def fwer(Y: np.ndarray, comp: dict, band) -> float:
    out = run_sb_deva(Y, comp, band=band, robust=True, boosted=True, alpha=0.05,
                      lambdas=(0.0, 0.70, 0.88), d_inc=7)
    return float(out["alarms"][:, EVAL:].any(axis=0).mean())


def main() -> None:
    out = {
        "meta": {
            "description": "One nuisance replaced by its true value at a time; the ambiguity "
                           "band stays at its causally estimated value except in the all_true "
                           "cell. This supersedes the oracle_pi mode of null_grid_audit.py, "
                           "which also zeroed the band.",
            "seeds": SEEDS,
            "K": K, "T": T, "alpha": 0.05, "d_inc": 7, "eval_start": EVAL,
        },
        "cells": {},
    }
    for r_true in RS:
        acc = {k: [] for k in ("all_estimated", "mu0_true", "pi_true", "pi_true_unmatched_band", "r_true",
                               "mu0_r_true", "r_dx_r1", "all_true")}
        for seed in SEEDS:
            Y, base_mu, pi_true = A.generate_triangle_with_truth(seed, K=K, T=T, D=41, r_true=r_true)
            comp = estimate_causal_components(Y, scales=(1, 3, 7, 14), baseline_mode="deva_unbiased")
            band = calibrate_ambiguity_band(Y, comp["pi_hat"], dev_end_idx=EVAL,
                                            d_mature=35, min_pooled_obs=100.0)
            r_true_scales = {w: np.full((K, T), r_true, dtype=np.float64) for w in (1, 3, 7, 14)}

            acc["all_estimated"].append(fwer(Y, comp, band))

            c = {k: v for k, v in comp.items()}
            c["mu0"] = base_mu.copy()
            acc["mu0_true"].append(fwer(Y, c, band))

            # replacing pi-hat by the truth must also recalibrate the ambiguity band on the
            # truth; otherwise the band is a quantile of an error distribution that no longer
            # applies, and the comparison is confounded
            c = {k: v for k, v in comp.items()}
            c["pi_hat"] = pi_true.copy()
            acc["pi_true_unmatched_band"].append(fwer(Y, c, band))
            band_pi = calibrate_ambiguity_band(Y, pi_true, dev_end_idx=EVAL,
                                               d_mature=35, min_pooled_obs=100.0)
            acc["pi_true"].append(fwer(Y, c, band_pi))

            c = {k: v for k, v in comp.items()}
            c["r_scales"] = r_true_scales
            acc["r_true"].append(fwer(Y, c, band))

            c = {k: v for k, v in comp.items()}
            c["mu0"] = base_mu.copy()
            c["r_scales"] = r_true_scales
            acc["mu0_r_true"].append(fwer(Y, c, band))

            out_r1 = run_sb_deva_variant(Y, comp, band=band, robust=True, boosted=True,
                                         alpha=0.05, lambdas=(0.0, 0.70, 0.88), d_inc=7,
                                         r_dx_mode="shared")
            acc["r_dx_r1"].append(float(out_r1["alarms"][:, EVAL:].any(axis=0).mean()))

            c = {k: v for k, v in comp.items()}
            c["mu0"] = base_mu.copy()
            c["pi_hat"] = pi_true.copy()
            c["r_scales"] = r_true_scales
            acc["all_true"].append(fwer(Y, c, (np.zeros(41), np.zeros(41))))

        out["cells"][str(r_true)] = {
            k: {"mean": float(np.mean(v)),
                "se": float(np.std(v, ddof=1) / np.sqrt(len(v)))}
            for k, v in acc.items()
        }
        print(r_true, {k: round(float(np.mean(v)) * 100, 2) for k, v in acc.items()}, flush=True)

    dst = ROOT / "results" / "null_grid_decomposition.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
