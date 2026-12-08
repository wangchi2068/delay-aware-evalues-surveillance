"""S14 (sharp short waves): where do the false alarms of SB-DEVA-R v2 fall relative to the elevated periods?
Diagnostic only. Run from the repository root:  python experiment/code/diagnose_s14.py
Uses the first 12 E2 seeds of S14 (600000 + 10000 * j + rep, j = index of S14 in STRESS) and writes
experiment/results/s14_diagnostic.json: for every false alarm (alarm in a non-elevated cell, evaluation window) the signed
distance in days to the nearest elevated cell of the same stream (positive = after an elevated period).
"""
import json
import sys

import _single_thread  # noqa: F401  (one BLAS thread; must precede numpy)
from pathlib import Path

import numpy as np

sys.path.insert(0, "experiment/code")
from deva.config import load_primary_config  # noqa: E402
from deva.detectors.sb_deva import CalibSpec, run_sbdeva_config  # noqa: E402
from deva.nuisance.components import estimate_causal_components  # noqa: E402
from deva.simulation.dgp import generate_triangle  # noqa: E402
from deva.simulation.dgp import EVAL_START  # noqa: E402
from deva.simulation.scenarios import STRESS, generator_kwargs  # noqa: E402
from deva.experiments.common import LEGACY_SIM  # noqa: E402

j = list(STRESS).index("S14_sharp_waves")
sc = STRESS["S14_sharp_waves"]
cfgs = {"SB-DEVA-R v2": load_primary_config(), "SB-DEVA-R legacy": LEGACY_SIM}
dist = {k: [] for k in cfgs}
elev_share = []
for rep in range(12):
    rng = np.random.default_rng(600000 + 10000 * j + rep)
    Y, fc, dates, events, truth, tr = generate_triangle(rng, return_truth=True, **generator_kwargs(sc))
    K, T, _ = Y.shape
    comp = estimate_causal_components(Y)
    elev_share.append(float(truth[:, EVAL_START:].mean()))
    for nm, cfg in cfgs.items():
        a = run_sbdeva_config(Y, comp, cfg, CalibSpec(35, EVAL_START))["alarms"]
        for i in range(K):
            el = np.where(truth[i])[0]
            for s in np.where(a[i, EVAL_START:] & ~truth[i, EVAL_START:])[0] + EVAL_START:
                if len(el) == 0:
                    dist[nm].append(None)
                    continue
                d = s - el
                # nearest elevated cell: positive distance = alarm after it
                k = int(np.argmin(np.abs(d)))
                dist[nm].append(int(d[k]))
out = {"reps": 12, "mean_share_elevated_cells": float(np.mean(elev_share))}
for nm, ds in dist.items():
    v = np.array([x for x in ds if x is not None])
    out[nm] = {"false_alarms": len(ds), "share_within_14d_after_elevated": float(np.mean((v > 0) & (v <= 14))) if len(v) else None,
               "share_within_7d_before_elevated": float(np.mean((v < 0) & (v >= -7))) if len(v) else None,
               "share_far_from_elevated(>14d)": float(np.mean(np.abs(v) > 14)) if len(v) else None,
               "median_signed_distance": float(np.median(v)) if len(v) else None}
Path("experiment/results/s14_diagnostic.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=1))
