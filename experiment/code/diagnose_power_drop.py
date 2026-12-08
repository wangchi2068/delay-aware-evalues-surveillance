"""Why does SB-DEVA-R v2 lose more 14-day detection from development to held-out than the v1
configuration? Diagnostic only (no setting is changed). Run from the repository root after E4:
    python experiment/code/diagnose_power_drop.py
Writes experiment/results/power_drop_diagnostic.json.
Compares, on elevated cells of the first 14 days after each onset (dev and held-out): the shape r used by the v2
e-value (r_hat_1, floored at 1.5), the shape of the v1 kernel (0.65/0.35 combination), the predicted
mean and the observed arrival sum, and the v2 step e-values by r_hat_1 bin.
"""
import json
import sys

import _single_thread  # noqa: F401  (one BLAS thread; must precede numpy)
from pathlib import Path

import numpy as np

sys.path.insert(0, "experiment/code")
from deva.experiments.common import load_rki  # noqa: E402
from deva.nuisance.components import estimate_causal_components  # noqa: E402
from deva.predictive import legacy_moments  # noqa: E402

R = load_rki()
z = np.load("experiment/results/empirical_rki_arrays_v2.npz")
rk = json.load(open("experiment/results/empirical_rki_v2.json"))
Y = R["Y"]
comp = estimate_causal_components(Y)
leg = legacy_moments(Y, comp, 7)
ds, de, he = R["dev_start"], R["dev_end"], R["ho_end"]
r1 = z["r1"]
e2 = z["v2_e_step"]
mu2, dx2 = z["v2_mu_dx"], z["v2_dx"]
out = {}
for split, (lo, hi), truth in (("dev", (ds, de), z["truth_dev"]), ("heldout", (de, he), z["truth_ho"])):
    ev = np.zeros_like(truth)
    # first 14 days of each elevated run (onset neighbourhood) inside the split
    K, T = truth.shape
    for i in range(K):
        t = lo
        while t < hi:
            if truth[i, t] and (t == 0 or not truth[i, t - 1]):
                ev[i, t:min(t + 14, hi)] = True
            t += 1
    sel = ev.astype(bool)
    sel[:, :lo] = False
    sel[:, hi:] = False
    sel[:, z["v2_closed"]] = False          # open reporting days only (closed days carry no evidence)
    r_leg = leg["r"][sel]
    rr = r1[sel]
    o = {"n_cells": int(sel.sum()),
         "median_r1_v2": float(np.median(rr)), "share_r1_at_lower_clip": float(np.mean(rr <= 2.0 + 1e-12)),
         "median_r_legacy_kernel": float(np.median(r_leg)),
         "median_ratio_legacy_over_v2_shape": float(np.median(r_leg / np.maximum(rr, 1.5))),
         "median_obs_over_pred_v2": float(np.median(dx2[sel] / np.maximum(mu2[sel], 1e-9))),
         "median_obs_over_pred_legacy": float(np.median(leg["dx"][sel] / np.maximum(leg["mu"][sel], 1e-9))),
         "mean_dx": float(dx2[sel].mean()),
         "mean_pred_v2": float(mu2[sel].mean()),
         "share_v2_e_above_1": float(np.mean(e2[sel] > 1.0)),
         "share_cells_alarm_v2": float(np.mean(z["alarms__SB-DEVA-R v2"][sel])),
         "share_cells_alarm_legacy": float(np.mean(z["alarms__SB-DEVA-R legacy"][sel])),
         "median_log10_e_v2": float(np.median(np.log10(np.maximum(e2[sel], 1e-300))))}
    bins = [(1.5, 2.0001), (2.0001, 5), (5, 20), (20, 251)]
    o["v2_e_by_r1_bin"] = {f"{a:g}-{b:g}": {"cells": int(((rr >= a) & (rr < b)).sum()),
                                            "median_log10_e": float(np.median(np.log10(np.maximum(e2[sel][(rr >= a) & (rr < b)], 1e-300))))
                                            if ((rr >= a) & (rr < b)).any() else None} for a, b in bins}
    out[split] = o
out["det14"] = {m: {"dev": rk["methods"][m]["dev"]["det_14"], "heldout": rk["methods"][m]["heldout"]["det_14"]}
                for m in ("SB-DEVA-R v2", "SB-DEVA-R legacy", "B7_prov_bh", "v2 (lag-only delay)", "v2 (legacy band)",
                          "v2 (C_max=5000)", "v2 (no closed-day skip)")}
Path("experiment/results/power_drop_diagnostic.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=1))
