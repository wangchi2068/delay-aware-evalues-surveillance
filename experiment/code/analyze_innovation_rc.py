#!/usr/bin/env python
"""Analysis of the pre-registered RC-e-d-BH evaluation (revision r3, issues S-03/S-04/P3-6/P3-7).

One run reads the stage result files written by ``experiment/code/run_innovation_rc.py``
(``experiment/results/innovation_rc_v1_{tune,test,secondary,audit,real}.json``, each with provenance meta and the
per-replicate rows) and writes, in the same run:

* ``experiment/results/innovation_rc_v1_summary.json`` (summary, ``estimates`` array, hypothesis verdicts, provenance)
* ``paper/tables/innovation/*.tex`` (+ manifest; the entries are merged into ``paper/tables/manifest.json``)
* ``paper/figures/innovation/*.{pdf,png}`` (+ manifest)

Statistical rules follow the pre-registration protocol (sec. 6) with the refinements fixed before the test block
was run: one-sided 95% cluster-bootstrap upper bound for H-A, bootstrap p = (#{d* <= 0} + 1) / (B + 1), Holm over
{H-B, H-C} x 3 cells.

Usage (repository root):  python experiment/code/analyze_innovation_rc.py
When the repository sits inside the revision workspace (``<work>/repo``), the analysis JSON, CSV tables and figure
copies are mirrored to ``<work>/experiment/{analysis,tables,figures}`` and the SHA-256 of the pre-registration
protocol ``<work>/audit/innovation_prereg.md`` is recorded; otherwise they are written under
``experiment/analysis/innovation/``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
WORK = REPO.parent if (REPO.parent / "audit" / "innovation_prereg.md").is_file() else None
RES = REPO / "experiment" / "results"
GEN = "experiment/code/analyze_innovation_rc.py"
sys.path.insert(0, str(REPO / "experiment" / "code"))

from deva.ebh import holm_bonferroni  # noqa: E402
from deva.evaluation.revision_stats import paired_block_ratio_ci, poisson_ratio_ci  # noqa: E402
from deva.reporting import style  # noqa: E402
from deva.reporting.latex import TableSet, embedded_fonts, refresh_top_manifest  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

TAG = "v1"
B = 10000
SEED = 20261208
TARGET = 0.04
_OUT = (WORK / "experiment") if WORK else (REPO / "experiment" / "analysis" / "innovation")
OUT_AN, OUT_TAB, OUT_FIG = _OUT / "analysis", _OUT / "tables", _OUT / "figures"
REPO_TAB = REPO / "paper" / "tables" / "innovation"
REPO_FIG = REPO / "paper" / "figures" / "innovation"
import os  # noqa: E402
if os.environ.get("INNOV_MOCK_DIR"):           # dry run on mock stage files: every output goes to the mock dir
    RES = Path(os.environ["INNOV_MOCK_DIR"])
    OUT_AN, OUT_TAB, OUT_FIG, REPO_TAB, REPO_FIG = (RES / "out" / x for x in ("analysis", "tables", "figures", "rtab", "rfig"))
MAIN = ("r2_k0_80", "r5_k0_80", "r20_k0_80")
R_OF = {"r2_k0_80": 2, "r5_k0_80": 5, "r20_k0_80": 20}
RC, SB, ED01, SR20, DC = "RC-e-d-BH", "SB-DEVA-R (alpha=0.05)", "e-d-BH (beta=0.01)", "SR (ARL=20)", "DC-e-d-BH"
ARMS_MAIN = (RC, DC, ED01, SB, SR20, "e-d-BH (beta*)", "SB-DEVA-R (alpha*)", "SR (ARL*)",
             "B4_cal (cal*)", "B5_cal (cal*)", "B8_cal (cal*)")
ARM_TEX = {RC: r"RC-e-d-BH ($\beta=\alpha=0.05$, no tuning)", DC: r"DC-e-d-BH ($\beta=0.05$, $B=5$/yr)",
           ED01: r"e-d-BH ($\beta=0.01$, paper default)", SB: r"SB-DEVA-R ($\alpha=0.05$, locked)",
           SR20: r"SR e-detector (ARL $=20$)", "e-d-BH (beta*)": r"e-d-BH ($\beta^\ast$, cross-fitted)",
           "SB-DEVA-R (alpha*)": r"SB-DEVA-R ($\alpha^\ast$, cross-fitted)", "SR (ARL*)": r"SR (ARL$^\ast$, cross-fitted)",
           "B4_cal (cal*)": r"B4 Cal ON (cross-fitted)", "B5_cal (cal*)": r"B5 Cal ON (cross-fitted)",
           "B8_cal (cal*)": r"B8 Cal ON (cross-fitted)"}
CAL_TEX = {"SB": r"SB-DEVA-R $\alpha^\ast$", "edbh": r"e-d-BH $\beta^\ast$", "SR": r"SR e-detector ARL$^\ast$",
           "B4_cal": "B4 (Cal ON) threshold", "B5_cal": "B5 (Cal ON) threshold", "B8_cal": "B8 (Cal ON) threshold"}
C_RC, C_ED, C_SB, C_SR = "#1B7837", "#7FBF7B", "#2F5D9A", "#5E9C9F"


# ----------------------------------------------------------------------------------------------
def load(stage):
    p = RES / f"innovation_rc_{TAG}_{stage}.json"
    return json.loads(p.read_text(encoding="utf-8")), p


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def boot_mean(x, n_boot=B, seed=SEED):
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    return x[idx].mean(axis=1)


def mean_se(x):
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else float("nan")


def paired(a, b, label, cell, metric="det_14"):
    d = np.asarray(a, float) - np.asarray(b, float)
    bs = boot_mean(d)
    m, se = mean_se(d)
    p = float((np.sum(bs <= 0) + 1) / (B + 1))
    try:
        w = stats.wilcoxon(d, alternative="greater", zero_method="wilcox")
        wp = float(w.pvalue)
    except ValueError:
        wp = None
    return {"contrast": label, "cell": cell, "metric": metric, "estimate": m, "se": se,
            "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            "p_one_sided": p, "wilcoxon_p_one_sided": wp, "n": int(d.size),
            "n_pos": int(np.sum(d > 0)), "n_neg": int(np.sum(d < 0)), "n_zero": int(np.sum(d == 0))}


def wave_clusters(onsets, gap):
    order = np.argsort(onsets)
    cl = np.zeros(len(onsets), dtype=int)
    c, prev = 0, None
    for j in order:
        if prev is not None and onsets[j] - prev > gap:
            c += 1
        cl[j] = c
        prev = onsets[j]
    return cl


def cluster_boot_diff(a, b, clusters, n_boot=B, seed=SEED):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ids = np.unique(clusters)
    sa = np.array([a[clusters == k].sum() for k in ids])
    sb = np.array([b[clusters == k].sum() for k in ids])
    n = np.array([np.sum(clusters == k) for k in ids], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, ids.size, size=(n_boot, ids.size))
    diff = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    return [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))], int(ids.size)


# ----------------------------------------------------------------------------------------------
def main() -> int:
    for d in (OUT_AN, OUT_TAB, OUT_FIG, REPO_TAB, REPO_FIG):
        d.mkdir(parents=True, exist_ok=True)
    tune, p_tune = load("tune")
    test, p_test = load("test")
    sec, p_sec = load("secondary")
    aud, p_aud = load("audit")
    real, p_real = load("real")
    cal = tune["calibration"]
    rows = {c: sorted([r for r in test["rows"] if r["cell"] == c], key=lambda r: r["rep"]) for c in MAIN}
    estimates, summary = [], {}

    # ---------------- main cells: summaries ----------------
    for c in MAIN:
        rr = rows[c]
        summary[c] = {"reps": len(rr), "seeds": [rr[0]["seed"], rr[-1]["seed"]], "arms": {}}
        for m in ARMS_MAIN:
            d = {}
            for k in ("fdr_open", "det_14", "eop", "fwer_open", "fdr", "det_14_early7"):
                d[k], d[k + "_se"] = mean_se([r["arms"][m][k] for r in rr])
            summary[c]["arms"][m] = d
        summary[c]["settings_star"] = rr[0].get("settings_star")
        summary[c]["calibration_flags"] = {m: cal[c][m]["flag"] for m in cal[c] if m != "reps"}
        summary[c]["ledger"] = {k: mean_se([r["ledger"][k] for r in rr]) for k in rr[0]["ledger"]}
        summary[c]["ledger_identity_maxabs"] = float(max(r["ledger"]["ledger_identity_maxabs"] for r in rr))
        summary[c]["max_unrejected_state_over_K_beta"] = float(max(r["ledger"]["max_unrejected_state_over_K_beta"] for r in rr))

    # ---------------- H-A ----------------
    verdict = {"H-A": {}, "H-B": {}, "H-C": {}, "H-E": {}, "H-D": {}}
    for c in MAIN:
        f = [r["arms"][RC]["fdr_open"] for r in rows[c]]
        bs = boot_mean(f)
        m, se = mean_se(f)
        up95, up975 = float(np.quantile(bs, 0.95)), float(np.quantile(bs, 0.975))
        e = {"hypothesis": "H-A", "contrast": "RC-e-d-BH time-averaged FDR_s vs bound alpha K0/K", "cell": c,
             "metric": "fdr_open", "estimate": m, "se": se, "ci95": [float(np.quantile(bs, 0.025)), up975],
             "upper_one_sided_95": up95, "bound": TARGET, "p_one_sided": float((np.sum(bs >= TARGET) + 1) / (B + 1)),
             "correction": "none (intersection-union: every cell must pass)", "test": "cluster bootstrap (replicate)",
             "pass": bool(up95 <= TARGET), "pass_two_sided_upper": bool(up975 <= TARGET), "n": len(f)}
        estimates.append(e)
        verdict["H-A"][c] = e["pass"]

    # ---------------- H-B / H-C (Holm family of 6) ----------------
    fam = []
    for hyp, ref in (("H-B", SB), ("H-C", ED01)):
        for c in MAIN:
            e = paired([r["arms"][RC]["det_14"] for r in rows[c]], [r["arms"][ref]["det_14"] for r in rows[c]],
                       f"det14(RC-e-d-BH) - det14({ref})", c)
            e.update({"hypothesis": hyp, "correction": "Holm over {H-B,H-C} x {r2,r5,r20} (6 one-sided tests)",
                      "test": "paired cluster bootstrap (replicate), one-sided; Wilcoxon signed-rank as robustness"})
            fam.append(e)
    adj = holm_bonferroni([e["p_one_sided"] for e in fam])
    for e, pa in zip(fam, adj):
        e["p_holm"] = pa
        e["significant_holm_0.05"] = bool(pa <= 0.05 and e["estimate"] > 0)
        verdict[e["hypothesis"]][e["cell"]] = e["significant_holm_0.05"]
    estimates += fam
    # also FDR / EOP differences at the same rows (descriptive)
    for ref in (SB, ED01):
        for c in MAIN:
            for k in ("fdr_open", "eop"):
                e = paired([r["arms"][RC][k] for r in rows[c]], [r["arms"][ref][k] for r in rows[c]],
                           f"{k}(RC-e-d-BH) - {k}({ref})", c, metric=k)
                e.update({"hypothesis": "descriptive", "correction": "none", "test": "paired cluster bootstrap"})
                estimates.append(e)

    # ---------------- H-E (cross-fitted matched frontier) ----------------
    for c in MAIN:
        e = paired([r["arms"]["e-d-BH (beta*)"]["det_14"] for r in rows[c]],
                   [r["arms"]["SB-DEVA-R (alpha*)"]["det_14"] for r in rows[c]],
                   "det14(e-d-BH beta*) - det14(SB-DEVA-R alpha*), both cross-fitted to FDR_s = 4% on the tuning block", c)
        e.update({"hypothesis": "H-E", "correction": "none (key secondary, per cell at one-sided 0.05)",
                  "test": "paired cluster bootstrap (replicate), one-sided",
                  "fdr_test_edbh": summary[c]["arms"]["e-d-BH (beta*)"]["fdr_open"],
                  "fdr_test_sb": summary[c]["arms"]["SB-DEVA-R (alpha*)"]["fdr_open"]})
        e["significant_0.05"] = bool(e["p_one_sided"] <= 0.05 and e["estimate"] > 0)
        verdict["H-E"][c] = e["significant_0.05"]
        estimates.append(e)
        # RC (no tuning) vs the best cross-fitted competitors, descriptive
        for ref in ("SB-DEVA-R (alpha*)", "e-d-BH (beta*)", "SR (ARL*)", "B8_cal (cal*)"):
            e = paired([r["arms"][RC]["det_14"] for r in rows[c]], [r["arms"][ref]["det_14"] for r in rows[c]],
                       f"det14(RC-e-d-BH) - det14({ref})", c)
            e.update({"hypothesis": "descriptive", "correction": "none", "test": "paired cluster bootstrap"})
            estimates.append(e)

    # ---------------- exploratory drift excess of mixed-panel null streams ----------------
    drift = {}
    for c in MAIN:
        dd = [r["drift"] for r in rows[c] if "drift" in r]
        if dd:
            drift[c] = {"n": len(dd)}
            for lbl in ("", "_ytrunc3", "_capped"):
                if "excess_per_step" + lbl not in dd[0]:
                    continue
                x = [d["excess_per_step" + lbl] for d in dd]
                bs = boot_mean(x)
                drift[c]["excess_per_step" + lbl] = {
                    "mean": float(np.mean(x)), "median": float(np.median(x)),
                    "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                    "unweighted_mean_c_minus_1": float(np.mean([d["unweighted_mean_c_minus_1" + lbl] for d in dd])),
                    "share_c_gt1": float(np.mean([d["share_c_gt1" + lbl] for d in dd]))}

    # ---------------- H-D audit ----------------
    audit = {}
    cells_a = []
    for r in aud["rows"]:
        if r["cell"] not in cells_a:
            cells_a.append(r["cell"])
    order_a = ["audit_r2", "audit_r5", "audit_r20", "audit_ar1_drift", "audit_shared_frailty"]
    for c in [x for x in order_a if x in cells_a]:
        rr = [r for r in aud["rows"] if r["cell"] == c]
        f = np.array([r["rc_fdr"] for r in rr])
        bsf = boot_mean(f)
        audit[c] = {"n": len(rr), "rc_fdr": float(f.mean()),
                    "rc_fdr_ci95": [float(np.quantile(bsf, 0.025)), float(np.quantile(bsf, 0.975))],
                    "bound_h1bar": 0.05, "edbh01_fdr": float(np.mean([r["edbh01_fdr"] for r in rr])),
                    "rc_fdr_exceeds_bound": bool(f.mean() > 0.05),
                    "share_rhat_gt_rtrue": float(np.mean([r["share_rhat_gt_rtrue"] for r in rr]))}
        for lbl, name in (("", "prereg"), ("_ytrunc3", "prereg_trunc3"), ("_capped", "capped")):
            x = np.array([r["excess_per_step" + lbl] for r in rr])
            bs = boot_mean(x)
            ci = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
            audit[c][name] = {"excess_per_step_mean": float(x.mean()), "excess_per_step_median": float(np.median(x)),
                              "ci95": ci, "share_reps_excess_gt0": float(np.mean(x > 0)),
                              "share_streams_excess_gt0": float(np.mean(np.concatenate(
                                  [np.asarray(r["excess_per_step_by_stream" + lbl]) > 0 for r in rr]))),
                              "unweighted_mean_c_minus_1": float(np.mean([r["unweighted_mean_c_minus_1" + lbl] for r in rr])),
                              "share_c_gt1": float(np.mean([r["share_c_gt1" + lbl] for r in rr])),
                              "c_q95": float(np.mean([r["c_q95" + lbl] for r in rr])),
                              "c_max": float(np.max([r["c_max" + lbl] for r in rr])),
                              "h1bar_holds": bool(ci[1] <= 0)}
            if name != "prereg_trunc3":
                estimates.append({"hypothesis": "H-D" if name == "prereg" else "H-D (revised: capped ledger)",
                                  "contrast": ("normalised drift excess Delta/n, c = E[e|G] (support truncated at 1.5x)"
                                               if name == "prereg" else "capped drift excess Delta~/n, c~ = E[min(e, K/(beta(1+M+)))|G]"),
                                  "cell": c, "metric": "excess_per_step" + lbl, "estimate": float(x.mean()), "ci95": ci,
                                  "p_one_sided": None, "correction": "none", "test": "cluster bootstrap (replicate)",
                                  "n": len(rr), "decision": "(H1-bar) holds" if ci[1] <= 0 else "(H1-bar) not established"})
        p0, p3 = audit[c]["prereg"]["excess_per_step_mean"], audit[c]["prereg_trunc3"]["excess_per_step_mean"]
        audit[c]["truncation_dependent"] = bool(abs(p3 - p0) > 1e-6 * max(1.0, abs(p0)))
        verdict["H-D"][c] = audit[c]["prereg"]["h1bar_holds"]
        verdict.setdefault("H-D (revised: capped ledger)", {})[c] = audit[c]["capped"]["h1bar_holds"]

    # ---------------- secondary cells ----------------
    secondary = {}
    srows = sec["rows"]
    for c in dict.fromkeys(r["cell"] for r in sorted(srows, key=lambda r: r["seed"])):
        rr = sorted([r for r in srows if r["cell"] == c], key=lambda r: r["rep"])
        K, k0 = rr[0]["K"], rr[0]["k_null"]
        d = {"reps": len(rr), "K": K, "k_null": k0, "rc_bound": 0.05 * k0 / K, "arms": {}}
        for m in rr[0]["arms"]:
            dm = {}
            for k in ("fdr_open", "det_14", "eop", "fa_per_year"):
                if k in rr[0]["arms"][m]:
                    dm[k], dm[k + "_se"] = mean_se([r["arms"][m][k] for r in rr])
            d["arms"][m] = dm
        f = [r["arms"][RC]["fdr_open"] for r in rr]
        bs = boot_mean(f)
        d["rc_fdr_upper_one_sided_95"] = float(np.quantile(bs, 0.95))
        d["rc_within_bound"] = bool(d["rc_fdr_upper_one_sided_95"] <= d["rc_bound"])
        if "det_14" in rr[0]["arms"][RC]:
            d["paired_rc_minus_sb_det14"] = paired([r["arms"][RC]["det_14"] for r in rr],
                                                   [r["arms"][SB]["det_14"] for r in rr], "RC - SB", c)
        secondary[c] = d

    # ---------------- real data (H-F) ----------------
    realr = {}
    for pname, pr in real["real"].items():
        h = pr["primary_h"]
        weekly = pr["weekly"]
        on = np.array(pr["events"]["onsets"])
        cl = wave_clusters(on, 4 if weekly else 28)
        out = {"primary_h": h, "n_events": int(on.size), "n_wave_clusters": int(cl.max() + 1), "arms": {}, "contrasts": {}}
        for m, a in pr["arms"].items():
            out["arms"][m] = {"det": a["heldout"][f"det_{h}"], "fa_per_year": a["fa_per_year"], "fa_count": a["fa_count"],
                              "fa_ci_poisson": a["fa_per_year_ci_poisson"], "fa_ci_block": a["fa_per_year_ci_block"],
                              "total_alarms_per_year": a["total_alarms_per_year"],
                              "far_outside": a["heldout"]["far_outside"],
                              "quiet60_far": a["quiet_subsets"].get("60", a["quiet_subsets"].get(60, {})).get("far")}
        for ref in (SB, ED01):
            ia = np.array(pr["arms"][RC]["event_ind"], float)
            ib = np.array(pr["arms"][ref]["event_ind"], float)
            ci, ncl = cluster_boot_diff(ia, ib, cl)
            rr_ = poisson_ratio_ci(int(pr["arms"][ref]["fa_count"]), int(pr["arms"][RC]["fa_count"])) \
                if pr["arms"][RC]["fa_count"] > 0 else {"ratio": None, "ci": [None, None]}
            bb = paired_block_ratio_ci(pr["arms"][ref]["fa_daily_ho"], pr["arms"][RC]["fa_daily_ho"],
                                       block=4 if weekly else 28)
            con = {"det_diff": float(ia.mean() - ib.mean()), "det_diff_ci95_wave_cluster": ci, "n_clusters": ncl,
                   "discordant_rc_only": int(np.sum((ia == 1) & (ib == 0))),
                   "discordant_ref_only": int(np.sum((ia == 0) & (ib == 1))),
                   "fa_ratio_ref_over_rc": rr_["ratio"], "fa_ratio_ci_poisson": rr_["ci"], "fa_ratio_ci_block": bb}
            out["contrasts"][f"RC vs {ref}"] = con
            estimates.append({"hypothesis": "H-F", "contrast": f"det_{h}(RC) - det_{h}({ref})", "cell": pname,
                              "metric": f"det_{h}", "estimate": con["det_diff"], "ci95": ci, "p_one_sided": None,
                              "correction": "none (descriptive)", "test": "wave-cluster bootstrap", "n": int(on.size)})
            estimates.append({"hypothesis": "H-F", "contrast": f"FA/yr({ref}) / FA/yr(RC)", "cell": pname,
                              "metric": "fa_ratio", "estimate": con["fa_ratio_ref_over_rc"], "ci95": bb,
                              "ci95_exact_conditional": con["fa_ratio_ci_poisson"], "p_one_sided": None,
                              "correction": "none (descriptive)", "test": "paired block bootstrap", "n": int(on.size)})
        out["ledger_final_per_step_mean"] = float(np.mean(pr["ledger"]["per_stream_final_per_step"]))
        out["ledger_identity_maxabs"] = pr["ledger"]["identity_maxabs"]
        out["dc_floor"], out["steps_per_year"] = pr["dc_floor"], pr["steps_per_year"]
        realr[pname] = out

    positive = all(verdict["H-A"].values()) and all(verdict["H-B"].values())
    verdict["positive_significant_preregistered"] = bool(positive)
    verdict["rule"] = "H-A passes in all three main cells AND H-B Holm-significant in all three main cells"

    # ---------------- calibration table data ----------------
    calib = {c: {m: {"setting": cal[c][m]["setting"], "flag": cal[c][m]["flag"]} for m in cal[c] if m != "reps"}
             for c in MAIN}
    frontier = {}
    from_rows = {c: np.array([r["edbh_curve"] for r in rows[c]]) for c in MAIN}
    for c in MAIN:
        a = from_rows[c]
        frontier[c] = {"beta": a[0, :, 0].tolist(), "fdr_open": a[:, :, 1].mean(0).tolist(), "det_14": a[:, :, 2].mean(0).tolist()}

    # ---------------- provenance ----------------
    # Preserve a shipped protocol hash when the protocol file is not in the workspace.
    prev_prereg = None
    prev_path = RES / f"innovation_rc_{TAG}_summary.json"
    if prev_path.is_file():
        try:
            prev = json.loads(prev_path.read_text(encoding="utf-8"))
            prev_prereg = prev.get("provenance", {}).get("prereg_sha256")
        except Exception:
            prev_prereg = None
    prereg_hash = sha(WORK / "audit" / "innovation_prereg.md") if WORK else prev_prereg

    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    stage_meta = {}
    for st, (d, p) in {"tune": (tune, p_tune), "test": (test, p_test), "secondary": (sec, p_sec),
                       "audit": (aud, p_aud), "real": (real, p_real)}.items():
        mt = d["meta"]
        stage_meta[st] = {"file": p.name, "sha256": sha(p), "git_commit": mt["git_commit_full"], "git_dirty": mt["git_dirty"],
                          "code_changed_during_run": mt.get("code_changed_during_run"), "command": mt["command"],
                          "utc": mt["utc"], "seconds": d.get("seconds")}
    prov = {"mode": "measured", "source": "Monte Carlo simulation on synthetic panels (repository DGP) + RKI / SurvStat "
                                          "real panels; numbers computed by the repository code, not simulated placeholders",
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "git_sha": commit,
            "analysis_script": GEN, "analysis_script_sha256": sha(HERE),
            "analysis_command": f"python {GEN}",
            "prereg": "innovation_prereg.md of the revision workspace (audit/)",
            "prereg_sha256": prereg_hash, "stages": stage_meta}

    results = {
        "task": "pre-registered evaluation of RC-e-d-BH (renewal-conditioned restarted e-d-BH, beta = alpha = 0.05)",
        "dataset": "K=50 mixed panels (repository DGP, T=420, D=41), K=16/50 semi-synthetic nulls, RKI COVID-19 "
                   "hospitalisations (16 states), SurvStat influenza (12 states)",
        "metrics": ["fdr_open (time-averaged per-day FDR over open days)", "det_14", "eop", "fwer_open", "fa_per_year"],
        "seeds": {"tuning": "700000+1000c+rep (60 reps x 3 cells)", "test": "800000+1000c+rep (200 reps main, 100 secondary)",
                  "audit": "860000+1000c+rep (30 reps)", "waves": "+500000"},
        "statistics": {"std_ddof": 1, "se": "SD/sqrt(n) over replicates", "bootstrap": f"cluster (replicate) percentile, B={B}, seed={SEED}"},
        "provenance": prov, "verdict": verdict, "summary": summary, "calibration": calib,
        "test_frontier_edbh": frontier, "audit_h1bar": audit, "exploratory_mixed_null_drift": drift,
        "secondary": secondary, "real": realr, "estimates": estimates,
        "notes": "H-A uses the one-sided 95% bootstrap upper bound (pre-run refinement; two-sided upper also reported). "
                 "P2-1 ablation not re-run on the test block (deviation, see experiment_report.md).",
    }
    js = json.dumps(_clean(results), indent=1, sort_keys=False) + "\n"
    (OUT_AN / "results.json").write_text(js, encoding="utf-8")
    (RES / f"innovation_rc_{TAG}_summary.json").write_text(js, encoding="utf-8")

    tables(results)
    figures(results, rows, aud)
    print(json.dumps(verdict, indent=1))
    return 0


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ----------------------------------------------------------------------------------------------
def _p(x, d=2):
    return "--" if x is None else f"{100 * x:.{d}f}"


def _n(x, d=3):
    return "--" if x is None else f"{x:.{d}f}"


def _pv(p):
    if p is None:
        return "--"
    return r"$<10^{-4}$" if p < 1e-4 else (f"{p:.4f}" if p < 0.01 else f"{p:.3f}")


def _csv(name, header, rows):
    with open(OUT_TAB / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def tables(R):
    T = TableSet(REPO_TAB, REPO, generator=GEN)
    src = [RES / f"innovation_rc_{TAG}_summary.json"]
    S = R["summary"]
    # ---- main table ----
    rows, crow = [], []
    for c in MAIN:
        rows.append(rf"\multicolumn{{5}}{{l}}{{\emph{{$r={R_OF[c]}$, $K=50$, $K_0/K=0.80$, bound $\alpha K_0/K=4.00\%$, {S[c]['reps']} test replicates}}}} \\")
        for m in ARMS_MAIN:
            a = S[c]["arms"][m]
            st = S[c]["settings_star"] or {}
            key = {"e-d-BH (beta*)": "edbh", "SB-DEVA-R (alpha*)": "SB", "SR (ARL*)": "SR", "B4_cal (cal*)": "B4_cal",
                   "B5_cal (cal*)": "B5_cal", "B8_cal (cal*)": "B8_cal"}.get(m)
            setting = f"{st[key]:.3g}" if key else {RC: "0.05", DC: "0.05", ED01: "0.01", SB: "0.05", SR20: "20"}[m]
            rows.append([ARM_TEX[m], setting, f"{_p(a['fdr_open'])} ({_p(a['fdr_open_se'])})",
                         f"{_n(a['det_14'])} ({_n(a['det_14_se'])})", f"{a['eop']:.4f}"])
            crow.append([c, m, setting, a["fdr_open"], a["fdr_open_se"], a["det_14"], a["det_14_se"], a["eop"], a["fwer_open"]])
        rows.append("MID")
    rows = rows[:-1]
    T.write("table_innov_main.tex", label="tab:innov_main",
            caption=(r"Pre-registered test block. RC-e-d-BH at the a-priori level $\beta=\alpha=0.05$ is compared with the "
                     r"published defaults and with comparators cross-fitted to $\mathrm{FDR}_s=4\%$ on a disjoint "
                     r"tuning block (settings shown). The reported $\mathrm{FDR}_s$ is the average over open days of the per-day FDP and "
                     r"EOP the number of null alarms per open day; entries are means over replicates with Monte Carlo SEs "
                     r"in brackets."),
            colspec="lrrrr", header=["Procedure & Setting & $\\mathrm{FDR}_s$ (\\%) & det$_{14}$ & EOP"], rows=rows,
            sources=src, size=r"\footnotesize", n_seeds=S[MAIN[0]]["reps"],
            seeds="800000+1000c+rep (c=0,1,2); waves +500000")
    _csv("innov_main.csv", ["cell", "arm", "setting", "fdr_open", "fdr_open_se", "det_14", "det_14_se", "eop", "fwer_open"], crow)

    # ---- hypothesis tests ----
    E = R["estimates"]
    rows, crow = [], []
    for hyp, title in (("H-A", r"H-A, time-averaged $\mathrm{FDR}_s$ of RC-e-d-BH $\le 4\%$"),
                       ("H-B", r"H-B, det$_{14}$ RC-e-d-BH $-$ SB-DEVA-R ($\alpha=0.05$)"),
                       ("H-C", r"H-C, det$_{14}$ RC-e-d-BH $-$ e-d-BH ($\beta=0.01$)"),
                       ("H-E", r"H-E, det$_{14}$ e-d-BH($\beta^\ast$) $-$ SB-DEVA-R($\alpha^\ast$), cross-fitted")):
        rows.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{title}}}}} \\")
        for e in [x for x in E if x["hypothesis"] == hyp]:
            if hyp == "H-A":
                rows.append([f"$r={R_OF[e['cell']]}$", _p(e["estimate"]), f"[{_p(e['ci95'][0])}, {_p(e['ci95'][1])}]",
                             f"{_p(e['upper_one_sided_95'])}", "--", "pass" if e["pass"] else "fail"])
                crow.append([hyp, e["cell"], e["estimate"], *e["ci95"], e["upper_one_sided_95"], None, e["pass"]])
            else:
                ok = e.get("significant_holm_0.05", e.get("significant_0.05"))
                rows.append([f"$r={R_OF[e['cell']]}$", f"{e['estimate']:+.3f}", f"[{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}]",
                             _pv(e["p_one_sided"]), _pv(e.get("p_holm")), "yes" if ok else "no"])
                crow.append([hyp, e["cell"], e["estimate"], *e["ci95"], e["p_one_sided"], e.get("p_holm"), ok])
        rows.append("MID")
    rows = rows[:-1]
    T.write("table_innov_tests.tex", label="tab:innov_tests",
            caption=(r"Pre-registered hypothesis tests on the test block, with replicates as clusters and percentile "
                     rf"bootstrap ($B={B}$). For H-A the table gives the estimate (\%), the two-sided 95\% interval and the "
                     r"one-sided 95\% upper bound, and H-A passes if the latter is at most 4\%. H-B and H-C are paired "
                     r"differences with one-sided bootstrap $p$-values, Holm-adjusted over the six tests. H-E is the key "
                     r"secondary hypothesis and is not adjusted."),
            colspec="lrrrrr", header=[r"Cell & Estimate & 95\% interval & $p$ / upper bound & Holm $p$ & Passed / significant"],
            rows=rows, sources=src, size=r"\footnotesize", n_seeds=S[MAIN[0]]["reps"], seeds="800000 block")
    _csv("innov_tests.csv", ["hypothesis", "cell", "estimate", "ci_lo", "ci_hi", "p_or_upper", "p_holm", "pass_or_sig"], crow)

    # ---- audit ----
    A = R["audit_h1bar"]
    lab = {"audit_r2": r"wave-free, $r=2$", "audit_r5": r"wave-free, $r=5$", "audit_r20": r"wave-free, $r=20$",
           "audit_ar1_drift": r"AR(1) drift, $r=5$", "audit_shared_frailty": r"shared frailty, $r=5$"}

    def g(x):
        return f"{x:.3g}" if abs(x) < 1e4 else f"{x:.1e}"

    rows, crow = [], []
    for c, a in A.items():
        p0, p3, cp = a["prereg"], a["prereg_trunc3"], a["capped"]
        adj = 0.05 * (1.0 + cp["excess_per_step_mean"])
        rows.append([lab[c], g(p0["excess_per_step_mean"]), g(p3["excess_per_step_mean"]),
                     f"{cp['excess_per_step_mean']:+.3f}", f"[{cp['ci95'][0]:+.3f}, {cp['ci95'][1]:+.3f}]",
                     _p(cp["share_c_gt1"], 1), _p(a["share_rhat_gt_rtrue"], 0), _p(a["rc_fdr"]), f"{100 * adj:.2f}",
                     ("yes" if p0["h1bar_holds"] else "no") + " / " + ("yes" if cp["h1bar_holds"] else "no")])
        crow.append([c, p0["excess_per_step_mean"], *p0["ci95"], p3["excess_per_step_mean"], cp["excess_per_step_mean"],
                     *cp["ci95"], cp["share_c_gt1"], a["share_rhat_gt_rtrue"], a["rc_fdr"], adj,
                     p0["h1bar_holds"], cp["h1bar_holds"]])
    T.write("table_innov_audit.tex", label="tab:innov_audit",
            caption=(r"Audit of $(\overline{\mathrm{H}1})$ (H-D) on $K=16$ all-null panels (30 replicates per row), with exact "
                     r"conditional means on every null stream-day. The pre-registered per-step drift excess $\Delta/n$ is "
                     r"$\sum_s(1+S_i(s-1))(E[e_i(s)\mid\mathcal G_{s-1}]-1)/n$, averaged over streams and replicates, with the "
                     r"support truncated at $1.5\times$ or $3\times$ the default range. The capped excess $\tilde\Delta/n$ of "
                     r"Proposition~\ref{prop:capped} replaces $e$ by $\min(e,K/(\beta(1+S)))$ and carries a 95\% "
                     r"bootstrap interval over replicates. The next two columns give the share of stream-days with a capped "
                     r"conditional mean above 1 ($\tilde c>1$) and the share whose working NB shape exceeds the true one "
                     r"($\hat r>r$; a working shape above the true one is necessary but not sufficient for divergence of the "
                     r"untruncated ratio, and the implemented e-value clips $\log e$ at $[-50,500]$). $\mathrm{FDR}_s$ is the realised time-averaged FDR "
                     r"of RC-e-d-BH. The nominal bound $\beta=5\%$ applies only when $(\overline{\mathrm{H}1})$ holds; "
                     r"$\beta(1+\tilde\Delta/n)$ upper-bounds the right-hand side of Proposition~\ref{prop:renewal} at the "
                     r"realised capped excess, because the omitted final-state term is non-negative, so the inequality to "
                     r"check row by row is $\mathrm{FDR}_s\le\beta(1+\tilde\Delta/n)$. The last column states whether $(\overline{\mathrm{H}1})$ "
                     r"is established for $\Delta$ and for $\tilde\Delta$ (interval upper end $\le 0$)."),
            colspec="lrrrrrrrrr", header=[r"Setting & $\Delta/n$ (1.5$\times$) & $\Delta/n$ (3$\times$) & $\tilde\Delta/n$ & 95\% interval & $\tilde c>1$ (\%) & $\hat r>r$ (\%) & $\mathrm{FDR}_s$ (\%) & $\beta(1+\tilde\Delta/n)$ (\%) & $(\overline{\mathrm{H}1})$"],
            rows=rows, sources=src, size=r"\footnotesize", tabcolsep="2.4pt", n_seeds=30, seeds="860000+1000c+rep")
    _csv("innov_audit.csv", ["cell", "delta_prereg_mean", "delta_prereg_ci_lo", "delta_prereg_ci_hi", "delta_prereg_trunc3_mean",
                             "delta_capped_mean", "delta_capped_ci_lo", "delta_capped_ci_hi", "share_ctilde_gt1",
                             "share_rhat_gt_rtrue", "rc_fdr", "rc_bound_adjusted", "h1bar_prereg", "h1bar_capped"], crow)

    # ---- secondary ----
    Sx = R["secondary"]
    lab2 = {"r1_k0_80": r"$r=1$, $K_0/K=0.80$", "r5_k0_50": r"$r=5$, $K_0/K=0.50$", "r5_k0_95": r"$r=5$, $K_0/K=0.95$",
            "S10_closure_r5_k0_80": r"S10 closures, $r=5$", "ar1_drift_K16": r"AR(1) null, $K=16$",
            "ar1_drift_K50": r"AR(1) null, $K=50$", "shared_frailty_K16": r"frailty null, $K=16$",
            "shared_frailty_K50": r"frailty null, $K=50$"}
    rows, crow = [], []
    for c, d in Sx.items():
        a_rc, a_sb, a_ed = d["arms"][RC], d["arms"][SB], d["arms"][ED01]
        has_det = "det_14" in a_rc
        cell = lambda a: f"{_p(a['fdr_open'])} / " + (f"{a['det_14']:.2f}" if has_det else f"{a['fa_per_year']:.1f}")  # noqa: E731
        rows.append([lab2[c], _p(d["rc_bound"]), cell(a_rc), _p(d["rc_fdr_upper_one_sided_95"]), cell(a_sb), cell(a_ed),
                     cell(d["arms"][DC])])
        crow.append([c, d["rc_bound"], a_rc["fdr_open"], a_rc.get("det_14"), a_rc.get("fa_per_year"),
                     d["rc_fdr_upper_one_sided_95"], a_sb["fdr_open"], a_sb.get("det_14"), a_sb.get("fa_per_year"),
                     a_ed["fdr_open"], a_ed.get("det_14")])
    T.write("table_innov_secondary.tex", label="tab:innov_secondary",
            caption=(r"Secondary cells of the test block (100 replicates each). Entries are $\mathrm{FDR}_s$ (\%) / det$_{14}$ "
                     r"for mixed panels and $\mathrm{FDR}_s$ (\%) / null false alarms per panel-year for all-null "
                     r"semi-synthetic panels. The bound is $\beta K_0/K$ of Proposition~\ref{prop:renewal}, and the upper "
                     r"column gives the one-sided 95\% bootstrap upper bound of the RC-e-d-BH $\mathrm{FDR}_s$."),
            colspec="lrrrrrr", header=[r"Cell & Bound & RC-e-d-BH & upper & SB-DEVA-R & e-d-BH(0.01) & DC-e-d-BH"],
            rows=rows, sources=src, size=r"\footnotesize", n_seeds=100, seeds="800000+1000c+rep, c=3..10")
    _csv("innov_secondary.csv", ["cell", "bound", "rc_fdr", "rc_det14", "rc_fa_yr", "rc_fdr_upper95", "sb_fdr", "sb_det14",
                                 "sb_fa_yr", "edbh01_fdr", "edbh01_det14"], crow)

    # ---- real ----
    Rr = R["real"]
    rows, crow = [], []
    for pn, d in Rr.items():
        h = d["primary_h"]
        rows.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{pn} validation period: {d['n_events']} onsets in {d['n_wave_clusters']} wave clusters, det$_{{{h}}}$}}}} \\")
        for m in (RC, DC, ED01, SB, [k for k in d["arms"] if k.startswith("SR")][0]):
            a = d["arms"][m]
            rows.append([ARM_TEX.get(m, m.replace("SR (ARL default)", "SR e-detector (default)")), f"{a['det']:.2f}",
                         f"{a['fa_per_year']:.1f}", f"[{a['fa_ci_poisson'][0]:.1f}, {a['fa_ci_poisson'][1]:.1f}]",
                         f"{a['total_alarms_per_year']:.1f}", _p(a["quiet60_far"])])
            crow.append([pn, m, a["det"], a["fa_per_year"], *a["fa_ci_poisson"], a["total_alarms_per_year"], a["quiet60_far"]])
        for ref in (SB, ED01):
            cc = d["contrasts"][f"RC vs {ref}"]
            ratio = "--" if cc["fa_ratio_ref_over_rc"] is None else f"{cc['fa_ratio_ref_over_rc']:.2f}"
            bb = cc["fa_ratio_ci_block"]
            bbs = "--" if bb[0] is None else f"[{bb[0]:.2f}, {bb[1]:.2f}]"
            rows.append(rf"\multicolumn{{6}}{{l}}{{\quad RC $-$ {ARM_TEX[ref].split(' (')[0]}, $\Delta$det {cc['det_diff']:+.2f} "
                        rf"[{cc['det_diff_ci95_wave_cluster'][0]:+.2f}, {cc['det_diff_ci95_wave_cluster'][1]:+.2f}] "
                        rf"(discordant {cc['discordant_rc_only']}/{cc['discordant_ref_only']}); FA/yr ratio {ratio} {bbs}}} \\")
        rows.append("MID")
    rows = rows[:-1]
    T.write("table_innov_real.tex", label="tab:innov_real",
            caption=(r"Real panels (H-F, descriptive) with RC-e-d-BH at $\beta=0.05$ without tuning. FA/yr carries an exact "
                     r"Poisson 95\% interval, Tot/yr counts all alarms per year, and Quiet is the false-alarm rate in 60-day "
                     r"quiet cells. Contrast rows give the paired detection difference with a wave-cluster bootstrap interval, "
                     r"where a new cluster starts when onsets are more than 28 days (4 weeks) apart, and the FA/yr ratio "
                     r"(comparator over RC) with a paired block-bootstrap interval."),
            colspec="lrrrrr", header=[r"Procedure & det & FA/yr & 95\% interval & Tot/yr & Quiet (\%)"],
            rows=rows, sources=src, size=r"\footnotesize", n_seeds=1, seeds="real data")
    _csv("innov_real.csv", ["panel", "arm", "det", "fa_per_year", "fa_ci_lo", "fa_ci_hi", "tot_per_year", "quiet60_far"], crow)

    # ---- calibration ----
    rows, crow = [], []
    for c in MAIN:
        for m, d in R["calibration"][c].items():
            rows.append([f"$r={R_OF[c]}$", CAL_TEX.get(m, m.replace("_", r"\_")), f"{d['setting']:.4g}",
                         d["flag"].replace("_", " ")])
            crow.append([c, m, d["setting"], d["flag"]])
    T.write("table_innov_calibration.tex", label="tab:innov_calibration",
            caption=(r"Settings of the cross-fitted comparators, obtained by interpolating the mean $\mathrm{FDR}_s$ on the tuning block "
                     r"(60 replicates, seeds 700000+) log-linearly to 4\% along the running-maximum envelope of a fine grid "
                     r"(9 points for SB-DEVA-R $\alpha$ and 36--37 points for e-d-BH $\beta$, SR ARL and classical thresholds). "
                     r"All 18 settings are interior to their grids."),
            colspec="llrl", header=[r"Cell & Comparator & Setting & Status"], rows=rows, sources=src,
            size=r"\footnotesize", n_seeds=60, seeds="700000+1000c+rep")
    _csv("innov_calibration.csv", ["cell", "method", "setting", "flag"], crow)
    T.manifest()
    refresh_top_manifest(REPO_TAB.parent)
    for p in REPO_TAB.glob("*.tex"):
        shutil.copy2(p, OUT_TAB / p.name)


# ----------------------------------------------------------------------------------------------
def _save(fig, name, entries):
    probs = style.qa(fig, name)
    for d in (REPO_FIG, OUT_FIG):
        # no creation/modification timestamps, so that re-running the analysis reproduces the PDF bytes
        fig.savefig(d / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(d / f"{name}.png", dpi=300)
    plt.close(fig)
    b = (REPO_FIG / f"{name}.pdf").read_bytes()
    entries[f"{name}.pdf"] = {"sha256": hashlib.sha256(b).hexdigest(), "fonts": embedded_fonts(b), "qa_problems": probs,
                              "generator": GEN,
                              "source": f"experiment/results/innovation_rc_{TAG}_summary.json"}


def figures(R, rows, aud):
    style.apply_style(8.0)
    entries = {}
    S = R["summary"]
    # ---- Figure 1: matched frontier + paired effects ----
    fig = plt.figure(figsize=(style.COL2, 4.3))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.55, wspace=0.32)
    for j, c in enumerate(MAIN):
        ax = fig.add_subplot(gs[0, j])
        fr = R["test_frontier_edbh"][c]
        ax.plot(np.array(fr["fdr_open"]) * 100, fr["det_14"], color=C_ED, lw=1.0, label=r"restarted e-d-BH, $\beta$ grid")
        ax.axvline(4.0, color="#888888", lw=0.7, ls="--")
        pts = [(RC, C_RC, "o", "RC-e-d-BH ($\\beta$=0.05)"), (ED01, C_ED, "s", "e-d-BH ($\\beta$=0.01)"),
               (SB, C_SB, "D", "SB-DEVA-R ($\\alpha$=0.05)"), ("SB-DEVA-R (alpha*)", C_SB, "^", "SB-DEVA-R ($\\alpha^*$)"),
               ("SR (ARL*)", C_SR, "v", "SR (ARL$^*$)"), ("B8_cal (cal*)", "#C9B48A", "P", "B8 (cross-fitted)")]
        for m, col, mk, lb in pts:
            a = S[c]["arms"][m]
            ax.errorbar(a["fdr_open"] * 100, a["det_14"], xerr=1.96 * a["fdr_open_se"] * 100, yerr=1.96 * a["det_14_se"],
                        fmt=mk, color=col, mfc=col if m != "SB-DEVA-R (alpha*)" else "white", ms=4.2, lw=0.7,
                        capsize=1.5, label=lb, zorder=3)
        ax.set_xlim(0, 7.5)
        ax.set_title(f"r = {R_OF[c]}", pad=2)
        ax.set_ylabel(r"det$_{14}$" if j == 0 else "")
        style.panel(ax, "abc"[j], r"time-averaged FDR$_s$ (%)")
        ax.set_ylim(0, 1.0)
        if j == 0:
            leg_h, leg_l = ax.get_legend_handles_labels()
    fig.legend(leg_h, leg_l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.0)
    ax = fig.add_subplot(gs[1, :])
    E = R["estimates"]
    items = []
    for hyp, lbl in (("H-B", "RC − SB-DEVA-R(0.05)"), ("H-C", "RC − e-d-BH(0.01)"), ("H-E", "e-d-BH(β*) − SB(α*)")):
        for e in [x for x in E if x["hypothesis"] == hyp]:
            items.append((f"{lbl}, r={R_OF[e['cell']]}", e, hyp))
    y = np.arange(len(items))[::-1]
    for yy, (lb, e, hyp) in zip(y, items):
        col = {"H-B": C_SB, "H-C": C_ED, "H-E": "#555555"}[hyp]
        ax.plot(e["ci95"], [yy, yy], color=col, lw=1.4)
        ax.plot(e["estimate"], yy, "o", color=col, ms=3.8)
    ax.axvline(0, color="#888888", lw=0.7, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items])
    style.panel(ax, "d", r"paired difference in det$_{14}$ (mean, 95% cluster-bootstrap interval)")
    fig.subplots_adjust(left=0.2, right=0.98, top=0.87, bottom=0.1)
    _save(fig, "fig_innov_main", entries)

    # ---- Figure 2: (H1-bar) audit ----
    A = R["audit_h1bar"]
    cells = list(A)
    lab = {"audit_r2": "r=2", "audit_r5": "r=5", "audit_r20": "r=20", "audit_ar1_drift": "AR(1) drift",
           "audit_shared_frailty": "shared frailty"}
    fig, axs = plt.subplots(1, 2, figsize=(style.COL2, 2.4), gridspec_kw={"width_ratios": [1.3, 1.0], "wspace": 0.35})
    ax = axs[0]
    for j, c in enumerate(cells):
        xs = np.array([r["excess_per_step_capped"] for r in aud["rows"] if r["cell"] == c])
        jit = np.random.default_rng(j).uniform(-0.18, 0.18, xs.size)
        ax.plot(j + jit, xs, "o", ms=2.2, color="#7F7F7F", alpha=0.6, mew=0)
        med = np.median(xs)
        ax.plot([j - 0.3, j + 0.3], [med, med], color=C_RC, lw=1.6)
    ax.axhline(0, color="#888888", lw=0.7, ls="--")
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([lab[c].replace(" ", "\n") for c in cells])
    ax.set_ylabel(r"capped drift excess $\tilde\Delta/n$")
    style.panel(ax, "a", "audit setting (30 replicates each; bar = median)")
    ax = axs[1]
    for j, c in enumerate(cells):
        a = A[c]
        ax.errorbar(j, a["rc_fdr"] * 100, yerr=[[100 * (a["rc_fdr"] - a["rc_fdr_ci95"][0])], [100 * (a["rc_fdr_ci95"][1] - a["rc_fdr"])]],
                    fmt="o", color=C_RC, ms=4, capsize=2, lw=0.8)
    ax.axhline(5.0, color="#888888", lw=0.7, ls="--")
    ax.text(-0.3, 5.15, r"bound $\beta$ = 5%", ha="left", va="bottom", fontsize=7.5, color="#555555")
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([lab[c].replace(" ", "\n") for c in cells])
    ax.set_ylabel(r"RC-e-d-BH FDR$_s$ (%)")
    style.panel(ax, "b", "")
    ax.set_ylim(bottom=0)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.95, bottom=0.27)
    _save(fig, "fig_innov_audit", entries)

    # ---- Figure 3: real data ----
    Rr = R["real"]
    fig, axs = plt.subplots(1, 2, figsize=(style.COL2, 2.5), gridspec_kw={"wspace": 0.3})
    arms = [(RC, C_RC, "o", "RC-e-d-BH (0.05)"), (DC, "#00441B", "X", "DC-e-d-BH"), (ED01, C_ED, "s", "e-d-BH (0.01)"),
            (SB, C_SB, "D", "SB-DEVA-R (0.05)")]
    for j, (pn, d) in enumerate(Rr.items()):
        ax = axs[j]
        for m, col, mk, lb in arms:
            a = d["arms"][m]
            ax.errorbar(a["fa_per_year"], a["det"], xerr=[[a["fa_per_year"] - a["fa_ci_poisson"][0]], [a["fa_ci_poisson"][1] - a["fa_per_year"]]],
                        fmt=mk, color=col, ms=7 if m == DC else 4.5, mfc="none" if m == DC else col, capsize=1.5, lw=0.7,
                        label=lb, zorder=2 if m == DC else 3)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(plt.FixedLocator([0.5, 1, 2, 5, 10, 20, 50]))
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_ylabel(f"det$_{{{d['primary_h']}}}$ (validation)")
        style.panel(ax, "ab"[j], "null false alarms per year (log; exact Poisson 95% interval)")
        ax.set_title(pn, pad=2)
        if j == 0:
            ax.legend(loc="lower right", handletextpad=0.3)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.2)
    _save(fig, "fig_innov_real", entries)

    man = {"generator": GEN, "figures": entries}
    for d in (REPO_FIG, OUT_FIG):
        (d / "manifest.json").write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
