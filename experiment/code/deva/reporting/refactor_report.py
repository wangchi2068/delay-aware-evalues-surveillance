"""Reporting builders for the refactored (Route 1 + Route 3) manuscript tables and figures."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from . import style as st
from .latex import esc, num, pct


def _safe_p(x, d: int = 2) -> str:
    return "--" if x is None else pct(x, d)


def table_factorial_real(T, ff: dict, src) -> None:
    """Table: 2xN Reporting-Calendar Factorial on RKI & Influenza plus M5 shape-vs-calendar ablations."""
    rki_f = ff["real_panels"]["RKI"]["factorial"]
    flu_f = ff["real_panels"]["Influenza"]["factorial"]
    methods = [
        ("B4_farrington", "B4 Farrington-type"),
        ("B4_Agg", "B4-Agg (7-day sum)"),
        ("B5_nbexc", r"B5 NB-exceedance (2$\times$ var)"),
        ("B7_prov_bh", "B7 provisional-ratio BH"),
        ("B8_bayes_nowcast", "B8 Bayesian nowcast + BH"),
        ("SR-e-detector", r"SR e-detector ($2K\cdot 20$)"),
        ("e-d-BH (beta=0.01)", r"Restarted e-d-BH ($\beta=0.01$)"),
        ("SB-DEVA-R v2", r"SB-DEVA-R ($\alpha=0.05$)"),
    ]
    rows = []
    for side, side_lbl in [("cal_off", r"Calendar OFF (lag-only delay, no skip)"),
                           ("cal_on", r"Calendar ON (weekday delay + closed-day skip)")]:
        rows.append(rf"\multicolumn{{9}}{{l}}{{\emph{{{side_lbl}}}}} \\")
        for m, m_lbl in methods:
            rk = rki_f[side][m]
            fl = flu_f[side][m]
            tue_far = rk["heldout_far_by_weekday"]["1"]["far"]
            rows.append([
                m_lbl,
                num(rk["heldout"]["det_14"], 2),
                pct(rk["heldout"]["far_outside"], 2),
                f"{rk['fa_per_year']:.1f}",
                f"{rk['episodes_per_year']:.1f}",
                pct(tue_far, 2),
                num(fl["heldout"]["det_2"], 2),
                pct(fl["heldout"]["far_outside"], 2),
                f"{fl['fa_per_year']:.1f}",
            ])
        if side == "cal_off":
            rows.append("MID")
    rows.append("MID")
    rows.append(r"\multicolumn{9}{l}{\emph{Predictive shape vs.\ calendar ablation (SB-DEVA-R)}} \\")
    rki_ab = ff["real_panels"]["RKI"]["shape_ablations"]
    flu_ab = ff["real_panels"]["Influenza"]["shape_ablations"]
    for k, k_lbl in [
        ("v1 (legacy)", "v1 baseline (narrow shape, lag delay, no skip)"),
        ("v1 (v2 calendar)", "v1 + Calendar ON"),
        ("v2 (v1 shape)", "Calendar ON + v1 narrow shape ($C_{\\max}=500$, one-step band)"),
        ("v2 (locked)", "SB-DEVA-R ($r_{\\Delta X}=\\hat r_1$, Calendar ON)"),
    ]:
        rk = rki_ab[k]
        fl = flu_ab[k]
        tue_far = rk["heldout_far_by_weekday"]["1"]["far"]
        rows.append([
            k_lbl,
            num(rk["heldout"]["det_14"], 2),
            pct(rk["heldout"]["far_outside"], 2),
            f"{rk['fa_per_year']:.1f}",
            f"{rk['episodes_per_year']:.1f}",
            pct(tue_far, 2),
            num(fl["heldout"]["det_2"], 2),
            pct(fl["heldout"]["far_outside"], 2),
            f"{fl['fa_per_year']:.1f}",
        ])
    T.write(
        "table_factorial_real.tex",
        label="tab:factorial_real",
        sources=src,
        display="point estimates on validation splits",
        caption=(
            r"$2\times N$ reporting-calendar factorial on the German RKI COVID-19 (50 validation onsets) and "
            r"SurvStat influenza (41 onsets) panels, plus shape-vs-calendar ablations. Calendar OFF uses lag-only "
            r"completeness with no skip-step; Calendar ON supplies reporting-weekday stratified completeness and "
            r"closed-day suppression to every comparator (classical thresholds re-tuned on the development split "
            r"under $\mathrm{FDP}\le 7\%$)."
        ),
        colspec="lcccccccc",
        header=[
            r"& \multicolumn{5}{c}{RKI COVID-19 (daily)} & \multicolumn{3}{c}{Influenza (weekly)} \\",
            r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}",
            r"Procedure & det$_{14}$ & FAR (\%) & FA/yr & Ep/yr & Tue FAR & det$_2$ & FAR (\%) & FA/yr",
        ],
        rows=rows,
        size=r"\footnotesize",
        tabcolsep="3.2pt",
    )


def table_factorial_closure(T, ff: dict, src, thresholds: dict | None = None) -> None:
    """Table: 2xN Factorial on S10_closure_r5_k0_80 (K=50 mixed panel with Sun/Mon closure).

    r3 (P2-2/S-07/P3-5): every row of a block uses the same open-day denominator (calendar front-end mask);
    all-day and open-day FDR_s are both shown; the setting column states each threshold and its source."""
    cell = ff["mixed_panels"]["S10_closure_r5_k0_80"]
    fac = cell["factorial"]
    th = thresholds or {}

    def _thr(key, src_lbl):
        v = th.get(key)
        return f"{v:.3g} ({src_lbl})" if v is not None else src_lbl

    methods = [
        ("B4_farrington", "B4 Farrington-type", _thr("b4_alpha", "S2")),
        ("B4_Agg", "B4-Agg (7-day sum)", _thr("b4_agg_alpha", "S2")),
        ("B5_nbexc", r"B5 NB-exceedance (2$\times$ var)", _thr("b5_thr", "S2")),
        ("B7_prov_bh", "B7 provisional-ratio BH", "0.05 (nominal)"),
        ("B8_bayes_nowcast", "B8 Bayesian nowcast + BH", _thr("b8_alpha", "S2")),
        ("SR-e-detector", "SR e-detector", r"$2K\cdot 20$"),
        ("e-d-BH (beta=0.01)", "Restarted e-d-BH", r"$\beta=0.01$"),
        ("SB-DEVA-R v2", "SB-DEVA-R", r"$\alpha=0.05$"),
    ]
    rows = []
    for side, lbl in [("cal_off", r"Calendar OFF (lag-only delay, no skip-step)"),
                      ("cal_on", r"Calendar ON (weekday delay + closed-day skip)")]:
        rows.append(rf"\multicolumn{{8}}{{l}}{{\emph{{{lbl}; target $\alpha K_0/K = 4.00\%$}}}} \\")
        for m, m_lbl, setting in methods:
            d = fac[side][m]
            rows.append([
                m_lbl,
                setting,
                f"{100*d['fdr']:.2f} ({100*d['fdr_se']:.2f})",
                pct(d["fdr_open"], 2),
                pct(d["fwer_all"], 2),
                pct(d["fwer_open"], 2),
                num(d["eop"], 4),
                f"{d['det_14']:.2f} ({d['det_14_se']:.2f})",
            ])
        if side == "cal_off":
            rows.append("MID")
    ma = cell.get("mask_agreement", {})
    n_rep = int(cell["reps"])
    agree = ""
    if ma and ma.get("skip_cal_vs_dgp", 1) == 0:
        agree = (" On every replicate this mask coincides with the simulated Sunday/Monday closures, so the "
                 "denominator does not depend on which closure mask is used.")
    T.write(
        "table_factorial_closure.tex",
        label="tab:factorial_closure",
        sources=src,
        display=f"mean over {n_rep} replicates (Monte Carlo SE in brackets)",
        n_seeds=n_rep,
        caption=(
            r"$2\times N$ reporting-calendar factorial on simulated $K=50$ mixed panels with Sunday/Monday "
            rf"closures and Tuesday backlog ($r=5$, $K_0/K=0.80$, {n_rep} replicates; means with Monte Carlo SE in brackets). "
            r"The all-day $\mathrm{FDR}_s$ averages the per-day false discovery proportion over every calendar day of the "
            r"evaluation window, with closed days contributing 0. Open-day $\mathrm{FDR}_s$ and $\mathcal{H}_0$ FWER "
            r"average over open reporting days only. EOP is the number of null-stream alarms per open reporting day. Within each "
            r"block every procedure uses the same open-day denominator, namely the causal closed-day mask of the calendar "
            r"front-end ($\omega_s<0.05$)." + agree +
            r" Settings: B4, B4-Agg, B5 and B8 use thresholds transported from the S2 calibration of the null-grid audit "
            r"(S2); B7 uses its nominal level; the e-value arms use their default levels."
        ),
        colspec="llcccccc",
        header=[r"Procedure & Setting & FDR$_s$ all (\%) & FDR$_s$ open (\%) & FWER all (\%) & FWER open (\%) & EOP & Alt det$_{14}$"],
        rows=rows,
        size=r"\footnotesize",
        tabcolsep="2.6pt",
    )


_RECAL_METHODS = [
    ("SB-DEVA-R v2", "SB-DEVA-R"),
    ("e-d-BH", "Restarted e-d-BH"),
    ("SR-e-detector", "SR e-detector"),
    ("B4_cal", "B4 Farrington (Cal ON)"),
    ("B4_Agg_cal", "B4-Agg (Cal ON)"),
    ("B5_cal", "B5 NB-exceedance (Cal ON)"),
    ("B7_cal", "B7 provisional-ratio (Cal ON)"),
    ("B8_cal", "B8 Bayesian nowcast (Cal ON)"),
]
_RECAL_CELLS = [("r2_k0_80", "$r=2$, $K_0/K=0.80$"), ("r5_k0_80", "$r=5$, $K_0/K=0.80$"),
                ("r20_k0_80", "$r=20$, $K_0/K=0.80$")]


def _cf_settings(cf: dict) -> str:
    s = [h.get("selected_setting") for h in cf.get("halves", [])]
    return "/".join("--" if v is None else f"{v:.3g}" for v in s) if s else "--"


def _recal_table(T, ff: dict, src, *, kind: str) -> None:
    """kind = 'fdr' (target FDR_s <= 4%) or 'fwer' (target H0-FWER <= 5%): in-sample oracle vs split-half cross-fit."""
    mp = ff["mixed_panels"]
    err_key, tgt, tgt_s = ("fdr", 0.040, r"$\mathrm{FDR}_s\le 4.00\%$") if kind == "fdr" else \
        ("fwer_all", 0.050, r"$\mathcal{H}_0$ FWER $\le 5.00\%$")
    o_key = "recalibrated_at_4pct_fdr" if kind == "fdr" else "recalibrated_at_5pct_fwer"
    err_lbl = r"FDR$_s$" if kind == "fdr" else "FWER"
    rows = []
    n_rep = None
    for cell, c_lbl in _RECAL_CELLS:
        n_rep = mp[cell]["reps"]
        rows.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{c_lbl} (target {tgt_s})}}}} \\")
        orc, cfs = mp[cell][o_key], mp[cell][o_key + "_crossfit"]
        for m, m_lbl in _RECAL_METHODS:
            po, pc = orc.get(m), cfs.get(m)
            cf_err = pc.get(err_key) if pc else None
            flag = r"$^{\dagger}$" if (cf_err is not None and cf_err > tgt + 1e-12) else ""
            rows.append([
                m_lbl,
                f"{po['setting']:.4g}" if po else "--",
                pct(po[err_key], 2) if po else "--",
                f"{po['det_14']:.2f} ({po['det_14_se']:.2f})" if po else "--",
                _cf_settings(pc) if pc else "--",
                (pct(cf_err, 2) + flag) if cf_err is not None else "--",
                num(pc.get("det_14"), 2) if pc and pc.get("det_14") is not None else "--",
            ])
        if cell != "r20_k0_80":
            rows.append("MID")
    name = "table_recal_mixed.tex" if kind == "fdr" else "table_recal_mixed_fwer.tex"
    label = "tab:recal_mixed" if kind == "fdr" else "tab:recal_mixed_fwer"
    T.write(
        name, label=label, sources=src, n_seeds=int(n_rep or 0),
        display=f"in-sample oracle and split-half cross-fitted operating points, {n_rep} replicates per cell",
        caption=(
            rf"Per-cell recalibrated comparison on $K=50$ mixed panels ($K_0/K=0.80$, {n_rep} replicates per cell) at "
            rf"target {tgt_s}. "
            + (r"The in-sample oracle selects the most liberal grid point whose mean realized $\mathrm{FDR}_s$ "
               r"meets the target and reports it on the same replicates, which favours every procedure; Monte Carlo SEs of "
               r"det$_{14}$ are in brackets. "
               r"The cross-fitted columns apply the same rule to one half of the replicates and evaluate it on the other "
               r"half, in both directions, and average the two; the settings selected on the two halves are shown. "
               r"A $^{\dagger}$ marks out-of-half error above the target, and a dash means that no grid point meets the "
               r"target." if kind == "fdr" else
               r"Oracle and cross-fitted columns, the $^{\dagger}$ and dash conventions and the bracketed Monte Carlo "
               r"SEs follow Table~\ref{tab:recal_mixed}, with the null FWER in place of $\mathrm{FDR}_s$.")
        ),
        colspec="lcccccc",
        header=[
            r"& \multicolumn{3}{c}{In-sample oracle} & \multicolumn{3}{c}{Split-half cross-fitted} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            rf"Procedure & Setting & {err_lbl} (\%) & Alt det$_{{14}}$ & Settings (A/B) & {err_lbl} (\%) & Alt det$_{{14}}$",
        ],
        rows=rows, size=r"\footnotesize", tabcolsep="3.0pt",
    )


def table_recal_mixed(T, ff: dict, src) -> None:
    """Tables: per-cell recalibration at FDR_s <= 4% and H0-FWER <= 5% (oracle vs split-half cross-fit, P3-6)."""
    _recal_table(T, ff, src, kind="fdr")
    _recal_table(T, ff, src, kind="fwer")


def table_matched_fa_real(T, ff: dict, src) -> None:
    """Table: Matched alarm-burden comparison across e-value arms & calendar-aware classical rules (RKI & Influenza)."""
    rki_on = ff["real_panels"]["RKI"]["factorial"]["cal_on"]
    rki_fr = ff["real_panels"]["RKI"]["frontiers"]
    flu_fr = ff["real_panels"]["Influenza"]["frontiers"]

    def _pick(fr_list, val):
        return min(fr_list, key=lambda x: abs(x["setting"] - val))

    specs = [
        ("SR e-detector ($2K\\cdot 20$)", rki_on["SR-e-detector"], flu_fr["SR-e-detector"][2]),
        (r"Restarted e-d-BH ($\beta=0.01$)", _pick(rki_fr["e-d-BH"], 0.01), _pick(flu_fr["e-d-BH"], 0.01)),
        (r"Restarted e-d-BH ($\beta=0.03$)", _pick(rki_fr["e-d-BH"], 0.03), _pick(flu_fr["e-d-BH"], 0.03)),
        (r"Restarted e-d-BH ($\beta=0.075$)", _pick(rki_fr["e-d-BH"], 0.075), _pick(flu_fr["e-d-BH"], 0.075)),
        (r"SB-DEVA-R ($\alpha=0.005$)", _pick(rki_fr["SB-DEVA-R v2"], 0.005), _pick(flu_fr["SB-DEVA-R v2"], 0.005)),
        (r"SB-DEVA-R ($\alpha=0.05$, locked)", _pick(rki_fr["SB-DEVA-R v2"], 0.05), _pick(flu_fr["SB-DEVA-R v2"], 0.05)),
        (r"SB-DEVA-R ($\alpha=0.20$)", _pick(rki_fr["SB-DEVA-R v2"], 0.20), _pick(flu_fr["SB-DEVA-R v2"], 0.20)),
        ("B4 Farrington (Cal ON, $\\alpha=0.001$)", _pick(rki_fr["B4_cal"], 0.001), _pick(flu_fr["B4_cal"], 0.001)),
        ("B8 Bayes nowcast (Cal ON, $\\alpha=0.003$)", _pick(rki_fr["B8_cal"], 0.003), _pick(flu_fr["B8_cal"], 0.003)),
    ]
    rows = []
    for lbl, rk, fl in specs:
        epr = rk["episode_metrics"]
        q60 = rk["quiet_subsets"]["60"]
        rows.append([
            lbl,
            num(rk["heldout"]["det_14"], 2),
            pct(rk["heldout"]["far_outside"], 2),
            f"{rk['fa_per_year']:.1f}",
            f"{rk['total_alarms_per_year']:.0f}",
            f"{pct(epr['episode_precision'], 1)}/{pct(epr['episode_recall_tol'], 1)}",
            f"{pct(q60['far'], 2)} ({pct(q60['mean_fdp_quiet'], 2)})",
            num(fl["heldout"]["det_2"], 2),
            f"{fl['fa_per_year']:.1f}",
        ])
    T.write(
        "table_matched_fa_real.tex",
        label="tab:matched_fa_real",
        sources=src,
        display="point estimates on RKI & Influenza validation splits",
        caption=(
            r"Operating-frontier comparison on RKI (daily, 50 onsets) and Influenza (weekly, 41 onsets) with "
            r"Calendar ON. For RKI: 14-day detection, outside-event FAR, false alarms/panel-yr, total alarms/panel-yr "
            r"(label-free burden), episode precision/recall within $\pm 7$\,days, and quiet-cell FAR (mean quiet FDP) at "
            r"$L\ge 60$ calendar days. For Influenza: 2-week detection and false alarms/panel-yr."
        ),
        colspec="lcccccccc",
        header=[
            r"& \multicolumn{6}{c}{RKI COVID-19 (validation)} & \multicolumn{2}{c}{Influenza} \\",
            r"\cmidrule(lr){2-7}\cmidrule(lr){8-9}",
            r"Procedure & det$_{14}$ & FAR & FA/yr & Tot/yr & Ep P/R & Quiet$_{60}$ FAR (FDP) & det$_2$ & FA/yr",
        ],
        rows=rows,
        size=r"\footnotesize",
        tabcolsep="2.8pt",
    )


def table_conditional_audit(T, ca: dict, src) -> None:
    """Two clean tables: M2 realised conditional phi & E[e|F] audit + M3 semi-synthetic nulls."""
    m2 = ca["realised_phi_audit"]
    rows_a = []
    for r_k, lbl in [("r2", "$r=2$"), ("r5", "$r=5$"), ("r20", "$r=20$")]:
        d = m2[r_k]
        rows_a.append([
            lbl,
            f"[{d['phi_q05']:.2f}, {d['phi_q50']:.2f}, {d['phi_q95']:.2f}]",
            f"{d['phi_band_hi']:.3f}",
            f"{100*d['share_above_phi_hi']:.1f}\\% ({d['max_streak_above_hi']:.0f}d)",
            f"{d['cond_Ee_q50']:.3f} ({100*d['cond_Ee_share_gt1']:.1f}\\%)",
            f"{d['cond_TA_q50']:.3f} ({100*d['cond_TA_share_gt1']:.1f}\\%)",
            pct(d["fwer"], 2),
        ])
    T.write(
        "table_realised_phi.tex",
        label="tab:realised_phi",
        sources=src,
        display="mean over 30 Monte Carlo replicates per cell",
        caption=(
            r"Realised conditional discrepancy $\varphi_{i,s}=\mu_{\mathrm{true}}/\hat\mu_{\Delta X}$ and "
            r"exact conditional expectations given realised reporting histories (fixed $\varphi_{i,s}$, not "
            r"Gamma-averaged; $K=16$, 30 wave-free replicates per dispersion level)."
        ),
        colspec="lcccccc",
        header=[
            r"$r$ & $\varphi$ [5, 50, 95\%] & Mean $\phi_U$ & $>\phi_U$ (max streak) & $\mathbb{E}[e\mid\mathcal{F}]$ q50 ($>1$) & $\mathbb{E}[T]/A$ q50 ($>1$) & Sim FWER (\%)"
        ],
        rows=rows_a,
        size=r"\footnotesize",
        tabcolsep="3.2pt",
    )

    m3 = ca["semisynthetic_nulls"]
    rows_b = []
    for ck, c_lbl in [
        ("shared_frailty_K16", r"Shared cross-state frailty ($K=16$)"),
        ("shared_frailty_K50", r"Shared cross-state frailty ($K=50$)"),
        ("ar1_drift_K16", r"AR(1) stochastic log-drift ($K=16$)"),
        ("ar1_drift_K50", r"AR(1) stochastic log-drift ($K=50$)"),
    ]:
        s = m3[ck]
        rows_b.append([
            c_lbl,
            pct(s["SB-DEVA-R v2"]["panel_fwer"], 2),
            pct(s["e-d-BH (beta=0.01)"]["panel_fwer"], 2),
            pct(s["SR-e-detector"]["panel_fwer"], 2),
            pct(s["B4_cal"]["panel_fwer"], 2),
            pct(s["B7_cal"]["panel_fwer"], 2),
            pct(s["B8_cal"]["panel_fwer"], 2),
        ])
    T.write(
        "table_semisynthetic_nulls.tex",
        label="tab:semisynthetic",
        sources=src,
        display="mean over 30 Monte Carlo replicates per scenario",
        caption=(
            r"Per-day panel FWER (\%) under semi-synthetic non-stationary and dependent null stress ($r=5$, 30 "
            r"replicates): common cross-state frailty $G_{\mathrm{shared}}\sim\mathrm{Gamma}(5,1/5)$ and "
            r"per-stream AR(1) stochastic log-baseline drift ($\rho=0.95$, innovation SD $0.08$). All classical "
            r"comparators use Calendar ON."
        ),
        colspec="lcccccc",
        header=[r"Null stress scenario & SB-DEVA-R & e-d-BH (0.01) & SR e-det. & B4 (Cal ON) & B7 (Cal ON) & B8 (Cal ON)"],
        rows=rows_b,
        size=r"\footnotesize",
        tabcolsep="3.2pt",
    )


def fig_matched_frontier(out, ff: dict, probs: list[str]) -> str:
    """Multi-panel figure: K=50 mixed-panel det14 vs realized FDR_s (a-c) + RKI & Influenza det vs FA/yr (d-e)."""
    fig, axes = plt.subplots(2, 3, figsize=(st.COL2, 4.4), constrained_layout=True)
    c_edbh = "#1B7837"
    styles = [
        ("SB-DEVA-R v2", "SB-DEVA-R (v2)", st.color("SB-DEVA-R v2"), "-", "o", 2.0),
        ("e-d-BH", "Restarted e-d-BH", c_edbh, "-", "s", 2.0),
        ("SR-e-detector", "SR e-detector", st.color("SR-e-detector"), "--", "<", 1.7),
        ("B4_cal", "B4 (Cal ON)", st.color("B4_farrington"), ":", "v", 1.5),
        ("B5_cal", "B5 (Cal ON)", st.color("B5_nbexc"), ":", "P", 1.4),
        ("B7_cal", "B7 (Cal ON)", st.color("B7_prov_bh"), "-.", "^", 1.4),
        ("B8_cal", "B8 (Cal ON)", st.color("B8_bayes_nowcast"), "-.", "D", 1.5),
    ]
    mp = ff["mixed_panels"]
    for idx, (cell, ttl) in enumerate([
        ("r2_k0_80", "(a) Mixed panel, r = 2"),
        ("r5_k0_80", "(b) Mixed panel, r = 5"),
        ("r20_k0_80", "(c) Mixed panel, r = 20"),
    ]):
        ax = axes[0, idx]
        fr = mp[cell]["frontier"]
        for k, lab, col, ls, mk, lw in styles:
            pts = sorted(fr[k], key=lambda x: x["fdr"])
            xs = [100.0 * p["fdr"] for p in pts]
            ys = [p["det_14"] for p in pts]
            ax.plot(xs, ys, color=col, ls=ls, marker=mk, ms=3.5, lw=lw, label=lab)
        ax.axvline(4.0, color="#666666", ls="--", lw=0.9)
        ax.set_xlim(0.0, 20.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(ttl)
        ax.set_xlabel(r"Realized $\mathrm{FDR}_s$ (%)")
        if idx == 0:
            ax.set_ylabel(r"14-day detection (Alt det$_{14}$)")

    # Bottom row: (d) RKI validation det14 vs FA/yr, (e) Influenza det2 vs FA/yr, (f) Legend / summary
    for idx, (pname, hkey, ttl, xlim) in enumerate([
        ("RKI", "det_14", "(d) RKI validation", (0.0, 45.0)),
        ("Influenza", "det_2", "(e) Influenza validation", (0.0, 6.0)),
    ]):
        ax = axes[1, idx]
        fr = ff["real_panels"][pname]["frontiers"]
        for k, lab, col, ls, mk, lw in styles:
            pts = sorted(fr[k], key=lambda x: x["fa_per_year"])
            xs = [p["fa_per_year"] for p in pts]
            ys = [p["heldout"][hkey] for p in pts]
            ax.plot(xs, ys, color=col, ls=ls, marker=mk, ms=3.5, lw=lw, label=lab)
        ax.set_xlim(*xlim)
        ax.set_ylim(0.0, 0.90)
        ax.set_title(ttl)
        ax.set_xlabel("False alarms per panel-year")
        ax.set_ylabel("Validation detection")

    ax_leg = axes[1, 2]
    ax_leg.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc="center", frameon=False, fontsize=7.5)
    ax_leg.set_title("(f) Methods & frontiers")
    st.save(fig, out, "fig_matched_frontier", probs)
    return "fig_matched_frontier.pdf"


def fig_factorial_weekday(out, diag: dict, ff: dict, probs: list[str]) -> str:
    """2-panel weekday calendar figure: (a) RKI arrivals/day; (b) 2xN open-day Tue vs Wed-Sat FAR."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(st.COL2, 2.55), constrained_layout=True)
    wd_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    arr_ho = diag["arrivals_by_weekday"]["heldout"]
    vals = [arr_ho[w]["clipped_per_state_day"] for w in wd_names]
    cols = ["#C9C9C9" if w in ("Mon", "Sun") else "#2F5D9A" for w in wd_names]
    ax1.bar(wd_names, vals, color=cols, edgecolor="#333333", lw=0.6)
    ax1.set_title("(a) RKI arrivals by reporting weekday")
    ax1.set_ylabel("Mean arrivals / state-day")

    rki_f = ff["real_panels"]["RKI"]["factorial"]
    ms = [
        ("B7_prov_bh", "B7"),
        ("B4_farrington", "B4"),
        ("B8_bayes_nowcast", "B8"),
        ("SB-DEVA-R v2", "SB-DEVA"),
        ("e-d-BH (beta=0.01)", "e-d-BH"),
    ]
    x = np.arange(len(ms))
    tue_off = [100.0 * rki_f["cal_off"][m]["heldout_far_by_weekday"]["1"]["far"] for m, _ in ms]
    tue_on = [100.0 * rki_f["cal_on"][m]["heldout_far_by_weekday"]["1"]["far"] for m, _ in ms]
    w = 0.36
    ax2.bar(x - w / 2, tue_off, width=w, color="#D99A9A", edgecolor="#333333", lw=0.6, label="Calendar OFF (Tue FAR)")
    ax2.bar(x + w / 2, tue_on, width=w, color="#1B7837", edgecolor="#333333", lw=0.6, label="Calendar ON (Tue FAR)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lab for _, lab in ms])
    ax2.set_title("(b) Tuesday backlog FAR: Calendar OFF vs ON")
    ax2.set_ylabel("Tuesday FAR (%)")
    ax2.legend(loc="upper right", frameon=False, fontsize=7.0)
    st.save(fig, out, "fig_factorial_weekday", probs)
    return "fig_factorial_weekday.pdf"
