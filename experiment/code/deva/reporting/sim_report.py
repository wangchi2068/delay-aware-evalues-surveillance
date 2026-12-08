"""Tables and figures of the simulation experiments E1 (null grid), E2 (stress + band frontier), E3 (S1-S9)."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from . import style as st
from .latex import esc, num, pct, pct_se

R_GRID = (1, 2, 5, 10, 20)
SIM_DESC = {"S2": "Reference (empirical RKI delay)", "S3": r"Fast reporting ($\approx$50\% at lag 0)",
            "S4": r"Slow reporting ($\approx$10\% at lag 0)", "S5": r"No reporting delay ($\pi\equiv 1$)",
            "S6": r"+20\% reporting shift at 60\% of series", "S7": "50-stream panel",
            "S8": "Small counts (2--20/day)", "S9": r"Strong overdispersion ($r=2$)"}
# Pre-declared core comparison; everything else goes to the supplementary tables.
CORE_NULL = ["SB-DEVA-R v2", "SB-DEVA-R legacy", "e-LOND", "SR-e-detector", "e-process-eBH",
             "B7_prov_bh", "B8_bayes_nowcast", "B4_farrington", "B5_nbexc"]
SUPP_NULL = ["B3_cusum", "B4_Agg", "B6_nowcast_cusum"]
CORE_SIM = ["SB-DEVA-R v2", "SB-DEVA-R legacy", "B7_prov_bh", "B8_bayes_nowcast", "B4_farrington", "B5_nbexc", "e-LOND"]


def _g(d: dict, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


# ----------------------------------------------------------------------------------------------- E1 tables
def tables_null_grid(T, e1: dict, src) -> None:
    cells = e1["cells"]
    reps = e1.get("reps")
    for K, name, label, extra in ((16, "table_null_grid.tex", "tab:null_grid", ""),
                                  (50, "table_null_grid_k50.tex", "tab:null_grid_k50", " ($K=50$ streams)")):
        rows = []
        for m in CORE_NULL + ["MID"] + SUPP_NULL:
            if m == "MID":
                rows.append("MID")
                continue
            r = [esc(st.label(m))]
            for rr in R_GRID:
                c = _g(cells, f"K{K}_r{rr}", m, default={})
                r.append(pct_se(c.get("panel_fwer"), c.get("panel_fwer_se")))
            rows.append(r)
        cap = ("Wave-free null grid: per-day familywise error rate (\\%, Monte Carlo SE in "
               f"brackets) over {reps} replicates per cell, by shape parameter $r$ of the reference-date "
               "frailty. Classical comparators use thresholds calibrated on S2 for outbreak power and "
               "are not designed for a 5\\% global-null FWER. Rows below the rule are secondary comparators.") if K == 16 else (
               "Wave-free null grid with $K=50$ streams; layout and settings (classical thresholds calibrated on S2, not for 5\\% null FWER) as in Table~\\ref{tab:null_grid}.")
        T.write(name, label=label, sources=src, seeds=f"1000 + rep, {reps} replicates per cell", n_seeds=reps,
                caption=cap,
                colspec="l" + "c" * len(R_GRID),
                header=["Method & " + " & ".join(f"$r={rr}$" for rr in R_GRID)], rows=rows, size=r"\footnotesize")
    # diagnostics of the e-value methods
    rows = []
    for K in (16, 50):
        for m in ("SB-DEVA-R v2", "SB-DEVA-R legacy"):
            for rr in R_GRID:
                c = _g(cells, f"K{K}_r{rr}", m, default={})
                d = _g(cells, f"K{K}_r{rr}", "_r1_diag", default={})
                arl = _g(c, "null_arl", "renewal_arl")
                rows.append([str(K), esc(st.label(m)), str(rr), num(c.get("mean_e_step"), 3),
                             num(c.get("mean_T_over_A"), 3), num(c.get("fa_per_year"), 1),
                             num(arl, 1) if arl is not None else "--",
                             f"{100 * d['rel_bias_median']:+.1f}" if d.get("rel_bias_median") is not None else "--",
                             pct(d.get("share_lower_clip"), 1), pct(d.get("share_upper_clip"), 1)])
            rows.append("MID")
    rows = rows[:-1]
    T.write("table_null_diagnostics.tex", label="tab:null_diag", sources=src, seeds=f"1000 + rep, {reps} replicates", n_seeds=reps,
            caption=("Null-grid calibration diagnostics: mean robust step e-value $\\mathbb{E}[e^{\\mathrm{rob}}]$, "
                     "mean boosted test statistic relative to the recursion budget $\\mathbb{E}[T(bAe)]/A$, false "
                     "alarms per year (panel), renewal null ARL in days, and the median relative bias (\\%) and lower/"
                     "upper clip shares (\\%) of $\\hat r_1$."),
            colspec="cllccccccc",
            header=[r"$K$ & Method & $r$ & $\mathbb{E}[e^{\mathrm{rob}}]$ & $\mathbb{E}[T]/A$ & FA/yr & ARL & "
                    r"$\hat r_1$ bias & clip$_{\mathrm{lo}}$ & clip$_{\mathrm{hi}}$"],
            rows=rows, size=r"\scriptsize")
    # online / anytime comparators: false alarms per year and null ARL
    rows = []
    for m in CORE_NULL + SUPP_NULL:
        r = [esc(st.label(m))]
        for rr in (2, 5, 20):
            c = _g(cells, f"K16_r{rr}", m, default={})
            arl = _g(c, "null_arl", "renewal_arl")
            r += [num(c.get("fa_per_year"), 1), num(arl, 1) if arl is not None else "--"]
        rows.append(r)
    T.write("table_null_far_arl.tex", label="tab:null_far_arl", sources=src, seeds=f"1000 + rep, {reps} replicates", n_seeds=reps,
            caption=("False alarms per year (whole panel) and renewal null ARL (days between alarms on the panel) "
                     "under the wave-free null, $K=16$."),
            colspec="l" + "cc" * 3,
            header=[r"& \multicolumn{2}{c}{$r=2$} & \multicolumn{2}{c}{$r=5$} & \multicolumn{2}{c}{$r=20$}",
                    r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
                    "Method & FA/yr & ARL & FA/yr & ARL & FA/yr & ARL"],
            rows=rows, size=r"\footnotesize")


# ----------------------------------------------------------------------------------------------- E1 figure
def fig_null_grid(out, e1: dict, probs) -> str:
    cells = e1["cells"]
    meths = ["SB-DEVA-R v2", "SB-DEVA-R legacy", "e-LOND", "SR-e-detector", "B7_prov_bh", "B8_bayes_nowcast",
             "B4_farrington", "B5_nbexc"]
    fig, axes = plt.subplots(2, 2, figsize=(st.COL2, 5.4), constrained_layout=True)
    for j, K in enumerate((16, 50)):
        ax = axes[0, j]
        for m in meths:
            y = [_g(cells, f"K{K}_r{r}", m, "panel_fwer", default=np.nan) * 100 for r in R_GRID]
            ax.plot(R_GRID, y, marker=st.MARKERS.get(m, "o"), color=st.color(m), label=st.label(m),
                    lw=1.8 if m == "SB-DEVA-R v2" else 1.0, zorder=5 if m == "SB-DEVA-R v2" else 3)
        ax.axhline(5.0, color="black", ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1.0, linscale=0.6)
        ax.set_ylim(-0.05, 100)
        ax.set_yticks([0, 1, 5, 10, 50, 100])
        ax.set_yticklabels(["0", "1", "5", "10", "50", "100"])
        ax.set_xticks(R_GRID)
        ax.set_xticklabels([str(r) for r in R_GRID])
        ax.set_ylabel("Per-day FWER (%, symlog scale)")
        st.panel(ax, "ab"[j], f"Frailty shape r (K = {K})")
    for j, (key, lab) in enumerate((("mean_e_step", r"Mean robust e-value $E[e^{rob}]$"),
                                    ("mean_T_over_A", r"Mean $E[T(bAe)]/A$"))):
        ax = axes[1, j]
        for K, ls in ((16, "-"), (50, ":")):
            for m in ("SB-DEVA-R v2", "SB-DEVA-R legacy"):
                y = [_g(cells, f"K{K}_r{r}", m, key, default=np.nan) for r in R_GRID]
                ax.plot(R_GRID, y, marker=st.MARKERS[m], color=st.color(m), ls=ls, label=f"{st.label(m)}, K = {K}")
        ax.axhline(1.0, color="black", ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        if key == "mean_e_step":
            ax.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=12))
            ax.yaxis.set_major_formatter(mticker.LogFormatterSciNotation())
        else:
            lo, hi = ax.get_ylim()
            ticks = [t for t in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10) if lo <= t <= hi]
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xticks(R_GRID)
        ax.set_xticklabels([str(r) for r in R_GRID])
        ax.set_ylabel(lab)
        st.panel(ax, "cd"[j], "Frailty shape r")
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="black", ls="--", lw=0.8))
    l.append("5% / budget 1")
    fig.legend(h, l, loc="outside upper center", ncol=5)
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h2, l2, loc="outside lower center", ncol=4)
    st.save(fig, out, "fig_02_null_grid", probs)
    return "fig_02_null_grid.pdf"


# ----------------------------------------------------------------------------------------------- E3
def tables_simulation(T, e3: dict, src) -> None:
    sc = e3["scenarios"]
    names = [s for s in ("S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9") if s in sc]
    reps = sc["S2"].get("reps")
    rows = []
    for s in names:
        r = [s, SIM_DESC.get(s, esc(sc[s]["desc"]))]
        for m in CORE_SIM:
            c = _g(sc, s, "methods", m, default={})
            r.append(f"{num(c.get('det_14'), 2)} ({pct(c.get('fdp'), 1)})" if c else "--")
        rows.append(r)
    rows.append("MID")
    for s, lab in (("S1", "S1 null, own calibration"), ("S1_at_S2_cal", "S1 null, S2 calibration")):
        if s in sc:
            r = [s.replace("_at_S2_cal", "$^\\ast$"), esc(lab) + " (FWER \\%)"]
            for m in CORE_SIM:
                c = _g(sc, s, "methods", m, default={})
                r.append(pct(c.get("panel_fwer"), 2) if c else "--")
            rows.append(r)
    T.write("table_simulation.tex", label="tab:simulation", sources=src, star=True,
            seeds=f"1000 (idx + 1) + rep, {reps} replicates per scenario", n_seeds=reps,
            caption=(f"Simulation scenarios S1--S9 ({reps} replicates each): 14-day detection probability with the "
                     "alarm-level false discovery proportion (\\%) in brackets; for the null scenario S1 the per-day "
                     "FWER (\\%). Classical comparators are calibrated per scenario on separate replicates "
                     "(S1$^\\ast$: S2 thresholds). Column labels: v2 = SB-DEVA-R v2, v1 = SB-DEVA-R v1, "
                     "B4 = Farrington-type, B5 = NB-exceedance, B7 = provisional-ratio BH, B8 = Bayesian nowcast + BH."),
            colspec="ll" + "c" * len(CORE_SIM),
            header=["& Scenario & " + " & ".join(esc(st.short(m)) for m in CORE_SIM)],
            rows=rows, size=r"\scriptsize")
    # supplementary: every method, det14 and FDP
    all_m = list(_g(sc, "S2", "methods", default={}).keys())
    rows = []
    for m in all_m:
        r = [esc(st.label(m))]
        for s in names:
            c = _g(sc, s, "methods", m, default={})
            r.append(f"{num(c.get('det_14'), 2)} ({pct(c.get('fdp'), 1)})" if c else "--")
        rows.append(r)
    T.write("table_simulation_supp.tex", label="tab:simulation_supp", sources=src, star=True,
            seeds=f"{reps} replicates per scenario", n_seeds=reps,
            caption="All methods in S2--S9: 14-day detection probability (alarm-level FDP, \\%).",
            colspec="l" + "c" * len(names), header=["Method & " + " & ".join(names)], rows=rows, size=r"\scriptsize")


def fig_simulation(out, e3: dict, probs) -> str:
    sc = e3["scenarios"]
    fig, axes = plt.subplots(1, 2, figsize=(st.COL2, 3.9), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    y = np.arange(len(CORE_SIM))
    h = 0.38
    for k, (s, colr) in enumerate((("S2", "#7EA6D9"), ("S8", "#9BCB9F"))):
        det = [_g(sc, s, "methods", m, "det_14", default=np.nan) for m in CORE_SIM]
        ax.barh(y + (k - 0.5) * h, det, height=h, color=colr, edgecolor="#4D4D4D", lw=0.4,
                label={"S2": "S2 reference (3-150/day)", "S8": "S8 small counts (2-20/day)"}[s])
        for yi, (d, m) in enumerate(zip(det, CORE_SIM)):
            f = _g(sc, s, "methods", m, "fdp", default=np.nan)
            ax.text(d + 0.01, yi + (k - 0.5) * h, f"{d:.2f} ({100 * f:.1f}%)", va="center", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels([st.label(m) for m in CORE_SIM])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.32)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    st.panel(ax, "a", "14-day detection probability (alarm-level FDP)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax = axes[1]
    scen = [("S5", "none"), ("S3", "fast"), ("S2", "ref."), ("S4", "slow"), ("S6", "shift")]
    scen = [x for x in scen if x[0] in sc]
    xm = ["SB-DEVA-R v2", "SB-DEVA-R legacy", "B7_prov_bh", "B8_bayes_nowcast", "B4_farrington"]
    x = np.arange(len(scen))
    w = 0.16
    for k, m in enumerate(xm):
        v = [_g(sc, s, "methods", m, "det_14", default=np.nan) for s, _ in scen]
        ax.bar(x + (k - 2) * w, v, width=w, color=st.color(m), edgecolor="#4D4D4D", lw=0.4, label=st.label(m))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n{l}" for s, l in scen])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("14-day detection probability")
    st.panel(ax, "b", "Reporting-delay scenario")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    st.save(fig, out, "fig_03_sim_det_fdp", probs)
    return "fig_03_sim_det_fdp.pdf"


# ----------------------------------------------------------------------------------------------- E2
STRESS_LABEL = {"S10_closure_null": "S10 closure, null", "S10_closure": "S10 closure + backlog",
                "S11a_delay_drift_up": "S11a completeness drift +20%", "S11b_delay_drift_down": "S11b completeness drift \u221220%",
                "S12a_baseline_trend": "S12a baseline trend \u00d71.5, null", "S12b_baseline_step": "S12b baseline step \u00d71.3, null",
                "S13_strong_frailty": "S13 strong frailty r = 2", "S14_sharp_waves": "S14 sharp short waves"}
STRESS_M = ["SB-DEVA-R v2", "SB-DEVA-R legacy", "B7_prov_bh", "B8_bayes_nowcast", "B4_farrington", "B5_nbexc", "e-LOND"]


def tables_stress(T, e2: dict, src) -> None:
    sc = e2["scenarios"]
    reps = _g(sc, "S10_closure", "methods", "SB-DEVA-R v2", "n_reps")
    rows = []
    for s, lab in STRESS_LABEL.items():
        if s not in sc:
            continue
        null = "det_14" not in _g(sc, s, "methods", "SB-DEVA-R v2", default={})
        r = [esc(lab), "FWER" if null else "det$_{14}$ (FDP)"]
        for m in STRESS_M:
            c = _g(sc, s, "methods", m, default={})
            if not c:
                r.append("--")
            elif null:
                v = max(c.get("panel_fwer", 0.0), c.get("panel_fwer_open", 0.0)) if "panel_fwer_open" in c else c.get("panel_fwer")
                r.append(pct(v, 2))
            else:
                r.append(f"{num(c.get('det_14'), 2)} ({pct(c.get('fdp'), 1)})")
        rows.append(r)
    T.write("table_stress.tex", label="tab:stress", sources=src, star=True, seeds=f"600000 + 10000 j + rep, {reps} replicates",
            n_seeds=reps,
            caption=(f"Stress scenarios S10--S14 ({reps} replicates each). Null scenarios: per-day FWER (\\%; for "
                     "S10 the larger of the all-day and open-day rates). Scenarios with outbreaks: 14-day detection "
                     "probability (alarm-level FDP, \\%). Column labels as in Table~\\ref{tab:simulation}."),
            colspec="ll" + "c" * len(STRESS_M),
            header=["Scenario & Metric & " + " & ".join(esc(st.short(m)) for m in STRESS_M)],
            rows=rows, size=r"\scriptsize")


Q_GRID = ("q0.75", "q0.80", "q0.85", "q0.90", "q0.95")


def tables_band_frontier(T, e2: dict, rki: dict | None, src) -> None:
    fr = e2["band_frontier"]
    rk = {round(r["q_U"], 2): r for r in (rki or {}).get("band_frontier", [])}
    rows = []
    for q in Q_GRID:
        qv = float(q[1:])
        r = [f"{qv:.2f}"]
        for cn in ("null_r20", "null_r5", "null_r2"):
            c = _g(fr, cn, q, default={})
            r.append(pct_se(c.get("panel_fwer"), c.get("panel_fwer_se")))
        for cn in ("S2", "S8"):
            r.append(num(_g(fr, cn, q, "det_14"), 3))
        x = rk.get(round(qv, 2))
        r += [num(_g(x, "dev", "det_14"), 3), pct(_g(x, "dev", "far_outside"), 2),
              num(_g(x, "heldout", "det_14"), 3), pct(_g(x, "heldout", "far_outside"), 2)] if x else ["--"] * 4
        rows.append(r)
    reps = _g(fr, "S2", "q0.75", "n_reps")
    T.write("table_band_frontier.tex", label="tab:band_frontier", sources=src, star=True,
            seeds=f"650000 + 10000 j + rep, {reps} replicates per cell", n_seeds=reps,
            caption=("One-step ratio band frontier: upper quantile $q_U$ of the pooled one-step ratio "
                     "($q_L = 1-q_U$). Simulated per-day FWER (\\%, SE) under the wave-free null, 14-day detection in "
                     "S2 and S8, and RKI 14-day detection and outside-event FAR (\\%) on the development and held-out "
                     "splits. The primary configuration ($q_U=0.75$) was selected on simulated and development data "
                     "only; the held-out columns are reported and were not used for selection."),
            colspec="l" + "c" * 9,
            header=[r"& \multicolumn{3}{c}{Null FWER} & \multicolumn{2}{c}{det$_{14}$} & \multicolumn{2}{c}{RKI dev} & \multicolumn{2}{c}{RKI held-out}",
                    r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
                    r"$q_U$ & $r=20$ & $r=5$ & $r=2$ & S2 & S8 & det$_{14}$ & FAR & det$_{14}$ & FAR"],
            rows=rows, size=r"\scriptsize")


def fig_band_frontier(out, e2: dict, rki: dict | None, probs) -> str:
    fr = e2["band_frontier"]
    qs = [float(q[1:]) for q in Q_GRID]
    rk = {round(r["q_U"], 2): r for r in (rki or {}).get("band_frontier", [])}
    fig, axes = plt.subplots(1, 3, figsize=(st.COL2, 2.9), constrained_layout=True)
    ax = axes[0]
    for cn, lab, mk in (("null_r20", "r = 20", "o"), ("null_r5", "r = 5", "s"), ("null_r2", "r = 2", "^")):
        y = [100 * _g(fr, cn, q, "panel_fwer", default=np.nan) for q in Q_GRID]
        e = [100 * _g(fr, cn, q, "panel_fwer_se", default=0.0) for q in Q_GRID]
        ax.errorbar(qs, y, yerr=e, marker=mk, capsize=2, label=lab, color={"o": "#2F5D9A", "s": "#5E9C9F", "^": "#D99A9A"}[mk])
    ax.axhline(5.0, color="black", ls="--", lw=0.8)
    top = max([100 * _g(fr, cn, q, "panel_fwer", default=0.0) for cn in ("null_r20", "null_r5", "null_r2") for q in Q_GRID])
    ax.set_ylim(0, max(6.0, top + 1.0))
    ax.set_ylabel("Simulated null per-day FWER (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    st.panel(ax, "a", r"Band quantile $q_U$")
    ax = axes[1]
    for cn, lab, mk, c in (("S2", "S2 simulated", "o", "#7EA6D9"), ("S8", "S8 simulated", "s", "#9BCB9F")):
        ax.plot(qs, [_g(fr, cn, q, "det_14", default=np.nan) for q in Q_GRID], marker=mk, color=c, label=lab)
    if rk:
        ax.plot(qs, [_g(rk.get(round(q, 2)), "dev", "det_14", default=np.nan) for q in qs], marker="D", color="#C9B48A", label="RKI development")
        ax.plot(qs, [_g(rk.get(round(q, 2)), "heldout", "det_14", default=np.nan) for q in qs], marker="D", color="#8C6D5A",
                ls="--", label="RKI held-out")
    ax.set_ylim(0, 1)
    ax.set_ylabel("14-day detection probability")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    st.panel(ax, "b", r"Band quantile $q_U$")
    ax = axes[2]
    if rk:
        for split, mk, ls in (("dev", "o", "-"), ("heldout", "s", "--")):
            x = [100 * _g(rk.get(round(q, 2)), split, "far_outside", default=np.nan) for q in qs]
            yv = [_g(rk.get(round(q, 2)), split, "det_14", default=np.nan) for q in qs]
            ax.plot(x, yv, marker=mk, ls=ls, color="#2F5D9A" if split == "dev" else "#8C6D5A",
                    label="RKI development" if split == "dev" else "RKI held-out")
            for q, xi, yi in zip(qs, x, yv):
                if split == "dev" and q in (0.75, 0.95):
                    ax.annotate(f"q = {q:.2f}", (xi, yi), textcoords="offset points", xytext=(4, -9), fontsize=7)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("14-day detection probability")
    st.panel(ax, "c", "Outside-event FAR (%)")
    st.save(fig, out, "fig_07_band_frontier", probs)
    return "fig_07_band_frontier.pdf"


def table_baseline_h1(T, h1_data: dict, src) -> None:
    sig = h1_data["wavefree_baseline_error"]
    grid = h1_data["h1_audit_grid"]
    by_key = {(int(round(r["r_true"])), r["sigma_regime"], round(r["delta_bias"], 2)): r for r in grid}
    rows = []
    for rr in (1, 2, 5, 10, 20):
        sd = sig[str(rr)]
        r_m = [str(rr), num(sd["sigma_est"], 3), num(sd["remark_4_1_limit"], 4),
               f"{sd['c11_stress_to_measured_ratio']:.2f}$\\times$"]
        for d_b in (0.63, 1.00, 1.15, 1.30):
            cell = by_key.get((rr, "measured_35d", d_b), {})
            k, n = cell.get("k_viol", 0), cell.get("n_draws", 500)
            r_m.append(f"{k}/{n} [{100*cell.get('ci95_lo', 0):.1f}, {100*cell.get('ci95_hi', 0):.1f}]\\%")
        st_cell = by_key.get((rr, "stress_inv_sqrt_r", 1.00), {})
        r_m.append(f"{st_cell.get('k_viol', 0)}/{st_cell.get('n_draws', 500)}")
        rows.append(r_m)
    T.write("table_baseline_h1_grid.tex", label="tab:baseline_h1_grid", sources=src, star=True,
            display="counts and 95% Clopper-Pearson intervals",
            caption=("Two-parameter baseline-error and conditional validity (H1) audit across 500 draws per cell, on the "
                     "RKI-calibrated band $[0.650, 1.037]$. Column 2 is the wave-free 35-day estimator's relative error SD "
                     "$\\sigma_{\\mathrm{est}}$; column 3 is the Remark~\\ref{rem:buffer} second-moment bound "
                     "$(1-\\kappa)/(r+\\kappa)$ (where $\\sigma_{\\mathrm{est}}^2$ is smaller at every $r$); column 4 is the ratio "
                     "$r^{-1/2}/\\sigma_{\\mathrm{est}}$ between the $r^{-1/2}$ stress scale and the measured dispersion. "
                     "The remaining columns give conditional violation counts $k/500$ (\\%; exact 95\\% Clopper--Pearson CI) across the "
                     "mean-bias factor $\\delta_{\\mathrm{bias}}$ under measured $\\sigma_{\\mathrm{est}}$, plus one column at the "
                     "$r^{-1/2}$ stress scale. A violation is one conditioning history in which the conditional expectation of "
                     "the step e-value given $\\mathcal{F}_{s-1}$ exceeds one, i.e.\\ one failure of (H1) as used in "
                     "Proposition~\\ref{prop:finite}. In this audit $\\delta_{\\mathrm{bias}}$ is a prediction-time shift: the conditioning "
                     "history is drawn at the reference mean and $\\delta_{\\mathrm{bias}}$ multiplies only the future mean, so the "
                     "column is not sustained underestimation by the estimator. The final column uses the same band as the rest of "
                     "the table, not the $[0.9,1.1]$ band of C11, so it is not a reproduction of C11."),
            colspec="lcccccccc",
            header=[r"$r$ & $\sigma_{\mathrm{est}}$ & Rem.~4.1 & $r^{-1/2}/\sigma_{\mathrm{est}}$ & "
                    r"$\delta=0.63$ & $\delta=1.00$ & $\delta=1.15$ & $\delta=1.30$ & $r^{-1/2}$ stress ($\delta=1$)"],
            rows=rows, size=r"\scriptsize", tabcolsep="2.5pt")


def table_mixed_panel(T, mp: dict, src) -> None:
    mixed = mp["mixed_panel"]
    # B4-Agg is included because it is the strongest classical comparator in this grid and the
    # narrative refers to its excess, so it has to be visible in the table.
    methods = [
        ("SB-DEVA-R v2", "SB-DEVA-R v2"),
        ("SB-DEVA-R legacy", "SB-DEVA-R v1"),
        ("e-d-BH (beta=0.005)", r"e-d-BH ($\beta=0.005$)"),
        ("e-d-BH (beta=0.01)", r"e-d-BH ($\beta=0.01$)"),
        ("SR-e-detector", "SR e-detector"),
        ("B7_prov_bh", "B7 provisional-ratio BH"),
        ("B8_bayes_nowcast", "B8 Bayesian nowcast + BH"),
        ("B4_farrington", "B4 Farrington-type"),
        ("B4_Agg", "B4-Agg (aggregated)"),
        ("B5_nbexc", r"B5 NB-exceedance (2$\times$ var)"),
    ]
    # All nine cells (three dispersions x three null fractions), so the table matches the
    # nine-cell range quoted in the text instead of a five-cell subset.
    rows = []
    for r_true in (2.0, 5.0, 20.0):
        for k0_frac in (0.50, 0.80, 0.95):
            cname = f"r{int(r_true)}_k0_{int(round(k0_frac * 100))}"
            cd = mixed.get(cname)
            if not cd:
                continue
            target_s = f"$r={int(r_true)}$, $K_0/K={k0_frac:.2f}$"
            rows.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{target_s} (target $\\alpha K_0/K = {100*cd['alpha_k0_over_K']:.2f}\\%$)}}}} \\\\")
            ms = cd["methods"]
            for m, lbl in methods:
                if m not in ms:
                    continue
                v = ms[m]
                det = num(v["det_14"], 2) if v.get("det_14_se") is None else f"{v['det_14']:.2f} ({v['det_14_se']:.2f})"
                rows.append([lbl, pct_se(v["per_day_fdr_dgp"], v["per_day_fdr_se"]), pct(v["null_fwer"], 2),
                             f"{v['eop_open']:.4f}", num(v["fa_null_per_year"], 1), det])
            rows.append("MID")
    if rows and rows[-1] == "MID":
        rows.pop()
    T.write("table_mixed_panel.tex", label="tab:mixed_panel", sources=src, star=True,
            display="means and Monte Carlo SEs",
            caption=("All nine simulated mixed null/non-null panels ($K=50$ streams, 60 replicates per cell, "
                     "panel-level FDR target $\\alpha=0.05$): $K_0$ streams are strictly wave-free "
                     "under the data-generating process and $K-K_0$ streams contain four waves, testing Proposition~\\ref{prop:finite}(c) "
                     "with a non-random null set $\\mathcal{H}_0$. Columns: $\\mathrm{FDR}_s$ is the realized per-day false "
                     "discovery proportion over rejected streams (\\%), with Monte Carlo SE in brackets; "
                     "$\\mathcal{H}_0$ FWER is the per-day probability of at least one false alarm among the $K_0$ null "
                     "streams (\\%); EOP is the expected number of null false alarms per open reporting day; "
                     "null FA/yr extrapolates EOP to a 365-day panel-year; Alt det$_{14}$ is the probability of flagging an "
                     "outbreaking stream within 14 days of its onset. The per-block target $\\alpha K_0/K$ follows from "
                     "$\\alpha=0.05$ and the block's null fraction. Monte Carlo SEs of FDR$_s$ and Alt det$_{14}$ are in brackets. "
                     "The $K_0/K=0.80$ blocks use the same simulated panels (same seeds) as the matched-FDR frontier and "
                     "the recalibration table, so the three tables report one set of draws. None of these columns is a "
                     "live surveillance result; all are simulated."),
            colspec="lccccc",
            header=[r"Method & FDR$_s$ (\%) & $\mathcal{H}_0$ FWER (\%) & EOP & Null FA/yr & Alt det$_{14}$"],
            rows=rows, size=r"\scriptsize", longtable=True)
