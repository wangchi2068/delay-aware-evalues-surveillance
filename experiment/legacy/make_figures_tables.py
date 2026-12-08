"""Generate publication-quality PDF figures, LaTeX tables, and refreshed manifest.json."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT.parent / "paper"
FIG_DIR = PAPER_DIR / "figures"
TAB_DIR = PAPER_DIR / "tables"
RES_DIR = ROOT / "results"

# Palette from a shared palette file (not part of the repository)
C_NAVY = "#3F597D"
C_CORAL = "#D7502B"
C_BLUE = "#738CC3"
C_TEAL = "#7BADB1"
C_MAUVE = "#C48E9A"
C_LIGHT_BLUE = "#A3B2D8"
C_GRAY = "#6B7280"
C_AMBER = "#D97706"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

DISPLAY_NAMES = {
    "SB-DEVA-R": "SB-DEVA-R",
    "SB-DEVA-P": "SB-DEVA-P",
    "Seq-DEVA-R": "Seq-DEVA-R (unboosted)",
    "MS-DEVA-R": "MS-DEVA-R",
    "MS-DEVA-P": "MS-DEVA-P",
    "DEVA-1d-R": "DEVA-1d-R",
    "DEVA-1d-P": "DEVA-1d-P",
    "B1_naive": "B1 delay-naive",
    "B2_wait28": "B2 wait-28d",
    "B2_wait4w": "B2 wait-4w",
    "B3_cusum": "B3 CUSUM",
    "B4_strict": r"B4 Farrington-type ($\le 5\%$ dev)",
    "B4_001": r"B4 Farrington-type ($\alpha=0.001$)",
    "B4_relaxed": r"B4 Farrington-type ($\le 7\%$ dev)",
    "B4_Agg_strict": r"B4-Agg ($\le 5\%$ dev)",
    "B4_Agg_relaxed": r"B4-Agg ($\le 7\%$ dev)",
    "B5_bodaDelay": "B5 NB-exceedance (2x var)",
    "B6_nowcast_cusum": "B6 nowcast+CUSUM",
    "B7_prov_bh": "B7 prov-BH",
}


def _fmt_p(p: float) -> str:
    if p < 1e-3:
        if p == 0.0:
            return "$<10^{-6}$"
        exp = int(np.floor(np.log10(max(p, 1e-300))))
        mant = p / (10 ** exp)
        return f"${mant:.2f}\\times 10^{{{exp}}}$"
    return f"{p:.4f}"


def _fmt_sci(v: float) -> str:
    if v < 1000.0:
        return f"{v:.1f}"
    exp = int(np.floor(np.log10(v)))
    mant = v / (10 ** exp)
    return f"${mant:.2f}\\times 10^{{{exp}}}$"


def make_figures(rki: dict, flu: dict, sim: dict, sweep: list, arrs: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # fig_02_sim_det_fdp.pdf: (a) S2 vs S8 Det14 & FDP, (b) Delay severity
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), constrained_layout=True)

    ax = axes[0]
    m_keys = ["SB-DEVA-R", "SB-DEVA-P", "Seq-DEVA-R", "DEVA-1d-P", "B4_farrington", "B4_Agg", "B5_bodaDelay"]
    m_labs = ["SB-DEVA-R", "SB-DEVA-P", "Seq-DEVA-R", "DEVA-1d-P", "B4 Farrington-type", "B4-Agg", "B5 NB-exceedance (2x var)"]
    y_pos = np.arange(len(m_keys))
    h = 0.36
    s2_det = [sim["S2"]["methods"][k]["det_14"] for k in m_keys]
    s8_det = [sim["S8"]["methods"][k]["det_14"] for k in m_keys]
    s2_fdp = [sim["S2"]["methods"][k]["fdp"] for k in m_keys]
    s8_fdp = [sim["S8"]["methods"][k]["fdp"] for k in m_keys]

    ax.barh(y_pos - h / 2, s2_det, height=h, color=C_NAVY, label="S2 Reference (3-150/d)")
    ax.barh(y_pos + h / 2, s8_det, height=h, color=C_TEAL, label="S8 Small counts (2-20/d)")
    for idx, (v2, f2, v8, f8) in enumerate(zip(s2_det, s2_fdp, s8_det, s8_fdp)):
        ax.text(v2 + 0.012, idx - h / 2, f"{v2:.2f} ({f2:.2f})", va="center", fontsize=7.0, color=C_NAVY)
        ax.text(v8 + 0.012, idx + h / 2, f"{v8:.2f} ({f8:.2f})", va="center", fontsize=7.0, color="#3A6E72")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(m_labs)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.22)
    ax.set_xlabel("14-day detection probability (FDP in parentheses)")
    ax.set_title("(a) Reference vs. small-count simulation")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    ax = axes[1]
    delay_scens = [
        ("S5", "No delay\n(100% d0)"),
        ("S3", "Fast delay\n(~50% d0)"),
        ("S2", "Empirical\n(~28% d0)"),
        ("S4", "Slow delay\n(~10% d0)"),
    ]
    xs = np.arange(len(delay_scens))
    for k, lbl, col, mk in [
        ("SB-DEVA-R", "SB-DEVA-R", C_CORAL, "o"),
        ("SB-DEVA-P", "SB-DEVA-P", C_NAVY, "s"),
        ("DEVA-1d-P", "DEVA-1d-P", C_MAUVE, "^"),
        ("B4_farrington", "B4 Farrington-type", C_BLUE, "D"),
        ("B4_Agg", "B4-Agg", C_TEAL, "v"),
        ("B1_naive", "B1 delay-naive", C_GRAY, "x"),
    ]:
        ys = [sim[sc]["methods"][k]["det_14"] for sc, _ in delay_scens]
        ax.plot(xs, ys, marker=mk, linewidth=1.8, markersize=5.2, color=col, label=lbl)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in delay_scens])
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("14-day detection probability")
    ax.set_title("(b) Sensitivity to reporting-delay severity")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=2)

    fig.savefig(FIG_DIR / "fig_02_sim_det_fdp.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # fig_03_dev_vs_holdout.pdf: (a) RKI Dev vs Held-out Det, (b) Held-out FDP & FAR, (c) SurvStat Influenza
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.9), constrained_layout=True)

    ax = axes[0]
    rki_methods = [
        ("SB-DEVA-R", "SB-DEVA-R", rki["dev_deva"]["SB-DEVA-R"]["det_14"], rki["heldout_evals"]["SB-DEVA-R"]["det_14"]),
        ("SB-DEVA-P", "SB-DEVA-P", rki["dev_deva"]["SB-DEVA-P"]["det_14"], rki["heldout_evals"]["SB-DEVA-P"]["det_14"]),
        ("Seq-DEVA-R", "Seq-DEVA-R", rki["dev_deva"]["Seq-DEVA-R"]["det_14"], rki["heldout_evals"]["Seq-DEVA-R"]["det_14"]),
        ("DEVA-1d-R", "DEVA-1d-R", rki["dev_deva"]["DEVA-1d-R"]["det_14"], rki["heldout_evals"]["DEVA-1d-R"]["det_14"]),
        ("B4_strict", "B4 (≤5% dev)", rki["dev_b4_strict"]["det_14"], rki["heldout_evals"]["B4_strict"]["det_14"]),
        ("B4_relaxed", "B4 (≤7% dev)", rki["dev_b4_relaxed"]["det_14"], rki["heldout_evals"]["B4_relaxed"]["det_14"]),
        ("B4_Agg_relaxed", "B4-Agg", rki["heldout_evals"]["B4_Agg_relaxed"]["det_14"], rki["heldout_evals"]["B4_Agg_relaxed"]["det_14"]),
    ]
    # Note: for B4-Agg dev bar, keep exact dev det_14 if present or omit duplicate
    rki_methods = rki_methods[:6]
    xp = np.arange(len(rki_methods))
    w = 0.36
    ax.bar(xp - w / 2, [x[2] for x in rki_methods], width=w, color=C_LIGHT_BLUE, label="Development (2021-22)")
    ax.bar(xp + w / 2, [x[3] for x in rki_methods], width=w, color=C_NAVY, label="Held-out (2023-24)")
    ax.set_xticks(xp)
    ax.set_xticklabels([x[1] for x in rki_methods], rotation=28, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("14-day detection probability")
    ax.set_title("(a) RKI COVID-19 detection")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    ax = axes[1]
    fdps = [rki["heldout_evals"][x[0]]["fdp"] for x in rki_methods]
    fars = [rki["heldout_evals"][x[0]]["far_outside"] for x in rki_methods]
    ci_lo = [rki["heldout_evals"][x[0]]["fdp"] - rki["heldout_evals"][x[0]]["fdp_ci"][0] for x in rki_methods]
    ci_hi = [rki["heldout_evals"][x[0]]["fdp_ci"][1] - rki["heldout_evals"][x[0]]["fdp"] for x in rki_methods]
    ax.bar(xp - 0.18, fdps, yerr=[ci_lo, ci_hi], width=0.35, capsize=2.5, color=C_CORAL, alpha=0.9, label="Alarm-level FDP")
    ax.bar(xp + 0.18, fars, width=0.35, color=C_TEAL, alpha=0.9, label="Outside-event FAR")
    ax.axhline(0.05, color="black", linestyle="--", linewidth=1.0, label="5% target")
    ax.set_xticks(xp)
    ax.set_xticklabels([x[1] for x in rki_methods], rotation=28, ha="right")
    ax.set_ylim(0, 0.085)
    ax.set_ylabel("Error rate / proportion")
    ax.set_title("(b) RKI held-out FDP & FAR")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.5)

    ax = axes[2]
    flu_methods = [
        ("SB-DEVA-R", "SB-DEVA-R", C_CORAL),
        ("SB-DEVA-P", "SB-DEVA-P", C_NAVY),
        ("Seq-DEVA-R", "Seq-DEVA-R", C_TEAL),
        ("DEVA-1d-R", "DEVA-1d-R", C_MAUVE),
        ("B4_relaxed", "B4 Farrington-type", C_BLUE),
        ("B4_Agg_relaxed", "B4-Agg", C_LIGHT_BLUE),
        ("B5_bodaDelay", "B5 NB-exceedance (2x var)", C_GRAY),
    ]
    xf = np.arange(len(flu_methods))
    f_det = [flu["heldout_evals"][m[0]]["det_2"] for m in flu_methods]
    f_fdp = [flu["heldout_evals"][m[0]]["fdp"] for m in flu_methods]
    bars = ax.bar(xf, f_det, color=[m[2] for m in flu_methods], alpha=0.92)
    for b_rect, d_v, f_v in zip(bars, f_det, f_fdp):
        ax.text(
            b_rect.get_x() + b_rect.get_width() / 2,
            d_v + 0.015,
            f"{d_v:.2f}\n({f_v:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.0,
        )
    ax.set_xticks(xf)
    ax.set_xticklabels([m[1] for m in flu_methods], rotation=28, ha="right")
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("2-week detection probability (FDP)")
    ax.set_title("(c) SurvStat Influenza held-out")

    fig.savefig(FIG_DIR / "fig_03_dev_vs_holdout.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # fig_04_frontier.pdf: 2x2 Detection-FDP and Detection-FAR frontiers on RKI and Influenza
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.8), constrained_layout=True)

    series_spec = [
        ("SB-DEVA-R", "SB-DEVA-R", C_CORAL, "o"),
        ("SB-DEVA-P", "SB-DEVA-P", C_NAVY, "s"),
        ("MS-DEVA-R", "MS-DEVA-R", C_MAUVE, "^"),
        ("B4", "B4 Farrington-type", C_BLUE, "D"),
        ("B4_Agg", "B4-Agg", C_TEAL, "v"),
        ("B5", "B5 NB-exceedance (2x var)", C_AMBER, "P"),
    ]
    for col_idx, (dataset, key_det, ttl_fdp, ttl_far, x_fdp, x_far) in enumerate([
        (rki, "det_14", "(a) RKI COVID-19: detection vs FDP", "(c) RKI COVID-19: detection vs FAR", 0.065, 0.058),
        (flu, "det_2", "(b) SurvStat Flu: detection vs FDP", "(d) SurvStat Flu: detection vs FAR", 0.040, 0.032),
    ]):
        for row_idx, (x_key, ttl, x_lim, x_lbl) in enumerate([
            ("fdp", ttl_fdp, x_fdp, "Alarm-level false discovery proportion (FDP)"),
            ("far_outside", ttl_far, x_far, "Outside-event false-alarm rate (FAR)"),
        ]):
            ax = axes[row_idx, col_idx]
            for var, lbl, col, mk in series_spec:
                if var not in dataset["frontier"]:
                    continue
                if row_idx == 0 and var == "B5":
                    continue
                pts = sorted(dataset["frontier"][var], key=lambda z: z["alpha"])
                ax.plot(
                    [p[x_key] for p in pts],
                    [p[key_det] for p in pts],
                    marker=mk,
                    linewidth=1.7,
                    markersize=4.5,
                    color=col,
                    label=lbl,
                )
            p05 = [p for p in dataset["frontier"]["SB-DEVA-R"] if abs(p["alpha"] - 0.05) < 1e-6][0]
            ax.scatter([p05[x_key]], [p05[key_det]], s=110, facecolors="none", edgecolors=C_CORAL, linewidths=2.0, zorder=5)
            if row_idx == 0:
                ax.axvline(0.05, color="black", linestyle="--", linewidth=1.0, label="5% FDP target")
            else:
                ax.axvline(0.05, color="black", linestyle="--", linewidth=1.0, label="5% FAR reference")
            ax.set_xlim(0.0, x_lim)
            ax.set_ylim(0.0, 0.88)
            ax.set_xlabel(x_lbl)
            ax.set_ylabel("Detection probability (14d / 2w)")
            ax.set_title(ttl)
            ax.grid(alpha=0.25, linestyle="--")
            ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.2)

    fig.savefig(FIG_DIR / "fig_04_frontier.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # fig_05_regime.pdf: (a) Evidence jump DEVA-1d-R -> SB-DEVA-R, (b) Misspecification sweep vs Prop 4.3 bound
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)
    events = json.loads(str(arrs["events_json"][0]))
    mu0 = arrs["mu0"]
    v1_s = arrs["v1_scores"]
    v2_s = arrs["v2_scores"]
    dates = arrs["dates"]
    dev_s = int(np.searchsorted(dates, "2021-08-14"))
    ho_s = int(arrs["ho_start"][0])
    ho_oe = int(arrs["ho_onset_end"][0])
    T = len(dates)

    def _collect(evs):
        mus, e1, e2 = [], [], []
        for ev in evs:
            i, t0 = ev["state_idx"], ev["onset_idx"]
            hi = min(T, t0 + 15)
            mus.append(float(mu0[i, t0]))
            e1.append(float(np.max(v1_s[i, t0:hi])))
            e2.append(float(np.max(v2_s[i, t0:hi])))
        return np.array(mus), np.array(e1), np.array(e2)

    dev_evs = [e for e in events if dev_s <= e["onset_idx"] < ho_s]
    ho_evs = [e for e in events if ho_s <= e["onset_idx"] < ho_oe]
    m_d, e1_d, e2_d = _collect(dev_evs)
    m_h, e1_h, e2_h = _collect(ho_evs)

    ax = axes[0]
    ax.scatter(m_h, np.clip(e1_h, 0.5, 1e8), c=C_MAUVE, alpha=0.72, s=26, marker="^", label="DEVA-1d-R (held-out)")
    ax.scatter(m_h, np.clip(e2_h, 0.5, 1e8), c=C_CORAL, alpha=0.82, s=28, marker="o", label="SB-DEVA-R (held-out)")
    ax.axhline(3200.0, color=C_MAUVE, linestyle=":", linewidth=1.2, label="DEVA-1d threshold (3,200)")
    ax.axhline(320.0, color=C_CORAL, linestyle="--", linewidth=1.2, label="SB-DEVA-R threshold (320)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.4, 2e8)
    ax.set_xlabel("Causal null mean at onset (cases/day)")
    ax.set_ylabel("Max 14-day e-value (clipped)")
    ax.set_title("(a) Evidence bridge on RKI held-out events")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.5)

    ax = axes[1]
    rats = [row["ratio"] for row in sweep]
    emp_fdr = [row["empirical_fdr"] for row in sweep]
    seq_fdr = [row.get("sequential_fdr", row["empirical_fdr"]) for row in sweep]
    bnd = [row["bound_alpha"] for row in sweep]
    ax.axvspan(0.85, 1.15, color=C_TEAL, alpha=0.14, label=r"Calibrated band $[\phi_L, \phi_U]$")
    ax.plot(rats, bnd, marker="s", linestyle="--", color=C_NAVY, linewidth=1.8, label=r"Prop. bound $\gamma^{\mathrm{boost}}_{\max}\alpha$")
    ax.plot(rats, emp_fdr, marker="o", color=C_CORAL, linewidth=2.0, label="Single-step dep. FDR ($K{=}16$)")
    ax.plot(rats, seq_fdr, marker="^", color=C_AMBER, linewidth=1.7, linestyle="-.", label="Seq. SB-DEVA-R FDR ($K{=}16$)")
    ax.axhline(0.05, color="black", linestyle=":", linewidth=1.0, label=r"Nominal $\alpha=0.05$")
    ax.axvline(1.27, color=C_AMBER, linestyle=":", linewidth=1.0, alpha=0.8)
    ax.text(1.26, 0.062, "seq. >5%\n(~1.27x)", fontsize=7.0, color=C_AMBER, ha="right")
    ax.set_xlabel(r"True-to-estimated arrival ratio ($\phi^* / \hat{\phi}$)")
    ax.set_ylabel("Panel FDR")
    ax.set_title("(b) Dependent-panel misspecification (Prop. 4.3)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.0)
    ax.grid(alpha=0.25, linestyle="--")

    fig.savefig(FIG_DIR / "fig_05_regime.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # fig_06_example.pdf: Held-out wave trajectory in DE-NW
    # ------------------------------------------------------------------
    nw_idx = int(arrs["nw_idx"][0])
    nw_evs = [e for e in ho_evs if e["state_idx"] == nw_idx]
    ev_ex = max(nw_evs, key=lambda e: e["peak_smooth"]) if nw_evs else ho_evs[0]
    i_ex = ev_ex["state_idx"]
    t0_ex = ev_ex["onset_idx"]
    w0 = max(ho_s, t0_ex - 25)
    w1 = min(T, t0_ex + 70)
    dt_x = pd.to_datetime(dates[w0:w1])
    fc_ex = arrs["final_counts"][i_ex, w0:w1]
    sm_ex = pd.Series(arrs["final_counts"][i_ex]).rolling(7, center=True, min_periods=4).mean().to_numpy()[w0:w1]
    pr_ex = arrs["prov_d0"][i_ex, w0:w1]

    fig, ax = plt.subplots(figsize=(9.5, 3.6), constrained_layout=True)
    ax.bar(dt_x, fc_ex, color=C_LIGHT_BLUE, alpha=0.45, label="Final daily hospitalisations")
    ax.bar(dt_x, pr_ex, color=C_NAVY, alpha=0.55, label="Provisional delay-0 count")
    ax.plot(dt_x, sm_ex, color=C_NAVY, linewidth=2.0, label="7-day centred mean")

    t_on_dt = pd.to_datetime(dates[t0_ex])
    t_end_dt = pd.to_datetime(dates[min(w1 - 1, ev_ex["end_idx"])])
    ax.axvspan(t_on_dt, t_end_dt, color=C_TEAL, alpha=0.14, label="Elevated period")
    ax.axvline(t_on_dt, color="black", linestyle=":", linewidth=1.2, label="Onset")

    ymax_val = float(np.max(fc_ex)) if len(fc_ex) > 0 else 10.0
    for alm_key, lbl, col, y_frac in [
        ("alarms_sbdeva_r", "SB-DEVA-R", C_CORAL, 0.92),
        ("alarms_b4_relaxed", "B4 (≤7% dev)", C_BLUE, 0.80),
        ("alarms_deva1d_r", "DEVA-1d-R", C_MAUVE, 0.68),
    ]:
        seg = arrs[alm_key][i_ex, t0_ex:w1]
        if seg.any():
            d_first = int(np.argmax(seg))
            dt_al = pd.to_datetime(dates[t0_ex + d_first])
            ax.axvline(dt_al, color=col, linestyle="--", linewidth=1.5)
            ax.text(
                dt_al, ymax_val * y_frac, f" {lbl} (+{d_first}d)",
                color=col, fontsize=8.2, fontweight="bold", va="top",
            )

    ax.xaxis.set_major_locator(mdates.DayLocator(interval=14))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.set_ylabel("Daily hospitalisations")
    ax.set_title(f"Example held-out wave in {arrs['states'][i_ex]} (onset {dates[t0_ex]})")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, ncol=2)
    fig.savefig(FIG_DIR / "fig_06_example.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # fig_07_coverage.pdf: Alarm rasters across 16 states (dynamic titles from JSON)
    # ------------------------------------------------------------------
    ho_e = int(arrs["ho_end"][0])
    fig, axes = plt.subplots(3, 1, figsize=(10.2, 5.4), sharex=True, constrained_layout=True)
    n_ho = ho_e - ho_s
    sr_e = rki["heldout_evals"]["SB-DEVA-R"]
    b4_e = rki["heldout_evals"]["B4_relaxed"]
    panels = [
        (arrs["truth_ho"][:, ho_s:ho_e], "(a) Matured elevated periods and 50 held-out onsets (9 wave clusters)", C_TEAL),
        (
            arrs["alarms_sbdeva_r"][:, ho_s:ho_e],
            f"(b) SB-DEVA-R alarms (det14 = {sr_e['det_14']*100:.1f}%, FDP = {sr_e['fdp']*100:.1f}%, FAR = {sr_e['far_outside']*100:.2f}%)",
            C_CORAL,
        ),
        (
            arrs["alarms_b4_relaxed"][:, ho_s:ho_e],
            f"(c) B4 Farrington-type alarms (det14 = {b4_e['det_14']*100:.1f}%, FDP = {b4_e['fdp']*100:.1f}%, FAR = {b4_e['far_outside']*100:.2f}%)",
            C_NAVY,
        ),
    ]
    state_labels = [str(s).replace("DE-", "") for s in arrs["states"]]
    for ax_i, (ax, (mat, ttl, col)) in enumerate(zip(axes, panels)):
        ys_idx, xs_idx = np.where(mat)
        ax.scatter(xs_idx, ys_idx, s=2.2, c=col, marker="|", linewidths=0.9)
        if ax_i == 0:
            ox = [ev["onset_idx"] - ho_s for ev in ho_evs]
            oy = [ev["state_idx"] for ev in ho_evs]
            ax.scatter(ox, oy, s=16, c="black", marker="o", zorder=4, label="Event onset")
        ax.set_yticks(np.arange(0, len(state_labels), 3))
        ax.set_yticklabels([state_labels[k] for k in range(0, len(state_labels), 3)], fontsize=7.5)
        ax.set_ylim(-0.5, len(state_labels) - 0.5)
        ax.invert_yaxis()
        ax.set_title(ttl, loc="left", fontsize=9.5)
    tick_idx = np.linspace(0, n_ho - 1, 8, dtype=int)
    axes[-1].set_xticks(tick_idx)
    axes[-1].set_xticklabels([str(dates[ho_s + k]) for k in tick_idx])
    axes[-1].set_xlabel("Held-out reporting date")
    fig.savefig(FIG_DIR / "fig_07_coverage.pdf")
    plt.close(fig)


def make_episode_figure(extra: dict) -> None:
    """fig_episode_metrics.pdf: episode-level FDP, tolerance FDP, persistence, cluster inference."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    methods = extra["methods_covered"]
    short = {
        "SB-DEVA-R": "SB-DEVA-R",
        "SB-DEVA-P": "SB-DEVA-P",
        "DEVA-1d-R": "DEVA-1d-R",
        "B4_strict": "B4 (≤5%)",
        "B4_relaxed": "B4 (≤7%)",
        "B5_bodaDelay": "B5",
    }
    labels = [short.get(m, m) for m in methods]
    colors = [C_CORAL if m == "SB-DEVA-R" else C_NAVY for m in methods]
    x = np.arange(len(methods))

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.4), constrained_layout=True)

    # (a) Alarm-cell FDP vs episode FDP with the 5% reference line
    ax = axes[0, 0]
    cell = [extra["method_metrics"][m]["cell_fdp"] * 100 for m in methods]
    epi = [extra["method_metrics"][m]["episode_metrics"]["episode_fdp"] * 100 for m in methods]
    w = 0.38
    ax.bar(x - w / 2, cell, w, color=[C_TEAL] * len(methods), label="Alarm-cell FDP")
    ax.bar(x + w / 2, epi, w, color=colors, label="Episode FDP")
    ax.axhline(5.0, color=C_GRAY, linestyle=":", linewidth=1.2, label="5% reference")
    for xi, (c, e) in enumerate(zip(cell, epi)):
        ax.text(xi - w / 2, c + 0.12, f"{c:.1f}", ha="center", fontsize=7.5)
        ax.text(xi + w / 2, e + 0.12, f"{e:.1f}", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("False discovery proportion (%)")
    ax.set_title("(a) Alarm-cell vs episode-level FDP", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)

    # (b) Tolerance-window cell FDP for 0/7/14-day padding
    ax = axes[0, 1]
    pads = [0, 7, 14]
    for m, col, mk in zip(methods[:3], [C_CORAL, C_NAVY, C_BLUE], ["o", "s", "^"]):
        em = extra["method_metrics"][m]["episode_metrics"]
        vals = [em["cell_fdp"] * 100, em["fdp_tol7"] * 100, em["fdp_tol14"] * 100]
        ax.plot(pads, vals, marker=mk, color=col, linewidth=1.8, markersize=5, label=short.get(m, m))
    ax.axhline(5.0, color=C_GRAY, linestyle=":", linewidth=1.2)
    ax.set_xticks(pads)
    ax.set_xticklabels(["0 d", "±7 d", "±14 d"])
    ax.set_xlabel("Truth-window tolerance padding")
    ax.set_ylabel("Alarm-cell FDP (%)")
    ax.set_title("(b) Tolerance-window FDP", loc="left")
    ax.legend(frameon=False, fontsize=7.5)

    # (c) Alarm persistence (cells per episode) and episode count
    ax = axes[1, 0]
    pers = [extra["method_metrics"][m]["episode_metrics"]["alarm_persistence"] for m in methods]
    neps = [extra["method_metrics"][m]["episode_metrics"]["n_episodes"] for m in methods]
    bars = ax.bar(x, pers, 0.55, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("Alarm cells per episode")
    ax.set_title("(c) Alarm persistence", loc="left")
    for b, v, n in zip(bars, pers, neps):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.1f}\n({n})", ha="center", fontsize=7.2)

    # (d) Cluster-level inference: cluster-robust t vs exact sign-flip, with LOO range
    ax = axes[1, 1]
    comps = [m for m in methods if m != "SB-DEVA-R"]
    yy = np.arange(len(comps))
    t_p = [extra["paired_vs_sb_deva_r"][m]["p_wave_cluster"] for m in comps]
    sf_p = [extra["paired_vs_sb_deva_r"][m]["p_cluster_signflip"] for m in comps]
    loo_lo = [extra["paired_vs_sb_deva_r"][m]["loo_diff_min"] for m in comps]
    loo_hi = [extra["paired_vs_sb_deva_r"][m]["loo_diff_max"] for m in comps]
    ax.axvline(0.0, color="black", linewidth=1.0)
    ax.errorbar(
        [(lo + hi) / 2 for lo, hi in zip(loo_lo, loo_hi)],
        yy,
        xerr=[[(lo + hi) / 2 - lo for lo, hi in zip(loo_lo, loo_hi)],
              [hi - (lo + hi) / 2 for lo, hi in zip(loo_lo, loo_hi)]],
        fmt="o", color=C_NAVY, ecolor=C_LIGHT_BLUE, elinewidth=2.0, capsize=3, markersize=5,
        label="Leave-one-cluster-out range",
    )
    for yi, (pt, ps) in enumerate(zip(t_p, sf_p)):
        ax.text(0.985, yi, f"$p_t$={pt:.3f}  $p_{{\\mathrm{{sf}}}}$={ps:.3f}",
                transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.2, color=C_GRAY)
    ax.set_yticks(yy)
    ax.set_yticklabels([short.get(m, m) for m in comps])
    ax.invert_yaxis()
    ax.set_xlabel("Held-out detection difference vs SB-DEVA-R (14 d)")
    ax.set_title("(d) Cluster inference and leave-one-cluster-out", loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")

    kish = extra["clusters"]["kish_effective_clusters"]
    fig.suptitle(
        f"RKI held-out episode and cluster diagnostics ({extra['n_events']} events, "
        f"$N_c$={extra['clusters']['n_clusters']}, Kish $N_{{\\mathrm{{eff}}}}$={kish:.1f})",
        fontsize=10.0,
    )
    fig.savefig(FIG_DIR / "fig_episode_metrics.pdf")
    plt.close(fig)


def make_episode_table(extra: dict) -> None:
    """table_episode_metrics.tex: episode FDP, tolerance FDP, persistence, cluster inference."""
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    def _write_lf(path: Path, text: str) -> None:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    cov = extra["methods_covered"]
    n_cov = len(cov)
    n_unc = len(extra["methods_not_covered"])
    kish = extra["clusters"]["kish_effective_clusters"]
    sizes = ", ".join(str(s) for s in extra["clusters"]["sizes"])
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Episode-level and cluster-level robustness metrics on held-out RKI COVID-19 "
        f"({extra['n_events']} events, 16 states, onsets {extra['heldout_window']['start_date']} to "
        f"{extra['heldout_window']['onset_end_date']}). An \\emph{{episode}} is a maximal contiguous alarm run within a state; "
        f"episode FDP counts an episode false when it overlaps no true elevated interval. Tolerance columns pad every truth "
        f"interval by $\\pm7$ or $\\pm14$ days. Persistence is alarm cells divided by episodes. Cluster inference uses "
        f"$N_c={extra['clusters']['n_clusters']}$ onset-wave clusters (gap {extra['clusters']['gap_days']} d, sizes {sizes}; "
        f"Kish $N_{{\\mathrm{{eff}}}}={kish:.1f}$); $p_{{\\mathrm{{sf}}}}$ is the exact cluster-label sign-flip permutation "
        f"p-value and LOO the leave-one-cluster-out range of the paired 14-day detection difference. "
        f"Covered: {n_cov} methods with stored alarm arrays; {n_unc} pipeline methods (Seq-/MS-DEVA, B1--B3, B6, B7) lack stored "
        f"arrays and are not tabulated.}}",
        r"\label{tab:episode_metrics}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Method & $\mathrm{det}_{14\mathrm{d}}$ & cell FDP & episode FDP & \multicolumn{2}{c}{Tolerance FDP ($\pm$pad)} & Persistence & \multicolumn{2}{c}{vs \textsc{SB-DEVA-R} (14 d)} \\",
        r"\cmidrule(lr){5-6}\cmidrule(lr){8-9}",
        r" & & & & $7$ d & $14$ d & cells/ep. & $p_{\mathrm{sf}}$ [LOO diff] & $p_{\mathrm{cluster}}$ \\",
        r"\midrule",
    ]
    for m in cov:
        mm = extra["method_metrics"][m]
        em = mm["episode_metrics"]
        lbl = DISPLAY_NAMES.get(m, m)
        if m == "SB-DEVA-R":
            p_sf = r"--"
            p_cl = r"--"
        else:
            pc = extra["paired_vs_sb_deva_r"][m]
            p_sf = (
                f"{_fmt_p(pc['p_cluster_signflip'])} "
                f"[{pc['loo_diff_min']:+.3f}, {pc['loo_diff_max']:+.3f}]"
            )
            p_cl = _fmt_p(pc["p_wave_cluster"])
        lines.append(
            f"{lbl} & {mm['det_14']:.3f} & {mm['cell_fdp']:.3f} & {em['episode_fdp']:.3f} "
            f"& {em['fdp_tol7']:.3f} & {em['fdp_tol14']:.3f} & {em['alarm_persistence']:.2f} "
            f"& {p_sf} & {p_cl} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write_lf(TAB_DIR / "table_episode_metrics.tex", "\n".join(lines))


def _write_lf(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def refresh_manifest() -> None:
    """Refresh paper/tables/manifest.json with exact LF-normalized SHA-256 hashes."""
    manifest = {"generator": "experiment/code/make_figures_tables.py", "tables": {}}
    for p in sorted(TAB_DIR.glob("*.tex")):
        raw_lf = p.read_bytes().replace(b"\r\n", b"\n")
        h = hashlib.sha256(raw_lf).hexdigest()
        manifest["tables"][p.name] = {"sha256": h, "bytes": len(raw_lf)}
    _write_lf(TAB_DIR / "manifest.json", json.dumps(manifest, indent=2) + "\n")


def make_revision_tables(rki: dict, extra: dict) -> None:
    """Generate table_null_grid.tex, table_extra_baselines.tex, and table_r_official.tex."""
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    ng_path = RES_DIR / "null_grid_audit.json"
    ora_path = RES_DIR / "null_grid_audit_oracle.json"
    dc_path = RES_DIR / "null_grid_decomposition.json"
    cr_path = RES_DIR / "calibration_repair.json"
    mr_path = RES_DIR / "mu0_repair.json"
    if all(p.exists() for p in (ng_path, ora_path, dc_path, cr_path, mr_path)):
        ng = json.loads(ng_path.read_text(encoding="utf-8"))
        ora = json.loads(ora_path.read_text(encoding="utf-8"))
        dc = json.loads(dc_path.read_text(encoding="utf-8"))
        cr = json.loads(cr_path.read_text(encoding="utf-8"))
        mr = json.loads(mr_path.read_text(encoding="utf-8"))

        def _fcell(mean: float, se: float) -> str:
            return f"{mean*100:.2f} ({se*100:.2f})"

        m_cells = {k: ng["main"][k]["aggregate"]["SB-DEVA-R"] for k in ("r20_K16", "r10_K16", "r5_K16", "r2_K16", "r20_K50")}
        o_cells = {k: ora["oracle"][k]["aggregate"]["SB-DEVA-R"] for k in ("r20_K16_oracle_all", "r10_K16_oracle_all", "r5_K16_oracle_all", "r2_K16_oracle_all")}
        s1 = cr["strategies"]["S1_shared"]
        s0 = cr["strategies"]["S0_current"]
        m3 = mr["strategies"]["M3_both"]
        d5, d2 = dc["cells"]["5.0"], dc["cells"]["2.0"]

        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Wave-free global-null grid and dispersion repair. Panel~A reports the per-day state-level panel FWER of the shipped \textsc{SB-DEVA-R} and of the repair that sets $r_{\Delta X,i}=r_{i,1}$ (shared-frailty shape of Lemma~\ref{lem:thinning}); Panel~B reports 14-day detection and alarm-level FDP in the reference (S2) and small-count (S8) scenarios under the same two settings. Null cells use 40 replications for the shipped estimator, 20 for the oracle nuisance row, and 24 for the $r_{i,1}$ repair (20 for $\hat\mu_0$ shrinkage); power cells use 20 replications each, so the S2/S8 levels differ from Table~\ref{tab:simulation} by Monte Carlo error and should be compared within the table only.}",
            r"\label{tab:null_grid}",
            r"\small",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"\multicolumn{5}{l}{\emph{Panel A: wave-free per-day panel FWER (\%)}} \\",
            r"Setting & $r=20$ & $r=10$ & $r=5$ & $r=2$ \\",
            r"\midrule",
            f"\\textsc{{SB-DEVA-R}} (shipped) & {_fcell(m_cells['r20_K16']['per_day_rate_mean'], m_cells['r20_K16']['per_day_rate_se'])} & {_fcell(m_cells['r10_K16']['per_day_rate_mean'], m_cells['r10_K16']['per_day_rate_se'])} & {_fcell(m_cells['r5_K16']['per_day_rate_mean'], m_cells['r5_K16']['per_day_rate_se'])} & {_fcell(m_cells['r2_K16']['per_day_rate_mean'], m_cells['r2_K16']['per_day_rate_se'])} \\\\",
            f"\\textsc{{SB-DEVA-R}}, $K=50$ & {_fcell(m_cells['r20_K50']['per_day_rate_mean'], m_cells['r20_K50']['per_day_rate_se'])} & -- & -- & -- \\\\",
            f"\\quad with true nuisance parameters & {_fcell(o_cells['r20_K16_oracle_all']['per_day_rate_mean'], o_cells['r20_K16_oracle_all']['per_day_rate_se'])} & {_fcell(o_cells['r10_K16_oracle_all']['per_day_rate_mean'], o_cells['r10_K16_oracle_all']['per_day_rate_se'])} & {_fcell(o_cells['r5_K16_oracle_all']['per_day_rate_mean'], o_cells['r5_K16_oracle_all']['per_day_rate_se'])} & {_fcell(o_cells['r2_K16_oracle_all']['per_day_rate_mean'], o_cells['r2_K16_oracle_all']['per_day_rate_se'])} \\\\",
            f"Repair $r_{{\\Delta X,i}}=r_{{i,1}}$ & {_fcell(s1['null']['r20']['fwer']['mean'], s1['null']['r20']['fwer']['se'])} & -- & {_fcell(s1['null']['r5']['fwer']['mean'], s1['null']['r5']['fwer']['se'])} & {_fcell(s1['null']['r2']['fwer']['mean'], s1['null']['r2']['fwer']['se'])} \\\\",
            f"Repair $\\hat\\mu_0$ shrinkage + floor & -- & -- & {_fcell(m3['null']['5.0']['mean'], m3['null']['5.0']['se'])} & {_fcell(m3['null']['2.0']['mean'], m3['null']['2.0']['se'])} \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            "",
            r"\vspace{0.5em}",
            r"\begin{tabular}{lcc}",
            r"\toprule",
            r"\multicolumn{3}{l}{\emph{Panel A2: single-component decomposition, 6 replications per cell}} \\",
            r"Replaced by its true value & FWER at $r=5$ & FWER at $r=2$ \\",
            r"\midrule",
            f"nothing (all estimated) & {d5['all_estimated']['mean']*100:.2f}\\% & {d2['all_estimated']['mean']*100:.2f}\\% \\\\",
            f"baseline $\\mu_0$ only & {d5['mu0_true']['mean']*100:.2f}\\% & {d2['mu0_true']['mean']*100:.2f}\\% \\\\",
            f"arrival fractions $\\pi$ only & {d5['pi_true']['mean']*100:.2f}\\% & {d2['pi_true']['mean']*100:.2f}\\% \\\\",
            f"dispersion $r$ only & {d5['r_true']['mean']*100:.2f}\\% & {d2['r_true']['mean']*100:.2f}\\% \\\\",
            f"$\\mu_0$ and $r$ & {d5['mu0_r_true']['mean']*100:.2f}\\% & {d2['mu0_r_true']['mean']*100:.2f}\\% \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            "",
            r"\vspace{0.6em}",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"\multicolumn{5}{l}{\emph{Panel B: detection at 14 days (alarm-level FDP)}} \\",
            r"Setting & S2 $\mathrm{det}_{14}$ & S2 FDP & S8 $\mathrm{det}_{14}$ & S8 FDP \\",
            r"\midrule",
            f"\\textsc{{SB-DEVA-R}} (shipped) & {s0['power']['S2']['det_14']['mean']:.3f} & {s0['power']['S2']['fdp']['mean']*100:.2f}\\% & {s0['power']['S8']['det_14']['mean']:.3f} & {s0['power']['S8']['fdp']['mean']*100:.2f}\\% \\\\",
            f"Repair $r_{{\\Delta X,i}}=r_{{i,1}}$ & {s1['power']['S2']['det_14']['mean']:.3f} & {s1['power']['S2']['fdp']['mean']*100:.2f}\\% & {s1['power']['S8']['det_14']['mean']:.3f} & {s1['power']['S8']['fdp']['mean']*100:.2f}\\% \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
        _write_lf(TAB_DIR / "table_null_grid.tex", "\n".join(lines) + "\n")

    eb_path = RES_DIR / "extra_baselines.json"
    if eb_path.exists():
        eb = json.loads(eb_path.read_text(encoding="utf-8"))
        sb = rki["heldout_evals"]["SB-DEVA-R"]
        eb_rows = [
            (r"\textsc{SB-DEVA-R} (reference)", sb["det_7"], sb["det_14"], sb["det_21"], sb["fdp"], sb["far_outside"], sb["km_median_delay"]),
        ]
        eb_labels = {
            "AVG-LAGS-R": r"Averaged-over-lags $e$-values",
            "E-LOND": r"e-LOND \cite{xu2024online}",
            "ONLINE-EBH": r"Online e-BH, $\alpha_t=\alpha/(t+1)$",
        }
        for key in ("AVG-LAGS-R", "E-LOND", "ONLINE-EBH"):
            ev = eb["methods"][key]
            eb_rows.append((eb_labels[key], ev["det_7"], ev["det_14"], ev["det_21"], ev["fdp"], ev["far_outside"], ev["km_median_delay"]))
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{The averaged-over-lags family repair and online e-value comparators on held-out RKI COVID-19 (14-day horizon, 50 events). All rows use the identical causal nuisance estimates and ambiguity band; the online procedures use the same per-day robust arrival-sum e-values as \textsc{SB-DEVA-R}, so only the multiplicity layer changes.}",
            r"\label{tab:extra_baselines}",
            r"\small",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"Method & $\mathrm{det}_{7}$ & $\mathrm{det}_{14}$ & $\mathrm{det}_{21}$ & FDP & FAR & KM delay \\",
            r"\midrule",
        ]
        for lbl, d7, d14, d21, fdp, far, km in eb_rows:
            dly = f"{km:.1f}d" if km is not None else "--"
            lines.append(f"{lbl} & {d7:.3f} & {d14:.3f} & {d21:.3f} & {fdp*100:.1f}\\% & {far*100:.2f}\\% & {dly} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        _write_lf(TAB_DIR / "table_extra_baselines.tex", "\n".join(lines) + "\n")

    ro_path = RES_DIR / "r_official_eval.json"
    if ro_path.exists():
        ro = json.loads(ro_path.read_text(encoding="utf-8"))
        ro_map = [
            ("farringtonFlexible_alpha_0.001", r"\texttt{farringtonFlexible}, $\alpha=0.001$"),
            ("farringtonFlexible_alpha_0.01", r"\texttt{farringtonFlexible}, $\alpha=0.01$"),
            ("farringtonFlexible_alpha_0.05", r"\texttt{farringtonFlexible}, $\alpha=0.05$"),
            ("farringtonFlexible_alpha_0.1", r"\texttt{farringtonFlexible}, $\alpha=0.10$"),
            ("bodaDelay_alpha_0.05", r"\texttt{bodaDelay}, $\alpha=0.05$"),
        ]
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{CRAN reference implementations on held-out RKI COVID-19 (14-day horizon, 50 events). Single-series \nolinkurl{surveillance::farringtonFlexible} runs on 7-day provisional counts with weekday stratification (\texttt{noPeriods}$=7$), $b=1$ reference year, $w=2$ weeks and default \texttt{limit54}$=(5,4)$; \nolinkurl{surveillance::bodaDelay} runs through its reporting-triangle interface with \texttt{delay}$=$TRUE. Neither has a cross-state multiplicity layer, so these rows are not direct substitutes for the tuned in-house comparators in Table~\ref{tab:heldout_methods}.}",
            r"\label{tab:r_official}",
            r"\small",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"Method (single series, no cross-state layer) & $\mathrm{det}_{7}$ & $\mathrm{det}_{14}$ & FDP & FAR & KM delay & episode FDP \\",
            r"\midrule",
        ]
        for key, lbl in ro_map:
            ev = ro["methods"][key]["heldout"]
            dly = f"{ev['km']:.1f}d" if ev["km"] is not None else "--"
            lines.append(f"{lbl} & {ev['det_7']:.3f} & {ev['det_14']:.3f} & {ev['fdp']*100:.1f}\\% & {ev['far']*100:.2f}\\% & {dly} & {ev['episode_fdp']*100:.1f}\\% \\\\")
        lines += [
            r"\midrule",
            r"\multicolumn{7}{l}{\emph{For reference: tuned in-house comparators and the primary method}} \\",
        ]
        ref_map = [
            ("B4_relaxed", r"B4 Farrington-type + BH ($\le7\%$ dev)"),
            ("B5_bodaDelay", r"B5 \texttt{bodaDelay}-style (no BH)"),
            ("SB-DEVA-R", r"\textsc{SB-DEVA-R}"),
        ]
        for key, lbl in ref_map:
            ev = rki["heldout_evals"][key]
            ep = extra["method_metrics"][key]["episode_metrics"]["episode_fdp"]
            dly = f"{ev['km_median_delay']:.1f}d" if ev["km_median_delay"] is not None else "--"
            lines.append(f"{lbl} & {ev['det_7']:.3f} & {ev['det_14']:.3f} & {ev['fdp']*100:.1f}\\% & {ev['far_outside']*100:.2f}\\% & {dly} & {ep*100:.1f}\\% \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        _write_lf(TAB_DIR / "table_r_official.tex", "\n".join(lines) + "\n")


def make_tables(rki: dict, flu: dict, sim: dict, checks: dict) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    def _write_lf(path: Path, text: str) -> None:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    # 1. table_simulation.tex (S1 reports per-day panel FWER <= 5%, S2-S9 report det14 (FDP))
    sim_rows = [
        ("SB-DEVA-R", "SB-DEVA-R"),
        ("SB-DEVA-P", "SB-DEVA-P"),
        ("Seq-DEVA-R", "Seq-DEVA-R"),
        ("MS-DEVA-R", "MS-DEVA-R"),
        ("DEVA-1d-R", "DEVA-1d-R"),
        ("DEVA-1d-P", "DEVA-1d-P"),
        ("B4_farrington", "B4 Farrington-type"),
        ("B4_Agg", "B4-Agg"),
        ("B3_cusum", "B3 CUSUM"),
        ("B1_naive", "B1 delay-naive"),
        ("B5_bodaDelay", "B5 NB-exceedance (2x var)"),
        ("B6_nowcast_cusum", "B6 nowcast+CUSUM"),
    ]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Complete simulation study (S1--S9): Panel~A reports S1 global-null panel FWER and S2--S9 14-day detection probability with pooled alarm-level FDP (in parentheses); Panel~B reports per-day marginal $\mathrm{FDR}_s$ (\%)---the exact theorem target of Proposition~\ref{prop:validity}---showing S9 at the nominal boundary ($5.05\% \pm 0.55\%$); Panel~C reports per-day non-elevated panel FWER (\%).}",
        r"\label{tab:simulation}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r"Method & S1 (null) & S2 (ref) & S3 (fast) & S4 (slow) & S5 (no del.) & S6 (+20\%) & S7 ($K{=}50$) & S8 (small) & S9 ($r{=}2$) \\",
        r"\midrule",
        r"\multicolumn{10}{l}{\emph{Panel A: S1 FWER and S2--S9 14-day detection probability (alarm-level FDP in parentheses)}} \\",
    ]
    for key, lbl in sim_rows:
        s1 = f"{sim['S1']['methods'][key]['panel_fwer']*100:.2f}\\%"
        cells = [s1]
        for sc in ("S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9"):
            m = sim[sc]["methods"][key]
            cells.append(f"{m['det_14']:.2f} ({m['fdp']:.2f})")
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\midrule",
        r"\multicolumn{10}{l}{\emph{Panel B: Per-day marginal $\mathrm{FDR}_s$ (\%) across S1--S9 (theorem target $\le 5.0\%$ within model)}} \\",
    ]
    for key, lbl in sim_rows:
        fdrs = [f"{sim[sc]['methods'][key].get('per_day_fdr', sim[sc]['methods'][key]['panel_fwer'])*100:.2f}" for sc in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9")]
        lines.append(f"{lbl} & " + " & ".join(fdrs) + r" \\")
    lines += [
        r"\midrule",
        r"\multicolumn{10}{l}{\emph{Panel C: Per-day non-elevated state-level panel FWER (\%) across S1--S9}} \\",
    ]
    for key, lbl in sim_rows:
        fwers = [f"{sim[sc]['methods'][key]['panel_fwer']*100:.2f}" for sc in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9")]
        lines.append(f"{lbl} & " + " & ".join(fwers) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write_lf(TAB_DIR / "table_simulation.tex", "\n".join(lines))

    # 2. table_heldout_methods.tex (Full RKI + Full Influenza including B3, B4-Agg, B7, FAR, KM delay)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Held-out performance on RKI COVID-19 (16 states, 50 events, onsets 2023-01-01 to 2024-10-14, follow-up through 2024-11-30) and RESPINOW SurvStat Influenza (12 regions, 41 events, onsets 2023-07-02 to 2025-11-15, follow-up through 2025-12-20). Alongside FDP [95\% bootstrap CI], we report the outside-event false-alarm rate (FAR), Kaplan--Meier median detection delay, events detected within maximum follow-up (60d / 8w), and false-to-total alarm counts.}",
        r"\label{tab:heldout_methods}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Method & $\mathrm{det}_{7\mathrm{d}}$ & $\mathrm{det}_{14\mathrm{d}}$ & $\mathrm{det}_{21\mathrm{d}}$ & FDP [95\% CI] & FAR & KM delay & det (60d) & FA / alarms \\",
        r"\midrule",
        r"\multicolumn{9}{l}{\emph{Panel A: RKI COVID-19 hospitalisations (daily, 16 states, 50 events)}} \\",
    ]
    rki_list = [
        "SB-DEVA-R", "SB-DEVA-P", "Seq-DEVA-R", "MS-DEVA-R", "DEVA-1d-R", "DEVA-1d-P",
        "B1_naive", "B2_wait28", "B3_cusum", "B4_strict", "B4_001", "B4_relaxed",
        "B4_Agg_relaxed", "B5_bodaDelay", "B6_nowcast_cusum", "B7_prov_bh",
    ]
    for k in rki_list:
        ev = rki["heldout_evals"][k]
        dly = f"{ev['km_median_delay']:.1f}d" if ev["km_median_delay"] is not None else "--"
        ci = f"[{ev['fdp_ci'][0]:.3f}, {ev['fdp_ci'][1]:.3f}]"
        lines.append(
            f"{DISPLAY_NAMES[k]} & {ev['det_7']:.3f} & {ev['det_14']:.3f} & {ev['det_21']:.3f} & "
            f"{ev['fdp']:.3f} {ci} & {ev['far_outside']*100:.2f}\\% & {dly} & {ev['detected_max']}/{ev['n_events']} & {ev['false_alarms']}/{ev['total_alarms']} \\\\"
        )
    lines += [
        r"\midrule",
        r"\multicolumn{9}{l}{\emph{Panel B: RESPINOW SurvStat Influenza (weekly, 12 regions, 41 events)}} \\",
        r"Method & $\mathrm{det}_{1\mathrm{w}}$ & $\mathrm{det}_{2\mathrm{w}}$ & $\mathrm{det}_{4\mathrm{w}}$ & FDP [95\% CI] & FAR & KM delay & det (8w) & FA / alarms \\",
        r"\midrule",
    ]
    flu_list = [
        "SB-DEVA-R", "SB-DEVA-P", "Seq-DEVA-R", "MS-DEVA-R", "DEVA-1d-R", "DEVA-1d-P",
        "B1_naive", "B2_wait4w", "B3_cusum", "B4_relaxed", "B4_Agg_relaxed",
        "B5_bodaDelay", "B6_nowcast_cusum", "B7_prov_bh",
    ]
    for k in flu_list:
        ev = flu["heldout_evals"][k]
        dly = f"{ev['km_median_delay']:.1f}w" if ev["km_median_delay"] is not None else "--"
        ci = f"[{ev['fdp_ci'][0]:.3f}, {ev['fdp_ci'][1]:.3f}]"
        lines.append(
            f"{DISPLAY_NAMES[k]} & {ev['det_1']:.3f} & {ev['det_2']:.3f} & {ev['det_4']:.3f} & "
            f"{ev['fdp']:.3f} {ci} & {ev['far_outside']*100:.2f}\\% & {dly} & {ev['detected_max']}/{ev['n_events']} & {ev['false_alarms']}/{ev['total_alarms']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write_lf(TAB_DIR / "table_heldout_methods.tex", "\n".join(lines))

    # 3. table_primary_secondary.tex (Unified event-weighted wave-cluster CI & p_wave_cluster + two-family Holm)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Paired held-out comparisons of \textsc{SB-DEVA-R} against comparators on RKI COVID-19 (14-day horizon; 50 events in $N_c=9$ wave clusters) and SurvStat Influenza (2-week horizon; 41 events in $N_c=3$ seasonal clusters). Primary inference uses the unified event-weighted cluster estimator: wave-cluster bootstrap 95\% CI, cluster-robust linearized $t_{N_c-1}$ $p$-value $p_{\mathrm{cluster}}$, and Holm adjustment within the 4-comparator e-value ($\dagger$) and classical ($\ddagger$) families declared in the analysis plan (remaining baselines exploratory). Descriptive event-level Newcombe Method~10 CIs, McNemar $p$, and unpaired log-rank $p$ are shown for reference.}",
        r"\label{tab:primary_secondary}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.2pt}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Panel & Comparator (B) & det (A vs B) & Diff [Wave Boot CI] & [Newcombe CI] & $p_{\mathrm{cluster}}$ & $p_{\mathrm{Holm}}$ & $p_{\mathrm{McNemar}}$ & $p_{\mathrm{log-rank}}$ \\",
        r"\midrule",
    ]
    for ds_lbl, sec_rows in [("RKI (14d)", rki["secondary"]), ("Flu (2w)", flu["secondary"])]:
        if ds_lbl == "Flu (2w)":
            lines.append(r"\midrule")
        for row in sec_rows:
            wci = row.get("wave_boot_ci", [0.0, 0.0])
            wci_s = f"[{wci[0]:+.3f}, {wci[1]:+.3f}]"
            nci_s = f"[{row['newcombe_ci'][0]:+.3f}, {row['newcombe_ci'][1]:+.3f}]"
            lbl = DISPLAY_NAMES.get(row["other"], row["other"])
            fam = row.get("family", "exploratory")
            tag = r"$^\dagger$" if fam == "evalue" else (r"$^\ddagger$" if fam == "classical" else "")
            ph = _fmt_p(row["p_holm_fam"]) if row.get("p_holm_fam") is not None else "--"
            lines.append(
                f"{ds_lbl} & {lbl}{tag} & {row['det_a']:.3f} vs {row['det_b']:.3f} & {row['diff']:+.3f} {wci_s} & "
                f"{nci_s} & {_fmt_p(row.get('p_wave_cluster', 1.0))} & {ph} & {_fmt_p(row['p_mcnemar'])} & {_fmt_p(row['p_logrank_delay'])} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write_lf(TAB_DIR / "table_primary_secondary.tex", "\n".join(lines))

    # 4. table_ablations.tex (Clean orthogonal ablations, pure LaTeX notation)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Orthogonal component ablations on held-out RKI COVID-19 ($\alpha=0.05$, shared unbiased baseline). Conditional boosting, sequential accumulation, arrival increments, delay adjustment and day-of-week adjustment each contribute measurable gains.}",
        r"\label{tab:ablations}",
        r"\footnotesize",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Variant & Configuration & $\mathrm{det}_{7\mathrm{d}}$ & $\mathrm{det}_{14\mathrm{d}}$ & $\mathrm{det}_{21\mathrm{d}}$ & FDP & FAR & KM delay \\",
        r"\midrule",
    ]
    clean_abl = {
        "SB-DEVA-R": ("SB-DEVA-R (primary)", "Conditionally boosted sequential robust"),
        "SB-DEVA-P": ("SB-DEVA-P", "Conditionally boosted sequential plug-in"),
        "Seq-DEVA-R": ("Seq-DEVA-R", "Sequential robust without boosting"),
        "MS-DEVA-R": ("MS-DEVA-R", "Static multiscale mixture robust"),
        "DEVA-1d-R": ("DEVA-1d-R", "Single-day robust ($W=9$)"),
        "DEVA-1d-P": ("DEVA-1d-P", "Single-day plug-in ($W=9$)"),
        "B1_naive": ("B1 delay-naive", r"Single-day plug-in with $\pi\equiv 1$"),
        "SB-DEVA-R (lag-0 only)": ("SB-DEVA-R (lag-0 only)", r"Boosted sequential using $d=0$ only"),
        "SB-DEVA-R (no DoW)": ("SB-DEVA-R (no DoW)", "Day-of-week adjustment disabled"),
    }
    for row in rki["ablations"]:
        dly = f"{row['delay']:.1f}d" if row["delay"] is not None else "--"
        v_nm, v_desc = clean_abl.get(row["variant"], (row["variant"], row["desc"]))
        lines.append(
            f"{v_nm} & {v_desc} & {row['det_7']:.3f} & {row['det_14']:.3f} & {row['det_21']:.3f} & "
            f"{row['fdp']:.3f} & {row['far']*100:.2f}\\% & {dly} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write_lf(TAB_DIR / "table_ablations.tex", "\n".join(lines))

    # 5. table_sensitivity.tex (All main methods across 5 sensitivity analyses)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Sensitivity of RKI held-out 14-day detection and FDP (in parentheses) across onset thresholds ($1.3\times$, $1.7\times$), persistence/separation rules ($7\mathrm{d}/28\mathrm{d}$ and $21\mathrm{d}/84\mathrm{d}$), calendar years (2023 and 2024, with FDP computed strictly within each respective year while detection uses full event follow-up), and the 20-stream state-by-age panel (with comparators recalibrated on the 20-stream development split).}",
        r"\label{tab:sensitivity}",
        r"\scriptsize",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Analysis & events & SB-DEVA-R & SB-DEVA-P & B4 ($\le 5\%$) & B4 ($\le 7\%$) & B4-Agg & B5 NB-exceedance (2x var) \\",
        r"\midrule",
    ]
    for row in rki["sensitivity"]:
        cells = []
        for m in ("SB-DEVA-R", "SB-DEVA-P", "B4_strict", "B4_relaxed", "B4_Agg_relaxed", "B5_bodaDelay"):
            d = row[m]
            cells.append(f"{d['det_14']:.3f} ({d['fdp']:.3f})")
        lines.append(f"{row['label']} & {row['events']} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write_lf(TAB_DIR / "table_sensitivity.tex", "\n".join(lines))

    # 6. table_regime.tex (Clean LaTeX scientific notation)
    st_dev_r = rki["regime_stats"]["Development (2021-22)"]
    st_ho_r = rki["regime_stats"]["Held-out (2023-24)"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Evidence bridge across RKI regimes. As median onset baselines fall from {st_dev_r['median_null_mean']:.1f} to {st_ho_r['median_null_mean']:.1f} cases/day, \\textsc{{SB-DEVA-R}} lifts median 14-day peak event evidence from {st_ho_r['v1_median_e14']:.1f} (\\textsc{{DEVA-1d-R}}) to {st_ho_r['v2_median_e14']:.1f} and increases first-threshold crossings from {st_ho_r['v1_cross_3200']}/{st_ho_r['events']} to {st_ho_r['v2_cross_320']}/{st_ho_r['events']} within 14 days ({rki['heldout_evals']['SB-DEVA-R']['det_14']*st_ho_r['events']:.0f}/{st_ho_r['events']} detected via multi-state e-BH step-up rejections).}}",
        r"\label{tab:regime}",
        r"\footnotesize",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Period & events & median $\mu_0$ & DEVA-1d med $e_{14}$ & $\ge 3200$ & SB-DEVA-R med $E_{14}$ & $\ge 320$ \\",
        r"\midrule",
    ]
    for p_lbl, st in rki["regime_stats"].items():
        lines.append(
            f"{p_lbl} & {st['events']} & {st['median_null_mean']:.2f} & {_fmt_sci(st['v1_median_e14'])} & "
            f"{st['v1_cross_3200']} & {_fmt_sci(st['v2_median_e14'])} & {st['v2_cross_320']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write_lf(TAB_DIR / "table_regime.tex", "\n".join(lines))

    # 7. table_checks.tex (Exact 27 configs x 4 fractions, unboosted & boosted, 4-5 decimals)
    c1, c2, c3, c4, c5, c6, c7, c8, c9 = (checks[f"C{k}"] for k in range(1, 10))
    c5_err = c5["max_rel_err"] * 100
    c6_r1, c6_r2 = c6["rows"][0], c6["rows"][1]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Numerical verification of theoretical results (C1--C9). All nine checks pass; C3 tests exact conditional boosting across $A_{\mathrm{prev}}\in\{1,5,25\}$, C4 verifies independent global nulls, dependent partial alternatives, borderline calibration, and sequential \textsc{SB-DEVA-R} panels, and C5 matches exact summation within 0.6\% using mixture importance sampling.}",
        r"\label{tab:checks}",
        r"\scriptsize",
        r"\begin{tabular}{llp{4.1cm}p{5.9cm}}",
        r"\toprule",
        r"Check & Result verified & Design & Outcome \\",
        r"\midrule",
        f"C1 & Lemma~\\ref{{lem:thinning}} & Multiscale MC ($2\\times 10^5$) vs exact NB & mean {c1['mc_mean']:.2f} vs {c1['exact_nb_mean']:.2f}; var {c1['mc_var']:.2f} vs {c1['exact_nb_var']:.2f}; TV {c1['tv_distance']:.4f} \\\\",
        f"C2 & Lemma~\\ref{{lem:thinning}} (choice) & Beta-binomial vs thinned NB on $\\mathbb{{Z}}_{{\\ge 0}}$ & TV in [{c2['tv_min']:.3f}, {c2['tv_max']:.3f}] over $\\mu_0 \\in [5,150]$ \\\\",
        f"C3 & Prop.~\\ref{{prop:validity}} & 27 configs $\\times$ 4 fractions (108 evals) & max $\\mathbb{{E}}[e^{{\\mathrm{{rob}}}}]={c3['max_E_e_rob']:.4f}$; max cond. ratio {c3['max_cond_ratio']:.4f} ($\\le 1$) \\\\",
        f"C4 & Prop.~\\ref{{prop:validity}} & Null, dep. alt., boundary, \\& seq. \\textsc{{SB-DEVA-R}} & global {c4['fdr_boosted']:.5f}; dep. {c4['fdr_dep_partial_boosted']:.5f}; bdry {c4.get('fdr_dep_weak_boundary_boosted', 0.0):.4f}; seq. {c4.get('seq_sb_deva_max_marginal_fdr', 0.0):.5f} ($\\le 0.05$) \\\\",
        f"C5 & Prop.~\\ref{{prop:gamma}} & Exact sum vs mix-IS MC ($6\\times 10^5$) & max rel. err {c5_err:.2f}\\% ($<1.5\\%$); $\\gamma_{{\\max}}={c5['gamma_misspec']:.3f}$, $\\gamma^{{\\mathrm{{boost}}}}_{{\\max}}={c5['gamma_misspec_boosted']:.3f}$ \\\\",
        f"C6 & Prop.~\\ref{{prop:gamma}} & Empirical FDR vs $\\gamma\\alpha$ ($1.20\\times, 1.30\\times$) & boosted {c6_r1['fdr_boosted']:.4f} vs {c6_r1['gamma_boosted_alpha']:.4f}; {c6_r2['fdr_boosted']:.4f} vs {c6_r2['gamma_boosted_alpha']:.4f} \\\\",
        f"C7 & Prop.~\\ref{{prop:info}} & Analytic vs numeric $I'(\\pi)$ (3 settings) & $\\min I'(\\pi) = {c7['min_derivative_over_all_settings']:.4f} > 0$ \\\\",
        f"C8 & Prop.~\\ref{{prop:delay}} & Truncated seq. ($5{{,}}000$ runs, $\\alpha=0.05$) & null $\\Pr_0={c8['null_false_alarm_prob']:.4f} \\le 0.05$; mean $\\tau={c8['mean_tau_sim']:.2f} \\le {c8['analytic_bound']:.2f}$ \\\\",
        f"C9 & Prop.~\\ref{{prop:consistency}} & Detection probability by horizon $h$ & {c9['grid'][0]['P_tau_le_h']:.3f} ($h=1$), {c9['grid'][3]['P_tau_le_h']:.3f} ($h=5$), {c9['grid'][5]['P_tau_le_h']:.3f} ($h=20$) \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    _write_lf(TAB_DIR / "table_checks.tex", "\n".join(lines))

    # Refresh paper/tables/manifest.json with exact LF-normalized SHA-256 hashes (matches Git LF / Linux sha256sum)
    refresh_manifest()


if __name__ == "__main__":
    rki = json.loads((RES_DIR / "empirical_rki.json").read_text(encoding="utf-8"))
    flu = json.loads((RES_DIR / "empirical_influenza.json").read_text(encoding="utf-8"))
    sim = json.loads((RES_DIR / "simulation_s1_s9.json").read_text(encoding="utf-8"))
    sweep = json.loads((RES_DIR / "misspec_sweep.json").read_text(encoding="utf-8"))
    checks = json.loads((RES_DIR / "theory_checks.json").read_text(encoding="utf-8"))
    arrs = np.load(RES_DIR / "empirical_rki_arrays.npz", allow_pickle=False)
    make_figures(rki, flu, sim, sweep, arrs)
    make_tables(rki, flu, sim, checks)
    extra_path = RES_DIR / "empirical_rki_metrics_extra.json"
    if extra_path.exists():
        extra = json.loads(extra_path.read_text(encoding="utf-8"))
        make_episode_figure(extra)
        make_episode_table(extra)
        make_revision_tables(rki, extra)
        refresh_manifest()
        print("Also generated fig_episode_metrics.pdf, table_episode_metrics.tex, and revision tables.")
    print("Generated all figures, LaTeX tables, and manifest.json cleanly.")
