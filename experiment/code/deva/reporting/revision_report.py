"""Tables and figure added in revision r3.

``table_ablation_reset_mixed``  reset x boost/discount ablation on K=50 mixed panels (P2-1)
``table_ablation_reset_rki``    the same arms on the RKI validation split, with FA/yr CIs (P2-1, P2-4)
``table_fa_ratio_rki``          pointwise FA/yr ratios SB-DEVA-R / restarted e-d-BH at comparable detection (P2-4)
``fig_ablation_reset``          det14-vs-FDR frontiers of the eight arms and the RKI det-vs-FA/yr frontier
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..evaluation.revision_stats import paired_block_ratio_ci, poisson_ratio_ci
from . import style as st
from .latex import num, pct

ARM_ORDER = [
    ("SR|noboost|reset", r"SR, no boost, reset (Arm B)"),
    ("SR|noboost|noreset", r"SR, no boost, no reset"),
    ("SR|boost|reset", r"SR, boost, reset"),
    ("SR|boost|noreset", r"SR, boost, no reset"),
    ("Disc|noboost|reset", r"Discount, no boost, reset"),
    ("Disc|noboost|noreset", r"Discount, no boost, no reset"),
    ("Disc|boost|reset", r"Discount, boost, reset"),
    ("Disc|boost|noreset", r"Discount, boost, no reset (Arm C)"),
]
_CELLS = [("r2_k0_80", "$r=2$"), ("r5_k0_80", "$r=5$"), ("r20_k0_80", "$r=20$")]
_PAL = {"SR|noboost": "#1B7837", "SR|boost": "#9BCB9F", "Disc|noboost": "#F3B083", "Disc|boost": "#2F5D9A"}


def _ms(m, se, scale: float = 1.0, d: int = 2) -> str:
    """mean (SE) with the SE omitted when it is undefined (single replicate)."""
    if m is None:
        return "--"
    return f"{scale * m:.{d}f}" + ("" if se is None else f" ({scale * se:.{d}f})")


def _pt(points: list, level: float):
    for p in points:
        if abs(p["level"] - level) < 1e-12:
            return p
    return None


MATCH_TARGETS = (0.01, 0.02)


def _interp(points: list, target: float):
    """det_14 at mean realised FDR_s = target by linear interpolation along the level grid (None outside the
    FDR range the back-end attains on its grid)."""
    f = np.array([p["fdr"] for p in points])
    d = np.array([p["det_14"] for p in points])
    o = np.argsort(f)
    f, d = f[o], d[o]
    if target < f[0] - 1e-12 or target > f[-1] + 1e-12:
        return None
    return float(np.interp(target, f, d))


def table_ablation_reset_mixed(T, abl: dict, src) -> None:
    mp = abl["mixed_panels"]
    rows = []
    n_rep = None
    for cell, c_lbl in _CELLS:
        cd = mp.get(cell)
        if not cd:
            continue
        n_rep = cd["reps"]
        rows.append(rf"\multicolumn{{8}}{{l}}{{\emph{{{c_lbl}, $K_0/K=0.80$}}}} \\")
        for arm, lbl in ARM_ORDER:
            pts = cd["arms"][arm]["points"]
            p1, p5 = _pt(pts, 0.01), _pt(pts, 0.05)
            rows.append([
                lbl,
                _ms(p1["fdr"], p1["fdr_se"], 100),
                _ms(p1["det_14"], p1["det_14_se"]),
                _ms(p5["fdr"], p5["fdr_se"], 100),
                _ms(p5["det_14"], p5["det_14_se"]),
                num(p5["eop"], 4),
            ] + [num(_interp(pts, t), 2) for t in MATCH_TARGETS])
        if cell != "r20_k0_80":
            rows.append("MID")
    T.write(
        "table_ablation_reset_mixed.tex", label="tab:ablation_reset_mixed", sources=src, n_seeds=int(n_rep or 0),
        display=f"means over {n_rep} replicates (Monte Carlo SE in brackets); det at matched FDR interpolated",
        caption=(
            rf"Reset $\times$ boost/discount ablation of the e-value back-ends on $K=50$ mixed panels ($K_0/K=0.80$, "
            rf"{n_rep} replicates per cell, the panels of the matched-FDR frontier). All back-ends use the same step "
            r"e-values; they differ only in the accumulator (undiscounted Shiryaev--Roberts sum vs.\ $\lambda$-discounted "
            r"capped mixture), conditional boosting and reset after rejection. Columns give realized $\mathrm{FDR}_s$ (\%) "
            r"and Alt det$_{14}$ at e-BH level $0.01$ and $0.05$ (Monte Carlo SE in brackets), null alarms per open day "
            r"(EOP) at level $0.05$, and det$_{14}$ at realized $\mathrm{FDR}_s=1\%$ and $2\%$ obtained by linear "
            r"interpolation along the level grid $0.005$--$0.20$; a dash means the back-end does not attain that "
            r"$\mathrm{FDR}_s$ anywhere on the grid. Arm B and Arm C are marked."
        ),
        colspec="lccccccc",
        header=[
            r"& \multicolumn{2}{c}{Level $0.01$} & \multicolumn{3}{c}{Level $0.05$} & \multicolumn{2}{c}{det$_{14}$ at FDR$_s$} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
            r"Back-end & FDR$_s$ (\%) & det$_{14}$ & FDR$_s$ (\%) & det$_{14}$ & EOP & $1\%$ & $2\%$",
        ],
        rows=rows, size=r"\footnotesize", tabcolsep="2.6pt",
    )


def _ci(c) -> str:
    return "--" if not c or c[0] is None else f"[{c[0]:.1f}, {c[1]:.1f}]"


def table_ablation_reset_rki(T, abl: dict, src) -> None:
    rk = abl["rki"]
    rows = []
    for arm, lbl in ARM_ORDER:
        pts = rk[arm]
        p1, p5 = _pt(pts, 0.01), _pt(pts, 0.05)
        rows.append([
            lbl,
            num(p1["heldout"]["det_14"], 2), f"{p1['fa_per_year']:.1f}", _ci(p1["fa_per_year_ci_poisson"]),
            num(p5["heldout"]["det_14"], 2), f"{p5['fa_per_year']:.1f}", _ci(p5["fa_per_year_ci_poisson"]),
            f"{100 * p5['quiet_subsets']['60']['far']:.2f}",
        ])
    T.write(
        "table_ablation_reset_rki.tex", label="tab:ablation_reset_rki", sources=src,
        display="point estimates on the RKI validation split; exact Poisson 95% CI for FA/yr",
        caption=(
            r"Reset $\times$ boost/discount ablation on the RKI COVID-19 validation split (50 onsets, Calendar ON). "
            r"Every arm uses identical step e-values. Columns give 14-day detection (det$_{14}$) and false alarms per "
            r"panel-year (FA/yr) with an exact Poisson 95\% interval from the false-alarm count. Quiet$_{60}$ is the "
            r"false-alarm rate (\%) at level $0.05$ on cells preceded by at least 60 non-elevated days."
        ),
        colspec="lccccccc",
        header=[
            r"& \multicolumn{3}{c}{Level $0.01$} & \multicolumn{4}{c}{Level $0.05$} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}",
            r"Back-end & det$_{14}$ & FA/yr & 95\% CI & det$_{14}$ & FA/yr & 95\% CI & Quiet$_{60}$",
        ],
        rows=rows, size=r"\footnotesize", tabcolsep="3.0pt",
    )


def fa_ratio_pairs(ff: dict, pairs=((0.01, 0.05), (0.075, 0.15), (0.10, 0.20))) -> list:
    """Pointwise SB-DEVA-R / e-d-BH FA/yr ratios on RKI with exact conditional Poisson and paired 28-day block
    bootstrap CIs (pairs follow the comparisons quoted in the manuscript)."""
    fr = ff["real_panels"]["RKI"]["frontiers"]

    def pick(lst, v):
        return min(lst, key=lambda x: abs(x["setting"] - v))

    out = []
    for b, a in pairs:
        e, s = pick(fr["e-d-BH"], b), pick(fr["SB-DEVA-R v2"], a)
        rr = poisson_ratio_ci(int(s["fa_count"]), int(e["fa_count"]))
        bb = paired_block_ratio_ci(s["fa_daily_ho"], e["fa_daily_ho"], block=28)
        out.append({"beta": e["setting"], "alpha": s["setting"],
                    "det_edbh": e["heldout"]["det_14"], "det_sb": s["heldout"]["det_14"],
                    "fa_edbh": e["fa_per_year"], "fa_sb": s["fa_per_year"],
                    "fa_count_edbh": e["fa_count"], "fa_count_sb": s["fa_count"],
                    "ci_edbh": e["fa_per_year_ci_poisson"], "ci_sb": s["fa_per_year_ci_poisson"],
                    "ratio": rr["ratio"], "ratio_ci_poisson": rr["ci"], "ratio_ci_block": bb})
    return out


def table_fa_ratio_rki(T, ff: dict, src) -> None:
    rows = []
    for p in fa_ratio_pairs(ff):
        rows.append([
            f"{p['beta']:g}", num(p["det_edbh"], 2), f"{p['fa_edbh']:.1f} ({p['fa_count_edbh']})", _ci(p["ci_edbh"]),
            f"{p['alpha']:g}", num(p["det_sb"], 2), f"{p['fa_sb']:.1f} ({p['fa_count_sb']})", _ci(p["ci_sb"]),
            f"{p['ratio']:.2f}", _ci(p["ratio_ci_poisson"]), _ci(p["ratio_ci_block"]),
        ])
    T.write(
        "table_fa_ratio_rki.tex", label="tab:fa_ratio_rki", sources=src,
        display="point estimates with exact Poisson and paired 28-day block-bootstrap 95% CIs",
        caption=(
            r"Alarm burden of restarted e-d-BH and SB-DEVA-R at comparable 14-day detection on the RKI validation "
            r"split (Calendar ON). FA/yr is the number of false alarms per panel-year, with the false-alarm count in "
            r"brackets and an exact Poisson 95\% interval. The ratio divides the FA/yr of SB-DEVA-R by that of e-d-BH. "
            r"Its intervals are exact conditional (binomial) and paired moving-block bootstrap intervals, the latter "
            r"resampling 28-day blocks of both procedures jointly."
        ),
        colspec="ccccccccccc",
        header=[
            r"\multicolumn{4}{c}{Restarted e-d-BH} & \multicolumn{4}{c}{SB-DEVA-R} & \multicolumn{3}{c}{FA/yr ratio} \\",
            r"\cmidrule(lr){1-4}\cmidrule(lr){5-8}\cmidrule(lr){9-11}",
            r"$\beta$ & det$_{14}$ & FA/yr & 95\% CI & $\alpha$ & det$_{14}$ & FA/yr & 95\% CI & Ratio & Poisson CI & Block CI",
        ],
        rows=rows, size=r"\footnotesize", tabcolsep="2.4pt",
    )


def fig_ablation_reset(out, abl: dict, probs: list[str]) -> str:
    fig, axes = plt.subplots(1, 4, figsize=(st.COL2, 2.35), constrained_layout=True)
    mp = abl.get("mixed_panels", {})
    for idx, (cell, ttl) in enumerate([("r2_k0_80", "(a) r = 2"), ("r5_k0_80", "(b) r = 5"), ("r20_k0_80", "(c) r = 20")]):
        ax = axes[idx]
        cd = mp.get(cell)
        if cd:
            for arm, lbl in ARM_ORDER:
                acc_b = "|".join(arm.split("|")[:2])
                pts = sorted(cd["arms"][arm]["points"], key=lambda p: p["fdr"])
                ax.plot([100 * p["fdr"] for p in pts], [p["det_14"] for p in pts], color=_PAL[acc_b],
                        ls="-" if arm.endswith("|reset") else "--", marker="o" if arm.endswith("|reset") else "s",
                        ms=2.8, lw=1.3, label=lbl.replace(" (Arm B)", "").replace(" (Arm C)", ""))
        ax.axvline(4.0, color="#666666", ls=":", lw=0.8)
        ax.set_xlim(0, 25)
        ax.set_ylim(0, 1)
        ax.set_title(ttl)
        ax.set_xlabel(r"Realized $\mathrm{FDR}_s$ (%)")
        if idx == 0:
            ax.set_ylabel(r"Alt det$_{14}$")
    ax = axes[3]
    rk = abl.get("rki", {})
    for arm, lbl in ARM_ORDER:
        if arm not in rk:
            continue
        acc_b = "|".join(arm.split("|")[:2])
        pts = sorted(rk[arm], key=lambda p: p["fa_per_year"])
        ax.plot([p["fa_per_year"] for p in pts], [p["heldout"]["det_14"] for p in pts], color=_PAL[acc_b],
                ls="-" if arm.endswith("|reset") else "--", marker="o" if arm.endswith("|reset") else "s", ms=2.8, lw=1.3)
    ax.set_xscale("log")
    ax.set_xlim(1, 2000)
    ax.set_title("(d) RKI validation")
    ax.set_xlabel("False alarms per panel-year (log)")
    ax.set_ylabel(r"det$_{14}$")
    ax.set_ylim(0, 0.9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False, fontsize=7.0)
    st.save(fig, out, "fig_ablation_reset", probs)
    return "fig_ablation_reset.pdf"
