"""Tables and figures of the empirical study E4 (RKI COVID-19 hospitalisations, SurvStat influenza),
the audit diagnostics, the theory checks E0 and the CRAN comparators E5."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from . import style as st
from .latex import esc, num, pct, pval

WD = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# Pre-declared core comparison of the main empirical table
CORE = ["SB-DEVA-R v2", "SB-DEVA-R legacy", "B7_prov_bh", "B4_relaxed", "B5_nbexc", "B8_bayes_nowcast", "e-LOND"]
ABLATIONS = [("SB-DEVA-R v2", "SB-DEVA-R v2 (primary)"), ("v2 (pi=1)", r"$\hat\pi\equiv 1$ (no delay correction)"),
             ("v2 (same-lag)", "same-weekday empirical mean of $\\Delta X$"),
             ("v2 (lag-0, same-lag mean)", "lag-0 count, local lag-0 mean (B7-type)"),
             ("SB-DEVA-R v2 (dev-tuned alpha, FDP<=5%)", r"dev-tuned $\alpha$ (dev FDP $\le 5\%$)"),
             ("SB-DEVA-R v2 (dev-tuned alpha, FDP<=7%)", r"dev-tuned $\alpha$ (dev FDP $\le 7\%$)"),
             ("v2 (unclipped increments)", "negative increments not clipped"),
             ("v2 (C_max=5000)", r"$C_{\max}=5000$"), ("v2 (no closed-day skip)", "no closed-day skip-step"),
             ("v2 (lag-only delay)", "lag-only delay profile (no weekday)"),
             ("v2 (14-day closure window)", "closed-day rule on a 14-day window"),
             ("v2 (legacy band)", "v1 cumulative-fraction band"), ("SB-DEVA-P v2", "plug-in (no band)"),
             ("Seq-DEVA-R v2", "unboosted")]


def _g(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _lab(m: str) -> str:
    return esc(st.label(m))


def _km(x):
    v = x.get("km_median_delay")
    return "--" if v is None else f"{v:.0f}"


# ------------------------------------------------------------------------------------------------ tables
def table_main(T, rki: dict, src) -> None:
    M = rki["methods"]
    rows = []
    for m in CORE:
        x = M[m]
        bb = x.get("heldout_block_bootstrap", {})
        ho = x["heldout"]
        p = _g(rki, "paired_vs_v2", m, "p_cluster_signflip")
        pw = _g(rki, "paired_vs_v2", m, "p_wave_cluster")
        rows.append([_lab(m), pct(x["dev"]["far_outside"], 2), num(ho["det_7"], 2), num(ho["det_14"], 2), num(ho["det_21"], 2),
                     f"{pct(ho['fdp'], 1)} [{pct(bb['fdp_ci'][0], 1)}, {pct(bb['fdp_ci'][1], 1)}]" if bb else pct(ho["fdp"], 1),
                     f"{pct(ho['far_outside'], 2)} [{pct(bb['far_ci'][0], 2)}, {pct(bb['far_ci'][1], 2)}]" if bb else pct(ho["far_outside"], 2),
                     num(_g(x, "heldout_fa_per_year", "per_panel_year"), 1),
                     num(_g(x, "heldout_fa_episodes", "false_episodes_per_panel_year"), 1), _km(ho),
                     "--" if m == "SB-DEVA-R v2" else pval(p), "--" if m == "SB-DEVA-R v2" else pval(pw)])
    sp = rki["split"]
    T.write("table_heldout_main.tex", label="tab:heldout_main", sources=src, star=True,
            display="point estimates; [95% circular moving-block bootstrap interval, 28-day blocks, streams kept together]",
            seeds="bootstrap seed fixed in deva.evaluation.bootstrap; 1000 resamples",
            caption=(f"RKI COVID-19 hospitalisations, pre-declared core comparison. The table gives the development FAR "
                     f"({sp['dev_start']} to 2022-12-31) and the held-out performance ({sp['dev_end']} to {sp['ho_end']}, "
                     f"{sp['n_events_ho']} onsets). Held-out columns are detection within 7/14/21 days, alarm-level FDP "
                     "and outside-event FAR (\\%) with block-bootstrap intervals, false alarms (state-days) and false-alarm "
                     "episodes per panel-year, and the Kaplan--Meier median delay (days). The last two columns are exploratory paired $p$-values for the "
                     "14-day detection difference against SB-DEVA-R v2 (exact wave-cluster sign-flip and wave-cluster "
                     "bootstrap). Classical thresholds are tuned on the development split (B4: dev FDP $\\le 7\\%$)."),
            colspec="lccccccccccc",
            header=[r"Method & dev FAR & det$_7$ & det$_{14}$ & det$_{21}$ & FDP & FAR & FA/yr & Ep/yr & KM & $p_{\mathrm{signflip}}$ & $p_{\mathrm{cluster}}$"],
            rows=rows, size=r"\scriptsize", tabcolsep="3pt")


MATCHED = (("SB-DEVA-R v2", r"$\alpha$"), ("SB-DEVA-R legacy", r"$\alpha$"), ("B7_prov_bh", r"$\alpha$"),
           ("B4_farrington", r"$\alpha$"), ("B5_nbexc", "threshold"), ("B8_bayes_nowcast", r"$\alpha$"), ("e-LOND", r"$\alpha$"))


def table_matched(T, rki: dict, flu: dict | None, src) -> None:
    rows = []
    panels = [("RKI COVID-19 (14-day detection)", rki, "det_14")] + ([("SurvStat influenza (2-week detection)", flu, "det_2")] if flu else [])
    for k, (title, D, dk) in enumerate(panels):
        mf = D["matched_far"]
        if k:
            rows.append("MID")
        rows.append(rf"\multicolumn{{9}}{{l}}{{\emph{{{title}; budget = dev FAR of v2 = {pct(mf['target_dev_far'], 2)}\%}}}} \\")
        for m, lab_set in MATCHED:
            x = mf.get(m)
            if not x:
                continue
            rows.append([_lab(m), f"{lab_set} $= {x['setting']:g}$", pct(x["dev"]["far_outside"], 2), num(x["dev"][dk], 2),
                         num(x["heldout"][dk], 2), pct(x["heldout"]["fdp"], 1), pct(x["heldout"]["far_outside"], 2),
                         num(_g(x, "heldout_fa_episodes", "false_episodes_per_panel_year"), 1), _km(x["heldout"])])
    T.write("table_matched_far.tex", label="tab:matched_far", sources=src, display="point estimates",
            caption=("Unified matched false-alarm table (pre-declared core comparators): each comparator's setting is the "
                     "most liberal grid value whose development FAR does not exceed that of SB-DEVA-R v2 at "
                     "$\\alpha=0.05$; when no grid value meets the budget the lowest-FAR setting is shown. Held-out columns "
                     "are evaluated once. FDP and FAR in \\%; Ep/yr = false-alarm episodes per panel-year; KM = "
                     "Kaplan--Meier median delay (days / weeks)."),
            colspec="llccccccc",
            header=[r"Method & setting & dev FAR & dev det & held-out det & FDP & FAR & Ep/yr & KM"],
            rows=rows, size=r"\footnotesize")


def table_supp_methods(T, rki: dict, flu: dict, src) -> None:
    rows = []
    for m, x in rki["methods"].items():
        if m.startswith("v2 (") or "dev-tuned" in m:
            continue
        rows.append([_lab(m), num(x["dev"]["det_14"], 2), pct(x["dev"]["fdp"], 1), pct(x["dev"]["far_outside"], 2),
                     num(x["heldout"]["det_14"], 2), pct(x["heldout"]["fdp"], 1), pct(x["heldout"]["far_outside"], 2),
                     num(_g(x, "heldout_fa_per_year", "per_panel_year"), 1),
                     num(_g(x, "heldout_fa_episodes", "false_episodes_per_panel_year"), 1)])
    T.write("table_heldout_supp.tex", label="tab:heldout_supp", sources=src, display="point estimates",
            caption=("RKI COVID-19, every method: development and held-out 14-day detection, alarm-level FDP and "
                     "outside-event FAR (\\%), and held-out false alarms and false-alarm episodes per panel-year. The e-process e-BH rule tests "
                     "whether a stream has ever left the null since the start, so its alarms persist after a wave."),
            colspec="lcccccccc",
            header=[r"& \multicolumn{3}{c}{Development} & \multicolumn{5}{c}{Held-out}",
                    r"\cmidrule(lr){2-4}\cmidrule(lr){5-9}",
                    r"Method & det$_{14}$ & FDP & FAR & det$_{14}$ & FDP & FAR & FA/yr & Ep/yr"],
            rows=rows, size=r"\scriptsize")


def table_ablations(T, rki: dict, flu: dict, src) -> None:
    rows = []
    for m, lab in ABLATIONS:
        x = rki["methods"].get(m)
        f = flu["methods"].get(m) if flu else None
        if x is None:
            continue
        row = [lab, num(x["dev"]["det_14"], 2), pct(x["dev"]["far_outside"], 2), num(x["heldout"]["det_14"], 2),
               pct(x["heldout"]["fdp"], 1), pct(x["heldout"]["far_outside"], 2)]
        row += [num(f["heldout"]["det_2"], 2), pct(f["heldout"]["far_outside"], 2)] if f else ["--", "--"]
        rows.append(row)
    sel = {k: _g(rki, "dev_tuned_alpha", k, "selected") for k in ("fdp_cap_0.05", "fdp_cap_0.07")}
    T.write("table_ablations.tex", label="tab:ablations", sources=src, display="point estimates",
            caption=("In-architecture ablations of SB-DEVA-R v2 (one component changed at a time; all other "
                     "settings fixed). RKI: development and held-out 14-day detection, FDP and FAR (\\%); influenza: "
                     "held-out 2-week detection and FAR (\\%; rows without a weekly analogue are omitted). Dev-tuned "
                     f"$\\alpha$ selected on development data: {esc(sel['fdp_cap_0.05'] or '--')} (FDP $\\le 5\\%$), "
                     f"{esc(sel['fdp_cap_0.07'] or '--')} (FDP $\\le 7\\%$)."),
            colspec="lccccccc",
            header=[r"& \multicolumn{2}{c}{RKI dev} & \multicolumn{3}{c}{RKI held-out} & \multicolumn{2}{c}{Influenza}",
                    r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
                    r"Variant & det$_{14}$ & FAR & det$_{14}$ & FDP & FAR & det$_{2}$ & FAR"],
            rows=rows, size=r"\scriptsize")


WD_METHODS = ["SB-DEVA-R v2", "SB-DEVA-R legacy", "B7_prov_bh", "B4_relaxed", "B5_nbexc", "B8_bayes_nowcast"]


def table_weekday(T, diag: dict, src) -> None:
    arr = diag["arrivals_by_weekday"]
    wo = diag["weekday_open_days"]
    rows = [["Arrivals per state-day, dev"] + [num(arr["dev"][w]["clipped_per_state_day"], 1) for w in WD] + ["--", "--"],
            ["Arrivals per state-day, held-out"] + [num(arr["heldout"][w]["clipped_per_state_day"], 1) for w in WD] + ["--", "--"],
            ["Open held-out days"] + [str(wo["SB-DEVA-R v2"]["by_weekday"][w]["open_days"]) for w in WD] + ["--", "--"], "MID"]
    for m in WD_METHODS:
        x = wo.get(m)
        if not x:
            continue
        r = [_lab(m)] + [pct(x["by_weekday"][w]["far"], 2) if x["by_weekday"][w]["far"] is not None else "--" for w in WD]
        t = x.get("homogeneity_chi2") or {}
        r += [num(x.get("max_over_min_far_open"), 2), pval(t.get("p_value"))]
        rows.append(r)
    T.write("table_weekday.tex", label="tab:weekday", sources=src, star=True, display="point estimates",
            caption=("RKI reporting calendar. Top: mean new notifications per state and reporting day "
                     "(increments clipped at zero) and number of open held-out reporting days by weekday (days flagged "
                     "closed by the 8-week rule are skipped by SB-DEVA-R v2 and excluded). Bottom: held-out "
                     "outside-event FAR (\\%) on open reporting days by weekday, ratio of the largest to the smallest "
                     "open-day FAR (weekdays with at least 20 open days) and the $p$-value of a $\\chi^2$ test of equal "
                     "FAR across weekdays."),
            colspec="l" + "c" * 9, header=["& " + " & ".join(WD) + r" & max/min & $p_{\chi^2}$"], rows=rows,
            size=r"\scriptsize")


def table_quiet(T, rki: dict, src, diag: dict | None = None) -> None:
    rows = []
    for m in ("SB-DEVA-R v2", "SB-DEVA-R legacy", "B7_prov_bh", "B4_relaxed", "B8_bayes_nowcast"):
        q = rki["methods"][m]["heldout_quiet_subsets"]
        r = [_lab(m)]
        for L in ("45", "60", "70", "90"):
            r += [f"{q[L]['false_alarms']}/{q[L]['n_cells']}", pct(q[L]["far"], 2), pct(q[L]["mean_fdp_quiet"], 2)]
        rows.append(r)
    fm = (diag or {}).get("finite_memory_bounds")
    if fm:
        rows.append("MID")
        r = [r"Bound $\alpha(1+\varepsilon(L_{\mathrm{open}}))$"]
        for L in ("45", "60", "70", "90"):
            r += [rf"$L_{{\mathrm{{open}}}}={fm[L]['min_open_steps_in_window']}$", "--", pct(fm[L]["fdr_bound"], 2)]
        rows.append(r)
    T.write("table_quiet.tex", label="tab:quiet", sources=src, star=True, display="point estimates",
            caption=("Held-out RKI cells whose preceding $L$ calendar days contain no elevated cell (finite-memory "
                     "regime of Proposition~\\ref{prop:finite}): false alarms / quiet cells, FAR (\\%), and the mean over held-out "
                     "days of the quiet-cell false discovery proportion (\\%). The last row gives the bound of the proposition "
                     "for the smallest number $L_{\\mathrm{open}}$ of open reporting days in any $L$-day window of the "
                     "held-out period (closed days are skipped and do not count)."),
            colspec="l" + "ccc" * 4,
            header=[r"& \multicolumn{3}{c}{$L\ge 45$} & \multicolumn{3}{c}{$L\ge 60$} & \multicolumn{3}{c}{$L\ge 70$} & \multicolumn{3}{c}{$L\ge 90$}",
                    r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
                    "Method" + " & FA/cells & FAR & FDP" * 4],
            rows=rows, size=r"\scriptsize", tabcolsep="2.5pt")


def _setting(s: str) -> str:
    """'B4_alpha=0.1' -> alpha = 0.1; 'B5_thr=0.05' -> threshold 0.05 (LaTeX)."""
    if "=" not in str(s):
        return esc(s)
    k, v = str(s).split("=", 1)
    return f"$\\alpha={v}$" if k.endswith("alpha") else f"threshold ${v}$"


def table_reverse(T, rki: dict, src) -> None:
    rs = rki.get("reverse_split")
    if not rs:
        return
    rows = []
    for m, x in rs["methods"].items():
        rows.append([_lab(m), _setting(x.get("setting", "--")), num(x["det_7"], 2), num(x["det_14"], 2), num(x["det_21"], 2),
                     pct(x["fdp"], 1), pct(x["far_outside"], 2), _km(x)])
    T.write("table_reverse_split.tex", label="tab:reverse_split", sources=src, display="point estimates",
            caption=(f"Reverse-chronological validation on RKI: band and classical thresholds calibrated on "
                     f"{rs['calibration_split']}, evaluated on {rs['test_split']} ({rs['n_events_test']} onsets). "
                     "Calibrating on 2023--2024 selected the same grid-edge settings for B4, B5 and B8 as on 2021--2022, "
                     "so their 2021--2022 FARs match the development column of Table~\\ref{tab:heldout_main}. "
                     "All other settings of v2 were fixed before any held-out evaluation."),
            colspec="llcccccc", header=["Method & setting & det$_7$ & det$_{14}$ & det$_{21}$ & FDP & FAR & KM"],
            rows=rows, size=r"\footnotesize")


def table_sensitivity(T, rki: dict, src) -> None:
    sens = rki["sensitivity"]
    ms = [m for m in ("SB-DEVA-R v2", "SB-DEVA-R legacy", "B7_prov_bh", "B4_relaxed", "B5_nbexc", "B8_bayes_nowcast")
          if m in sens[0]]
    rows = []
    for m in ms:
        r = [_lab(m), num(rki["methods"][m]["heldout"]["det_14"], 2), pct(rki["methods"][m]["heldout"]["fdp"], 1)]
        for s in sens:
            r += [num(s[m]["det_14"], 2), pct(s[m]["fdp"], 1)]
        co = rki["methods"][m].get("heldout_carryover_labels")
        r += [pct(co["fdp"], 1), pct(co["far_outside"], 2)] if co else ["--", "--"]
        rows.append(r)
    times = r"$\times$"
    labs = [esc(s["label"].replace("Threshold ", "")).replace("x", times) for s in sens]
    nc = 2 * (1 + len(sens))
    head = [r"& \multicolumn{2}{c}{Primary (1.5$\times$)}" + "".join(
        rf" & \multicolumn{{2}}{{c}}{{{lab} ({s['events']} onsets)}}" for lab, s in zip(labs, sens))
        + r" & \multicolumn{2}{c}{Carried-over labels}",
        r"\cmidrule(lr){2-3}" + "".join(rf"\cmidrule(lr){{{4 + 2 * k}-{5 + 2 * k}}}" for k in range(len(sens)))
        + rf"\cmidrule(lr){{{nc + 2}-{nc + 3}}}",
        "Method" + " & det$_{14}$ & FDP" * (1 + len(sens)) + " & FDP & FAR"]
    sp = rki["split"]
    T.write("table_sensitivity.tex", label="tab:sensitivity", sources=src, display="point estimates",
            caption=("Held-out RKI results under alternative onset thresholds of the event definition, and under "
                     "labels that carry elevated periods running at the split boundary into the held-out split "
                     f"({sp.get('carryover_label_cells', '--')} state-days in {sp.get('carryover_label_states', '--')} "
                     "states; detection is unchanged). FDP and FAR in \\%."),
            colspec="l" + "cc" * (2 + len(sens)), header=head, rows=rows, size=r"\footnotesize")


def table_timing(T, rki: dict, src) -> None:
    rows = []
    for m in ("SB-DEVA-R v2", "SB-DEVA-R legacy", "B7_prov_bh", "B4_relaxed", "B8_bayes_nowcast"):
        t = rki["methods"][m]["heldout_timing"]
        fw = t.get("first_alarm_weekday_counts", {})
        rows.append([_lab(m), pct(t["share_early_alarm"], 0), pct(t["share_day0_alarm"], 0), pct(t["share_day0_continuation"], 0)]
                    + [str(fw.get(str(k), 0)) for k in range(7)])
    T.write("table_timing.tex", label="tab:timing", sources=src, star=True, display="counts and shares over held-out onsets",
            caption=("Alarm timing around the 50 held-out RKI onsets. The first three columns give the share (\\%) of "
                     "onsets with an alarm in the 7 days before onset, on the onset day, and on the onset day continuing "
                     "an alarm of the previous day. The remaining columns count the reporting weekday of the first alarm "
                     "within 60 days of onset."),
            colspec="lccc" + "c" * 7, header=[r"Method & early & day 0 & continuation & " + " & ".join(WD)],
            rows=rows, size=r"\scriptsize")


def table_influenza(T, flu: dict, src) -> None:
    rows = []
    for m in ["SB-DEVA-R v2", "SB-DEVA-R legacy", "SB-DEVA-P v2", "B7_prov_bh", "B4_relaxed", "B5_nbexc", "B8_bayes_nowcast",
              "e-LOND", "SR-e-detector"]:
        x = flu["methods"].get(m)
        if not x:
            continue
        ho = x["heldout"]
        rows.append([_lab(m), num(x["dev"]["det_2"], 2), pct(x["dev"]["far_outside"], 2), num(ho["det_1"], 2), num(ho["det_2"], 2),
                     num(ho["det_4"], 2), pct(ho["fdp"], 1), pct(ho["far_outside"], 2), str(ho["false_alarms"]), _km(ho)])
    sp = flu["split"]
    T.write("table_influenza.tex", label="tab:influenza", sources=src, display="point estimates",
            caption=(f"SurvStat influenza (weekly, 12 state panels): development ({sp['dev_start']} to {sp['dev_end']}) "
                     f"and held-out ({sp['dev_end']} to {sp['ho_end']}, {sp['n_events_ho']} onsets) detection within "
                     "1/2/4 weeks, FDP and FAR (\\%), held-out false alarms and Kaplan--Meier median delay (weeks)."),
            colspec="lccccccccc",
            header=[r"Method & dev det$_2$ & dev FAR & det$_1$ & det$_2$ & det$_4$ & FDP & FAR & FA & KM"],
            rows=rows, size=r"\scriptsize")


def table_flu_cells(T, diag: dict, src) -> None:
    c = diag.get("influenza_false_alarm_cells")
    if not c:
        return
    v2 = {tuple(x) for x in c["SB-DEVA-R v2"]}
    leg = {tuple(x) for x in c["SB-DEVA-R legacy"]}
    b7 = {tuple(x) for x in c["B7_prov_bh"]}
    rows = [[esc(s), d, "x" if (s, d) in v2 else "", "x" if (s, d) in leg else "", "x" if (s, d) in b7 else ""]
            for s, d in sorted(v2 | leg | b7, key=lambda z: (z[1], z[0]))]
    T.write("table_flu_false_alarms.tex", label="tab:flu_fa_cells", sources=src, display="cell list",
            caption=("Held-out influenza false-alarm cells (state, reporting week) of SB-DEVA-R v2, the "
                     "SB-DEVA-R v1 and B7."),
            colspec="llccc", header=["State & week & v2 & v1 & B7"], rows=rows, size=r"\footnotesize")


def table_paired(T, rki: dict, src) -> None:
    rows = []
    for m, p in rki["paired_vs_v2"].items():
        rows.append([_lab(m), num(p["det_b"], 2), f"{p['diff']:+.2f}",
                     f"[{p['cluster_boot_ci'][0]:+.2f}, {p['cluster_boot_ci'][1]:+.2f}]" if p.get("cluster_boot_ci") else "--",
                     str(p.get("n_wave_clusters", "--")), pval(p.get("p_cluster_signflip")), pval(p.get("p_wave_cluster")),
                     pval(p.get("p_holm")), pval(p.get("p_mcnemar"))])
    T.write("table_paired.tex", label="tab:paired", sources=src, display="exploratory inference",
            caption=("Exploratory paired comparisons of held-out 14-day detection against SB-DEVA-R v2 "
                     f"(det$_{{14}}$ = {num(rki['methods']['SB-DEVA-R v2']['heldout']['det_14'], 2)}): difference v2 minus "
                     "comparator with wave-cluster bootstrap interval, number of wave clusters, exact cluster sign-flip "
                     "$p$, wave-cluster bootstrap $p$ with Holm adjustment, and McNemar $p$. The held-out period was "
                     "examined in earlier versions of this analysis, so these $p$-values are exploratory."),
            colspec="lcccccccc",
            header=[r"Comparator & det$_{14}$ & diff & cluster CI & clusters & $p_{\mathrm{signflip}}$ & $p_{\mathrm{cluster}}$ & Holm & McNemar"],
            rows=rows, size=r"\scriptsize")


def table_data_diag(T, rki: dict, diag: dict, src) -> None:
    nr = diag["negative_revisions_heldout"]
    r1 = diag.get("r1_clip_shares", {})
    cd = diag.get("closed_days", {})
    bv = rki.get("boost_violation", {})
    rows = [
        ["Negative lag increments, held-out, by reporting date", f"{nr['by_reporting_date']['negative']:,}/{nr['by_reporting_date']['cells']:,} ({pct(nr['by_reporting_date']['share'], 3)}\\%)"],
        ["Negative lag increments, held-out, by reference date", f"{nr['by_reference_date']['negative']:,}/{nr['by_reference_date']['cells']:,} ({pct(nr['by_reference_date']['share'], 3)}\\%)"],
        [r"$\hat r_1$ median, dev / held-out", f"{num(_g(r1, 'dev', 'median'), 2)} / {num(_g(r1, 'heldout', 'median'), 2)}"],
        [r"$\hat r_1$ at lower clip 2, dev / held-out (\%)", f"{pct(_g(r1, 'dev', 'lower'), 1)} / {pct(_g(r1, 'heldout', 'lower'), 1)}"],
        [r"$\hat r_1$ at upper clip 250, dev / held-out (\%)", f"{pct(_g(r1, 'dev', 'upper'), 1)} / {pct(_g(r1, 'heldout', 'upper'), 1)}"],
        ["Closed reporting days, dev (Sun/Mon)", f"{_g(cd, 'dev', 'Sun')}/{_g(cd, 'dev', 'Mon')}"],
        ["Closed reporting days, held-out (Sun/Mon)", f"{_g(cd, 'heldout', 'Sun')}/{_g(cd, 'heldout', 'Mon')}"],
        ["Max change of the recursion state over closed days", num(cd.get("max_abs_change_A_prev_over_closed_days"), 1)],
        ["v2 alarms on closed days", str(cd.get("alarms_on_closed_days_v2", "--"))],
        ["Max relative boost-constraint violation, v2 (RKI)", f"{bv.get('SB-DEVA-R v2'):.1e}" if bv.get("SB-DEVA-R v2") is not None else "--"],
        ["RKI band $[\\phi_L, \\phi_U]$, v2", f"[{rki['band']['SB-DEVA-R v2']['global']['phi_lo']:.3f}, {rki['band']['SB-DEVA-R v2']['global']['phi_hi']:.3f}]"],
    ]
    T.write("table_data_diagnostics.tex", label="tab:data_diag", sources=src, display="counts and shares",
            caption=("RKI data and implementation diagnostics: negative revisions (two definitions), clip shares of the "
                     "shape estimate $\\hat r_1$, closed reporting days detected by the 8-week rule, the closed-day "
                     "skip-step check, the boost-constraint violation of the 18-step bisection, and the calibrated band."),
            colspec="lr", header=["Quantity & Value"], rows=rows, size=r"\footnotesize")


# Titles of the numerical checks with the result numbering of the revised manuscript (labels resolved by LaTeX).
CHECK_TITLES = {
    "C1": r"Shared-frailty thinning closure of the arrival sum (Lemma~\ref{lem:refdate}(c))",
    "C2": r"Distance between beta-binomial and thinned negative-binomial laws (model choice)",
    "C3": r"Conditional validity of robust and boosted e-values (Proposition~\ref{prop:finite}, $L=\infty$)",
    "C4": r"e-BH false discovery rate under independence, dependence and sequential use (Proposition~\ref{prop:finite})",
    "C5": r"Misspecification inflation factor, exact summation against Monte Carlo (out-of-band check)",
    "C6": r"False discovery rate under out-of-band misspecification (out-of-band check)",
    "C7": r"Delay dominance of the Kullback--Leibler information (idealised check)",
    "C8": r"Truncated sequential delay bound, idealised recursion (idealised check)",
    "C9": r"Stopping-time consistency, idealised recursion (idealised check)",
    "C10": r"Finite-memory bound $\mathbb{E}[A(s-1)]\le 1+\varepsilon(L)$ (Proposition~\ref{prop:finite})",
    "C11": r"Exact reference-date conditional law against working negative binomials (Lemma~\ref{lem:refdate}(a))",
}


def table_checks(T, chk: dict, src) -> None:
    rows = []
    for k in [f"C{i}" for i in range(1, 12)]:
        c = chk.get(k)
        if not c:
            continue
        rows.append([k, CHECK_TITLES.get(k, esc(c.get("title", ""))), "PASS" if c.get("pass") else "FAIL"])
    T.write("table_checks.tex", label="tab:checks", sources=src, display="pass/fail of numerical checks",
            caption=("Numerical verification of the theoretical results. C10 checks the finite-memory bound "
                     "$\\mathbb{E}[A(s-1)]\\le 1+\\varepsilon(L)$; C11 compares the exact reference-date conditional law "
                     "with the working negative binomial (total-variation tolerance 0.05) and fails for $r_1\\in\\{1,2\\}$."),
            colspec="lp{12.2cm}c", header=["Check & Result verified & Outcome"], rows=rows, size=r"\footnotesize")


def _r_label(key: str) -> str:
    """'farringtonFlexible_prov_d0_alpha_0.05' -> readable row label."""
    a = key.rsplit("_alpha_", 1)
    alpha = f", $\\alpha={float(a[1]):g}$" if len(a) == 2 else ""
    base = a[0]
    if base.startswith("farringtonFlexible"):
        rest = base[len("farringtonFlexible"):].strip("_")
        var = {"": r"\texttt{prov\_d7}", "prov_d0": r"\texttt{prov\_d0}",
               "limit54_0_4": r"\texttt{prov\_d7}, \texttt{limit54}$=(0,4)$"}.get(rest, esc(rest))
        return r"\texttt{farringtonFlexible}, " + var + alpha
    return r"\texttt{" + esc(base) + "}" + alpha


def table_r_official(T, ro: dict, rki: dict, src, from_baseline: bool) -> None:
    rows = []
    for key, x in sorted(ro["methods"].items()):
        ho = x["heldout"]
        far = ho.get("far_outside", ho.get("far"))
        km = ho.get("km_median_delay", ho.get("km"))
        rows.append([_r_label(key), num(ho["det_7"], 2), num(ho["det_14"], 2), pct(ho["fdp"], 1), pct(far, 2),
                     "--" if km is None else f"{km:.0f}"])
    rows.append("MID")
    for m in ("SB-DEVA-R v2", "B4_relaxed", "B5_nbexc"):
        ho = rki["methods"][m]["heldout"]
        rows.append([_lab(m), num(ho["det_7"], 2), num(ho["det_14"], 2), pct(ho["fdp"], 1), pct(ho["far_outside"], 2), _km(ho)])
    note = (" Rows from the archived v1 run." if from_baseline else "")
    if ro.get("bodaDelay_states_ok") is not None:
        note += (f" \\texttt{{bodaDelay}} converged in {ro['bodaDelay_states_ok']} of 16 states (other states contribute no "
                 "alarms).")
    if "boda_alpha_0.05" in ro.get("excluded_rows", {}):
        note += " The INLA-based \\texttt{boda} method was not run."
    T.write("table_r_official.tex", label="tab:r_official", sources=src, display="point estimates",
            caption=("CRAN \\texttt{surveillance} reference implementations on held-out RKI data (single series, no "
                     "cross-state multiplicity layer): \\texttt{farringtonFlexible} on 7-day provisional counts "
                     "(\\texttt{prov\\_d7}), on same-day counts (\\texttt{prov\\_d0}) and without the minimum-count rule "
                     "(\\texttt{limit54}$=(0,4)$, which disables the rule), and \\texttt{bodaDelay}. FDP and FAR in \\%." + note),
            colspec="lccccc", header=["Method & det$_7$ & det$_{14}$ & FDP & FAR & KM"], rows=rows, size=r"\scriptsize")


# ------------------------------------------------------------------------------------------------ figures
FIG_CORE = list(CORE)
SHORT = {"SB-DEVA-R v2": "v2", "SB-DEVA-R legacy": "v1", "B7_prov_bh": "B7", "B4_relaxed": "B4", "B5_nbexc": "B5",
         "B8_bayes_nowcast": "B8", "e-LOND": "eL", "SR-e-detector": "SR", "B4_farrington": "B4"}


def fig_dev_vs_holdout(out, rki: dict, flu: dict, probs) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(st.COL2, 2.9), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1, 0.9]})
    x = np.arange(len(FIG_CORE))
    ax = axes[0]
    ax.bar(x - 0.2, [rki["methods"][m]["dev"]["det_14"] for m in FIG_CORE], 0.4, color="#B4C0E4", edgecolor="#4D4D4D", lw=0.4, label="Development 2021-22")
    ax.bar(x + 0.2, [rki["methods"][m]["heldout"]["det_14"] for m in FIG_CORE], 0.4, color="#2F5D9A", edgecolor="#4D4D4D", lw=0.4, label="Held-out 2023-24")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[m] for m in FIG_CORE])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("14-day detection probability")
    st.panel(ax, "a", "RKI COVID-19")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    ax = axes[1]
    for k, (key, cikey, colr, lab) in enumerate((("fdp", "fdp_ci", "#D99A9A", "Alarm-level FDP"), ("far_outside", "far_ci", "#9BCB9F", "Outside-event FAR"))):
        v = np.array([rki["methods"][m]["heldout"][key] for m in FIG_CORE]) * 100
        ci = np.array([rki["methods"][m]["heldout_block_bootstrap"][cikey] for m in FIG_CORE]) * 100
        ax.bar(x + (k - 0.5) * 0.4, v, 0.4, color=colr, edgecolor="#4D4D4D", lw=0.4, label=lab,
               yerr=[v - ci[:, 0], ci[:, 1] - v], capsize=1.5, error_kw={"lw": 0.6})
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[m] for m in FIG_CORE])
    ax.set_ylabel("Held-out rate (%), 95% block-bootstrap CI")
    st.panel(ax, "b", "RKI COVID-19 held-out errors")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    ax = axes[2]
    fm = [m for m in FIG_CORE if m in flu["methods"]]
    xf = np.arange(len(fm))
    ax.bar(xf, [flu["methods"][m]["heldout"]["det_2"] for m in fm], 0.6,
           color=[st.color(m) for m in fm], edgecolor="#4D4D4D", lw=0.4)
    ax.set_xticks(xf)
    ax.set_xticklabels([SHORT[m] for m in fm])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("2-week detection probability")
    st.panel(ax, "c", "Influenza held-out")
    st.save(fig, out, "fig_04_dev_vs_holdout", probs)
    return "fig_04_dev_vs_holdout.pdf"


def fig_frontier(out, rki: dict, flu: dict, probs) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(st.COL2, 2.9), constrained_layout=True)
    specs = [(rki, "heldout", "det_14", "a", "RKI held-out outside-event FAR (%)", "14-day detection"),
             (rki, "dev", "det_14", "b", "RKI development outside-event FAR (%)", "14-day detection"),
             (flu, "heldout", "det_2", "c", "Influenza held-out FAR (%)", "2-week detection")]
    for ax, (D, split, dk, let, xl, yl) in zip(axes, specs):
        for m in ("SB-DEVA-R v2", "SB-DEVA-R legacy"):
            pts = sorted(D["frontier"][m], key=lambda p: p["alpha"])
            ax.plot([100 * p[split]["far_outside"] for p in pts], [p[split][dk] for p in pts], marker=st.MARKERS[m],
                    color=st.color(m), label=st.label(m), lw=1.6 if m == "SB-DEVA-R v2" else 1.0, zorder=4)
            p05 = [p for p in pts if abs(p["alpha"] - 0.05) < 1e-9][0]
            ax.scatter([100 * p05[split]["far_outside"]], [p05[split][dk]], s=60, facecolors="none", edgecolors=st.color(m), lw=1.2, zorder=5)
        for m, pts in D.get("classical_frontier", {}).items():
            ax.plot([100 * p[split]["far_outside"] for p in pts], [p[split][dk] for p in pts], marker=st.MARKERS.get(m, "o"),
                    color=st.color(m), lw=0.9, ms=3, label=st.label(m))
        ax.set_ylim(0, 1.0)
        ax.set_xlim(left=0)
        ax.set_ylabel(yl)
        st.panel(ax, let, xl)
    h, lab = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], ls="none", marker="o", mfc="none", mec="black", ms=7))
    lab.append(r"nominal $\alpha$ = 0.05")
    fig.legend(h, lab, loc="outside upper center", ncol=4)
    st.save(fig, out, "fig_05_frontier", probs)
    return "fig_05_frontier.pdf"


def fig_weekday(out, diag: dict, probs) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(st.COL2, 2.7), constrained_layout=True, gridspec_kw={"width_ratios": [0.8, 1.2]})
    arr = diag["arrivals_by_weekday"]
    x = np.arange(7)
    ax = axes[0]
    for k, (sp, colr, lab) in enumerate((("dev", "#B4C0E4", "Development 2021-22"), ("heldout", "#2F5D9A", "Held-out 2023-24"))):
        ax.bar(x + (k - 0.5) * 0.4, [arr[sp][w]["clipped_per_state_day"] for w in WD], 0.4, color=colr, edgecolor="#4D4D4D", lw=0.4, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(WD)
    ax.set_ylabel("New notifications per state and day")
    ax.legend(loc="upper right")
    st.panel(ax, "a", "Reporting weekday")
    ax = axes[1]
    ms = [m for m in WD_METHODS if m in diag["weekday_open_days"]]
    w = 0.8 / len(ms)
    for k, m in enumerate(ms):
        bw = diag["weekday_open_days"][m]["by_weekday"]
        v = [100 * bw[d]["far"] if bw[d]["far"] is not None and bw[d]["open_days"] >= 20 else np.nan for d in WD]
        ax.bar(x + (k - (len(ms) - 1) / 2) * w, v, w, color=st.color(m), edgecolor="#4D4D4D", lw=0.3, label=st.label(m))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}\n({diag['weekday_open_days']['SB-DEVA-R v2']['by_weekday'][d]['open_days']})" for d in WD])
    ax.set_ylabel("Held-out open-day FAR (%)")
    ax.legend(loc="upper right", ncol=2)
    ymax = np.nanmax([100 * diag["weekday_open_days"][m]["by_weekday"][d]["far"] for m in ms for d in WD
                      if diag["weekday_open_days"][m]["by_weekday"][d]["far"] is not None])
    ax.set_ylim(0, ymax * 1.6)
    st.panel(ax, "b", "Reporting weekday (open held-out days)")
    st.save(fig, out, "fig_06_weekday", probs)
    return "fig_06_weekday.pdf"


def fig_coverage(out, rki: dict, arrs, probs) -> str:
    dates = np.array([str(d) for d in arrs["dates"]])
    de = int(np.searchsorted(dates, rki["split"]["dev_end"]))
    he = int(np.searchsorted(dates, rki["split"]["ho_end"])) + 1
    states = [str(s).replace("DE-", "") for s in arrs["states"]]
    panels = [("truth_ho", "Elevated (matured counts)", "#5E9C9F"), ("alarms__SB-DEVA-R v2", "SB-DEVA-R v2", st.color("SB-DEVA-R v2")),
              ("alarms__SB-DEVA-R legacy", "SB-DEVA-R v1", "#B5585A"), ("alarms__B7_prov_bh", "B7 provisional-ratio BH", "#4F8F55")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(st.COL2, 5.2), sharex=True, constrained_layout=True)
    dt = mdates.date2num(np.array(dates[de:he], dtype="datetime64[D]").astype("datetime64[D]").astype(object))
    for ax, (key, lab, colr) in zip(axes, panels):
        M = arrs[key][:, de:he]
        yy, xx = np.where(M)
        ax.scatter(dt[xx], yy, s=1.5, c=colr, marker="s", lw=0, rasterized=True)  # dense marks: raster layer, vector axes
        ax.set_yticks(np.arange(0, len(states), 3))
        ax.set_yticklabels([states[k] for k in range(0, len(states), 3)])
        ax.set_ylim(len(states) - 0.5, -0.5)
        ax.set_ylabel(lab, fontsize=7.5)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[-1].set_xlabel("Held-out reporting date")
    st.save(fig, out, "fig_08_coverage", probs)
    return "fig_08_coverage.pdf"


def fig_example(out, rki: dict, arrs, probs, state: str = "DE-NW") -> str:
    """Largest held-out wave of one state: final and same-day counts with the first alarm of each method."""
    from ..evaluation.events import build_events_daily
    from ..experiments.common import load_rki
    import pandas as pd
    R = load_rki()
    de, he, oe = R["dev_end"], R["ho_end"], R["onset_end"]
    evs = [e for e in build_events_daily(R["fc"], R["dates"], win_start=de, win_end=he) if de <= e["onset_idx"] < oe]
    names = [str(s) for s in R["names"]]
    i_st = names.index(state) if state in names else 0
    cand = [e for e in evs if e["state_idx"] == i_st] or evs
    ev = max(cand, key=lambda e: e.get("peak_smooth", 0.0))
    i, t0 = ev["state_idx"], ev["onset_idx"]
    w0, w1 = max(de, t0 - 28), min(he, t0 + 70)
    d = pd.to_datetime(np.array([str(x) for x in R["dates"][w0:w1]]))
    fc = R["fc"][i, w0:w1]
    d0 = R["Y"][i, w0:w1, 0]
    fig, ax = plt.subplots(figsize=(st.COL2, 2.8), constrained_layout=True)
    ax.bar(d, fc, width=1.0, color="#B4C0E4", label="Final daily count")
    ax.bar(d, d0, width=1.0, color="#2F5D9A", alpha=0.8, label="Same-day (lag 0) count")
    sm = pd.Series(R["fc"][i]).rolling(7, center=True, min_periods=4).mean().to_numpy()[w0:w1]
    ax.plot(d, sm, color="black", lw=1.0, label="7-day centred mean of final counts")
    ax.axvline(pd.Timestamp(str(R["dates"][t0])), color="black", ls=":", lw=1.0, label="Onset (event definition)")
    ymax = float(np.max(fc)) * 1.05
    for k, (m, lab) in enumerate((("SB-DEVA-R v2", "v2"), ("SB-DEVA-R legacy", "v1"), ("B7_prov_bh", "B7"),
                                  ("B4_relaxed", "B4"))):
        seg = arrs[f"alarms__{m}"][i, t0:w1]
        if seg.any():
            off = int(np.argmax(seg))
            x = pd.Timestamp(str(R["dates"][t0 + off]))
            ax.axvline(x, color=st.color(m) if m != "SB-DEVA-R legacy" else "#B5585A", ls=(0, (4, 1.5 + k)), lw=1.3,
                       label=f"First alarm, {lab}: onset +{off} d")
        else:
            ax.plot([], [], ls="none", label=f"No alarm within 70 d, {lab}")
    ax.set_ylim(0, ymax)
    ax.set_ylabel(f"Hospitalisations per day, {names[i]}")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.set_xlabel("Reference date (held-out period)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    st.save(fig, out, "fig_09_example", probs)
    return "fig_09_example.pdf"


def table_dataset_landscape(T, ds_data: dict, src) -> None:
    rows = []
    for d in ds_data["representative_triangles"]:
        rows.append([
            esc(d["dataset"]), esc(d["freq"]), str(d["K"]), str(d["T"]),
            f"{100*d['lag0']:.1f}\\%", str(d["events"]), str(d["n_clusters"]),
            f"{d['kish_neff']:.1f}", esc(d["status"]).replace("<", r"$<$").replace(">", r"$>$"),
        ])
    rows.append("MID")
    for p in ds_data["external_platforms"]:
        rows.append([esc(p["platform"]), esc(p["access"]), "--", "--", "--", "--", "--", "--", esc(p["note"])])
    n_listed = ds_data.get('n_respinow_triangles_listed',
                           sum(1 for d in ds_data['representative_triangles'] if str(d['dataset']).startswith('RESPINOW')))
    n_pass = ds_data.get('n_passed_all_criteria')
    if n_pass is None:
        n_pass = sum(1 for d in ds_data['representative_triangles']
                     if d.get('K', 0) >= 20 and d.get('lag0', 1.0) <= 0.35
                     and d.get('n_clusters', 0) >= 20 and d.get('repo') != 'RESPINOW-Data')
    zero_sentence = ("No listed triangle satisfies all three criteria." if n_pass == 0
                     else f"{n_pass} listed triangles satisfy all three criteria.")
    T.write("table_dataset_landscape.tex", label="tab:dataset_landscape", sources=src, star=True,
            display="audited dataset summary",
            caption=(f"Audit of {ds_data['n_respinow_triangles_audited']} public RESPINOW-Data reporting triangles and "
                     f"{len(ds_data['external_platforms'])} external surveillance platforms against prospective evaluation "
                     "criteria ($K\\ge 20$, lag-0 completeness $\\le 35\\%$, and $N_c\\ge 20$ temporal wave clusters). "
                     f"The {n_listed} RESPINOW rows below are the representative subset carried in this table; the RKI "
                     "reference panel is listed for comparison. The per-triangle audit record for every listed row is in "
                     "\\texttt{dataset\\_landscape\\_v2.json}; the aggregate count covers all audited triangles. "
                     "$N_{\\mathrm{eff}}$ is the Kish effective number of \\emph{temporal clusters}, not of streams, so it "
                     "can exceed $K$ when clusters are balanced. For the SurvStat influenza row, the Hub carries 12 regional "
                     "units; the audit uses the 6 with sufficient series, and the lag-0 value is the weekly median (the "
                     "analysis panel mean is 51.0\\%). " + zero_sentence),
            colspec=r"lccccccc>{\raggedright\arraybackslash}p{3.6cm}",
            header=[r"Source & Freq. & $K$ & $T$ & lag-0 & Events & $N_c$ & $N_{\mathrm{eff}}$ & Audit / limitation"],
            rows=rows, size=r"\scriptsize", tabcolsep="2.5pt")
