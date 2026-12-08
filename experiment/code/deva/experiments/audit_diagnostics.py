"""Audit diagnostics for the Option A revision (roadmap 5.1 audit_diagnostics.py; E4 part).

Reads the raw panels and the E4 arrays (empirical_*_arrays_v2.npz) and writes diagnostics_optionA.json:
  negative_revisions   negative lag-increments in the held-out window by reporting date and by reference date
                       (review M12; one definition each, deviations.md D-002)
  arrivals_by_weekday  mean new notifications per reporting weekday (clipped and net increments), dev / held-out
  r1_clip_shares       share of r_hat_1 at the lower (2) and upper (250) clip, dev / held-out (Minor 5)
  closed_days          detected closed reporting days by weekday (dev / held-out) and the skip-step check
  weekday              held-out FAR by reporting weekday for every method (from empirical_rki_v2.json)
  influenza_false_alarm_cells   (state, week) list of held-out false alarms for v2, legacy and their overlap (Minor 9)
"""

from __future__ import annotations

import argparse

import numpy as np

from ..paths import results_path
from ..utils.jsonio import dump_json, load_json
from ..utils.provenance import provenance
from .common import load_influenza, load_rki, weekday_index

WD = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def negative_revisions(Y: np.ndarray, s_lo: int, s_hi: int) -> dict:
    K, T, D = Y.shape
    inc = np.diff(Y, axis=2)                                   # (K, T, D-1): increment at lag d+1
    t = np.arange(T)[:, None]
    d = np.arange(1, D)[None, :]
    rep_day = t + d
    rep_in = (rep_day >= s_lo) & (rep_day < s_hi)
    ref_in = (t >= s_lo) & (t < s_hi) & np.ones_like(d, dtype=bool)
    neg = inc < 0
    return {
        "by_reporting_date": {"negative": int((neg & rep_in[None]).sum()), "cells": int(K * rep_in.sum()),
                              "share": float((neg & rep_in[None]).sum() / max(K * rep_in.sum(), 1))},
        "by_reference_date": {"negative": int((neg & ref_in[None]).sum()), "cells": int(K * ref_in.sum()),
                              "share": float((neg & ref_in[None]).sum() / max(K * ref_in.sum(), 1))},
        "lags_1_7_by_reporting_date": int((neg[:, :, :7] & rep_in[None, :, :7]).sum()),
    }


def arrivals_by_weekday(Y: np.ndarray, dates, s_lo: int, s_hi: int) -> dict:
    K, T, D = Y.shape
    clipped = np.zeros(T)
    net = np.zeros(T)
    for d in range(D):
        u = np.arange(T - d)
        inc = Y[:, u, d] - (Y[:, u, d - 1] if d > 0 else 0.0)
        np.add.at(clipped, u + d, np.maximum(inc, 0.0).sum(axis=0))
        np.add.at(net, u + d, inc.sum(axis=0))
    wd = weekday_index(dates)
    out = {}
    for w in range(7):
        sel = (wd == w) & (np.arange(T) >= s_lo) & (np.arange(T) < s_hi)
        out[WD[w]] = {"clipped_per_state_day": float(clipped[sel].mean() / K), "net_per_state_day": float(net[sel].mean() / K),
                      "share_zero_days": float(np.mean(clipped[sel] == 0))}
    return out


def german_holidays(years) -> set:
    """Nationwide German public holidays (fixed dates and Easter-based), ISO strings."""
    from datetime import date, timedelta

    from dateutil.easter import easter
    out = set()
    for y in years:
        e = easter(y)
        for d in (date(y, 1, 1), date(y, 5, 1), date(y, 10, 3), date(y, 12, 25), date(y, 12, 26),
                  e - timedelta(days=2), e + timedelta(days=1), e + timedelta(days=39), e + timedelta(days=50)):
            out.add(d.isoformat())
    return out


def open_day_weekday_far(alarms: np.ndarray, truth: np.ndarray, closed: np.ndarray, wd: np.ndarray, s_lo: int, s_hi: int) -> dict:
    """FAR by reporting weekday over open (not closed) reporting days, with a chi-square homogeneity test
    across the weekdays that have open non-elevated cells (roadmap Gate 2: balanced open-day FAR)."""
    from scipy.stats import chi2_contingency
    sl = slice(s_lo, s_hi)
    a, t, cl, w = alarms[:, sl], truth[:, sl], closed[sl], wd[sl]
    rows, out = [], {}
    for k in range(7):
        sel = (w == k) & ~cl
        ne = int((~t[:, sel]).sum())
        fa = int((a[:, sel] & ~t[:, sel]).sum())
        out[WD[k]] = {"open_days": int(sel.sum()), "nonelevated_cells": ne, "false_alarms": fa, "far": fa / ne if ne else None}
        if ne > 0:
            rows.append((fa, ne - fa))
    test = None
    if len(rows) >= 2 and sum(r[0] for r in rows) > 0:
        chi2, p, dof, _ = chi2_contingency(np.array(rows))
        test = {"chi2": float(chi2), "dof": int(dof), "p_value": float(p), "weekdays": len(rows)}
    fars = [v["far"] for v in out.values() if v["far"] is not None and v["open_days"] >= 20]
    return {"by_weekday": out, "homogeneity_chi2": test,
            "max_over_min_far_open": (max(fars) / min(fars)) if fars and min(fars) > 0 else None,
            "range_far_open": [min(fars), max(fars)] if fars else None}


def holiday_far(alarms: np.ndarray, truth: np.ndarray, dates, s_lo: int, s_hi: int) -> dict:
    """FAR on public holidays, on the first reporting day after a holiday, and on other days (U-01 diagnostic)."""
    hol = german_holidays(range(2020, 2026))
    ds = [str(d) for d in dates]
    is_h = np.array([d in hol for d in ds])
    after = np.zeros_like(is_h)
    after[1:] = is_h[:-1] & ~is_h[1:]
    out = {}
    for nm, m in (("holiday", is_h), ("day_after_holiday", after), ("other", ~is_h & ~after)):
        sel = m.copy()
        sel[:s_lo] = False
        sel[s_hi:] = False
        ne = int((~truth[:, sel]).sum())
        fa = int((alarms[:, sel] & ~truth[:, sel]).sum())
        out[nm] = {"days": int(sel.sum()), "nonelevated_cells": ne, "false_alarms": fa, "far": fa / ne if ne else None}
    return out


def delay_profile(Y: np.ndarray, splits: dict, lags=(0, 1, 3, 7, 14)) -> dict:
    """Pooled share of the final count (last lag column) visible by lag d, over fully matured reference days
    (t + D - 1 inside the file) of each split; Y[i, t, d] is the cumulative count of reference day t by lag d."""
    K, T, D = Y.shape
    out = {}
    for nm, (a, b) in splits.items():
        b = min(b, T - (D - 1))
        fin = Y[:, a:b, D - 1].astype(float).sum()
        out[nm] = {"reference_days": int(max(b - a, 0)),
                   "share_by_lag": {str(d): float(Y[:, a:b, d].astype(float).sum() / fin) if fin > 0 else None for d in lags}}
    return out


def influenza_lag0_completeness(Yf: np.ndarray, min_final: float = 10.0) -> dict:
    """Median over (region, week) cells with final count >= min_final of the lag-0 / final ratio (weekly panel)."""
    K, T, D = Yf.shape
    fin = Yf[:, : T - (D - 1), D - 1].astype(float)
    l0 = Yf[:, : T - (D - 1), 0].astype(float)
    sel = fin >= min_final
    return {"min_final": min_final, "cells": int(sel.sum()), "median_lag0_share": float(np.median(l0[sel] / fin[sel])),
            "pooled_lag0_share": float(l0[sel].sum() / fin[sel].sum()),
            "pooled_lag2_share": float(Yf[:, : T - (D - 1), 2].astype(float)[sel].sum() / fin[sel].sum())}


def finite_memory_bounds(closed: np.ndarray, s_lo: int, s_hi: int, windows=(45, 60, 70, 90)) -> dict:
    """Finite-memory FDR bound alpha (1 + eps(L_open)) of Proposition 4.2 for the quiet-cell subsets.

    The quiet subsets use calendar windows of L days; the proposition counts open reporting steps (closed days are
    skipped), so the bound uses the smallest number of open days in any calendar window [s - L + 1, s] with s in
    the held-out period.  eps(L) = (C_max - 1) / |Lambda| * sum_lambda lambda^L for the locked configuration."""
    from ..config import load_primary_config
    cfg = load_primary_config()
    lams, cmax, alpha = tuple(cfg.lambdas), float(cfg.cap), float(cfg.alpha)
    out = {"lambdas": list(lams), "C_max": cmax, "alpha": alpha}
    for L in windows:
        n_open = min(int((~closed[s - L + 1:s + 1]).sum()) for s in range(s_lo, s_hi))
        eps = float(np.mean([(lam ** n_open) * (cmax - 1.0) if lam > 0 else 0.0 for lam in lams]))
        out[str(L)] = {"min_open_steps_in_window": n_open, "eps": eps, "fdr_bound": alpha * (1.0 + eps)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.parse_args(argv)
    R = load_rki()
    Y, dates = R["Y"], R["dates"]
    ds, de, he = R["dev_start"], R["dev_end"], R["ho_end"]
    out = {"delay_profile": delay_profile(Y, {"all": (0, Y.shape[1]), "dev": (ds, de), "heldout": (de, he)}),
           "negative_revisions_heldout": negative_revisions(Y, de, he),
           "negative_revisions_dev": negative_revisions(Y, ds, de),
           "arrivals_by_weekday": {"dev": arrivals_by_weekday(Y, dates, ds, de), "heldout": arrivals_by_weekday(Y, dates, de, he)}}
    try:
        z = np.load(results_path("empirical_rki_arrays_v2.npz"))
        r1 = z["r1"]
        out["r1_clip_shares"] = {nm: {"lower": float(np.mean(r1[:, a:b] <= 2.0 + 1e-12)),
                                      "upper": float(np.mean(r1[:, a:b] >= 250.0 - 1e-9)),
                                      "median": float(np.median(r1[:, a:b]))} for nm, (a, b) in (("dev", (ds, de)), ("heldout", (de, he)))}
        cl = z["v2_closed"]
        wd = weekday_index(dates)
        out["closed_days"] = {nm: {WD[w]: int(cl[a:b][wd[a:b] == w].sum()) for w in range(7)}
                              for nm, (a, b) in (("dev", (ds, de)), ("heldout", (de, he)))}
        rk = load_json(results_path("empirical_rki_v2.json"))
        out["closed_days"]["state_not_decayed_on_closed_days"] = rk["closed_days"]["state_not_decayed_on_closed_days"]
        out["weekday"] = {m: {WD[int(k)]: v for k, v in r["heldout_far_by_weekday"].items()}
                          for m, r in rk["methods"].items() if "heldout_far_by_weekday" in r}
        truth_ho = z["truth_ho"]
        alarm_keys = [k for k in z.files if k.startswith("alarms__")]
        out["weekday_open_days"] = {k[len("alarms__"):]: open_day_weekday_far(z[k], truth_ho, cl, wd, de, he)
                                    for k in alarm_keys}
        out["holiday_far"] = {k[len("alarms__"):]: holiday_far(z[k], truth_ho, dates, de, he) for k in alarm_keys}
        # closed-day recursion check (state carried unchanged over skipped days) straight from the arrays
        Ap = z["v2_A_prev"]
        s_cl = np.where(cl)[0]
        s_cl = s_cl[s_cl + 1 < Ap.shape[1]]
        out["closed_days"]["max_abs_change_A_prev_over_closed_days"] = float(np.max(np.abs(Ap[:, s_cl + 1] - Ap[:, s_cl]))) if len(s_cl) else None
        out["closed_days"]["alarms_on_closed_days_v2"] = int(z["alarms__SB-DEVA-R v2"][:, cl].sum())
        out["finite_memory_bounds"] = finite_memory_bounds(cl, de, he)
    except FileNotFoundError:
        out["note"] = "run run_empirical.py first for the array-based diagnostics"
    try:
        F = load_influenza()
        out["influenza_completeness"] = influenza_lag0_completeness(F["Y"])
        zf = np.load(results_path("empirical_influenza_arrays_v2.npz"))
        tr = zf["truth_ho"]
        cells = {}
        for m in ("SB-DEVA-R v2", "SB-DEVA-R legacy", "B7_prov_bh"):
            a = zf[f"alarms__{m}"][:, F["dev_end"]:F["ho_end"]] & ~tr[:, F["dev_end"]:F["ho_end"]]
            cells[m] = sorted((str(F["names"][i]), str(F["dates"][F["dev_end"] + t])) for i, t in zip(*np.where(a)))
        v2s, legs = set(map(tuple, cells["SB-DEVA-R v2"])), set(map(tuple, cells["SB-DEVA-R legacy"]))
        out["influenza_false_alarm_cells"] = {**{k: [list(x) for x in v] for k, v in cells.items()},
                                              "overlap_v2_legacy": sorted(map(list, v2s & legs))}
    except FileNotFoundError:
        pass
    out["meta"] = provenance("python experiment/code/audit_diagnostics.py")
    dump_json(out, results_path("diagnostics_optionA.json"))
    return 0
