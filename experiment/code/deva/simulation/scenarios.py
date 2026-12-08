"""Simulation scenarios: S1-S9 (77d7f28 ADEMP study) and stress scenarios S10-S14 (roadmap E2)."""

from __future__ import annotations

_BASE = {"K": 16, "T": 420, "levels": (3.0, 150.0), "r": 20.0, "n_waves": 4, "delay": "ref", "shift": 1.0}


def _s(**kw):
    d = dict(_BASE)
    d.update(kw)
    return d


SCENARIOS = {
    "S1": _s(desc="No outbreaks (global null)", n_waves=0, reps=60),
    "S2": _s(desc="Reference (empirical RKI delay)", reps=60),
    "S3": _s(desc="Fast reporting (~50% d0)", delay="fast", reps=60),
    "S4": _s(desc="Slow reporting (~10% d0)", delay="slow", reps=60),
    "S5": _s(desc="No reporting delay (pi=1)", delay="none", reps=60),
    "S6": _s(desc="+20% reporting shift at 60%", shift=1.2, reps=60),
    "S7": _s(desc="50-stream panel", K=50, reps=60),
    "S8": _s(desc="Small counts (2-20/day)", levels=(2.0, 20.0), reps=60),
    "S9": _s(desc="Strong overdispersion (r=2)", r=2.0, reps=60),
}
# 77d7f28 replication counts (simulation_s1_s9.json of the first submission)
LEGACY_REPS = {"S1": 60, "S2": 60, "S3": 40, "S4": 40, "S5": 40, "S6": 40, "S7": 30, "S8": 60, "S9": 40}

STRESS = {
    "S10_closure_null": _s(desc="Sun/Mon reporting closure + Tuesday backlog, no outbreaks (r=5)", n_waves=0, r=5.0,
                           closed_weekdays=(6, 0), reps=60),
    "S10_closure": _s(desc="Sun/Mon reporting closure + Tuesday backlog, with outbreaks", closed_weekdays=(6, 0), reps=60),
    "S11a_delay_drift_up": _s(desc="Reporting completeness drifts +20% over the series", pi_drift=0.2, reps=60),
    "S11b_delay_drift_down": _s(desc="Reporting completeness drifts -20% over the series", pi_drift=-0.2, reps=60),
    "S12a_baseline_trend": _s(desc="Non-outbreak baseline trend x1.5 over the series, no outbreaks", n_waves=0,
                              baseline_trend=0.405465, reps=60),
    "S12b_baseline_step": _s(desc="Non-outbreak baseline step x1.3 at 60% of the series, no outbreaks", n_waves=0,
                             baseline_step=(0.6, 1.3), reps=60),
    "S13_strong_frailty": _s(desc="Strong reference-date frailty r=2 with outbreaks", r=2.0, reps=60),
    "S14_sharp_waves": _s(desc="Sharp short outbreaks (sd 3 days, amplitude 3)", wave_sd=3.0, wave_amp=3.0, reps=60),
}

FIXED_NULL_THRESHOLDS = {"b4_alpha": 0.001, "b4_agg_alpha": 0.001, "b3_h": 8.0, "b5_thr": 0.005, "b6_h": 12.0,
                         "b8_alpha": 0.001}


def generator_kwargs(sc: dict) -> dict:
    keys = {"closed_weekdays", "pi_drift", "baseline_trend", "baseline_step", "wave_sd", "wave_amp"}
    kw = {k: sc[k] for k in keys if k in sc}
    kw.update(K=sc["K"], T=sc["T"], D=41, level_range=tuple(sc["levels"]), r_true=sc["r"], n_waves=sc["n_waves"],
              delay_kind=sc["delay"], shift_at_60=sc["shift"])
    return kw
