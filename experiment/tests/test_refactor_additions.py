"""Unit tests for calendar-aware classical wrappers, shape ablations, and conditional audit."""

import numpy as np

from deva.baselines.calendar_wrappers import (
    alarms_from_bundle,
    calendar_components,
    compute_classical_pvalues_bundle,
)
from deva.config import load_primary_config
from deva.nuisance.components import estimate_causal_components
from deva.predictive import v2_moments
from deva.simulation.dgp import generate_triangle


def test_calendar_wrappers_suppress_closed_days():
    rng = np.random.default_rng(123)
    Y, *_ = generate_triangle(rng, K=6, T=220, D=41, r_true=5.0, n_waves=0, closed_weekdays=(6, 0))
    comp = estimate_causal_components(Y)
    comp_cal, skip = calendar_components(Y, comp)
    assert skip[110:].any()
    bun = compute_classical_pvalues_bundle(Y, comp, calendar=True, comp_cal=comp_cal, skip=skip)
    for m, setting in [("B4_farrington", 0.1), ("B4_Agg", 0.1), ("B5_nbexc", 0.1),
                       ("B7_prov_bh", 0.1), ("B8_bayes_nowcast", 0.1)]:
        alm = alarms_from_bundle(bun, m, setting, Y)
        assert not alm[:, skip].any(), f"{m} fired on closed day"


def test_legacy_shape_under_weekday_moments():
    rng = np.random.default_rng(7)
    Y, *_ = generate_triangle(rng, K=4, T=160, D=41, r_true=10.0, n_waves=0)
    comp = estimate_causal_components(Y)
    cfg = load_primary_config()
    mom_uncond = v2_moments(Y, comp, d_inc=cfg.d_inc, kernel="uncond_r1", delay_model="legacy")
    mom_leg_sh = v2_moments(Y, comp, d_inc=cfg.d_inc, kernel="legacy_065_035", delay_model="legacy")
    assert np.allclose(mom_uncond["mu"], mom_leg_sh["mu"])
    assert np.all(mom_leg_sh["r"][:, 40:] <= 120.0 + 1e-12)
    assert np.all(mom_leg_sh["r"][:, 40:] >= 1.5 - 1e-12)
