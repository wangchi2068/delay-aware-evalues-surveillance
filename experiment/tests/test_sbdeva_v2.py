import numpy as np
import pytest

from deva.calendar import closed_days
from deva.config import V2_CANDIDATES, weekly_variant
from deva.detectors.sb_deva import CalibSpec, prepare_inputs, run_engine, run_sbdeva_config
from deva.nuisance.band import calibrate_onestep_band
from deva.nuisance.components import estimate_causal_components
from deva.simulation.dgp import generate_triangle


@pytest.fixture(scope="module")
def closure_panel():
    Y, fc, dates, ev, truth = generate_triangle(np.random.default_rng(11), K=8, T=300, n_waves=0,
                                                closed_weekdays=(6, 0))
    comp = estimate_causal_components(Y)
    return Y, comp


def test_closed_day_detection_and_measurability(closure_panel):
    Y, comp = closure_panel
    from deva.predictive import arrival_increments
    dx = arrival_increments(Y, 7)["dx"]
    closed, omega = closed_days(dx)
    s_idx = np.arange(Y.shape[1])
    late = s_idx >= 70
    assert np.all(closed[late & np.isin(s_idx % 7, [6, 0])])
    assert not np.any(closed[late & ~np.isin(s_idx % 7, [6, 0])])
    # omega_s depends only on days < s: perturbing day s leaves omega_s unchanged
    dx2 = dx.copy()
    dx2[:, 150] *= 50
    _, omega2 = closed_days(dx2)
    assert omega2[150] == omega[150]


def test_skip_step_invariance(closure_panel):
    Y, comp = closure_panel
    cfg = V2_CANDIDATES["V2-UncondR1"]
    out = run_sbdeva_config(Y, comp, cfg, CalibSpec(s_lo=35, s_hi=110))
    closed = out["closed"]
    assert closed.sum() > 50
    s_c = np.where(closed)[0]
    s_c = s_c[s_c > 40]
    assert not out["alarms"][:, s_c].any()
    assert np.all(out["e_step"][:, s_c] == 1.0)
    # E(s) = E(s-1) on closed days  <=>  A_prev(s+1) == A_prev(s) when s is closed
    for s in s_c[:-1]:
        if s + 1 < Y.shape[1]:
            assert np.array_equal(out["A_prev"][:, s + 1], out["A_prev"][:, s])


def test_engine_closed_day_direct():
    rng = np.random.default_rng(0)
    K, T = 5, 80
    dx = rng.poisson(10, size=(K, T)).astype(float)
    mu = np.full((K, T), 10.0)
    r = np.full((K, T), 20.0)
    closed = np.zeros(T, bool)
    closed[50:53] = True
    out = run_engine(dx, mu, r, np.full(T, 0.9), np.full(T, 1.1), closed=closed, start=35, cap=500)
    assert np.array_equal(out["A_prev"][:, 50], out["A_prev"][:, 53])
    assert not out["alarms"][:, 50:53].any()


def test_onestep_band_uses_development_only(closure_panel):
    Y, comp = closure_panel
    cfg = V2_CANDIDATES["V2-CondProp-c1.0"]
    prep = prepare_inputs(Y, comp, cfg, CalibSpec(35, 110))
    dx, mu = prep["mom"]["dx"].copy(), prep["mom"]["mu"]
    b1 = calibrate_onestep_band(dx, mu, 35, 110, open_days=~prep["closed"])
    dx[:, 110:] *= 7.0
    b2 = calibrate_onestep_band(dx, mu, 35, 110, open_days=~prep["closed"])
    assert b1["global"] == b2["global"]
    assert 0.65 <= b1["global"]["phi_lo"] <= 0.98 and 1.02 <= b1["global"]["phi_hi"] <= 1.45


def test_weekly_variant_has_no_closed_days():
    Y, *_ = generate_triangle(np.random.default_rng(2), K=6, T=160, D=12, n_waves=0)
    comp = estimate_causal_components(Y, scales=(1, 2, 4), is_weekly=True)
    cfg = weekly_variant(V2_CANDIDATES["V2-CondProp-c1.0"])
    out = run_sbdeva_config(Y, comp, cfg, CalibSpec(6, 60), is_weekly=True)
    assert not out["closed"].any()
    assert "weekday_delay" not in comp
    assert np.all(out["omega"] == 1.0)


def test_cap_finite_memory():
    rng = np.random.default_rng(1)
    K, T = 3, 120
    dx = np.full((K, T), 200.0)         # huge evidence early
    dx[:, 70:] = rng.poisson(10, size=(K, T - 70))
    mu = np.full((K, T), 10.0)
    r = np.full((K, T), 20.0)
    out = run_engine(dx, mu, r, np.full(T, 0.9), np.full(T, 1.1), start=35, cap=500, boosted=False)
    assert out["A_prev"].max() <= (1 - 0.0) / 3 + (0.3 + 0.7 * 500 + 0.12 + 0.88 * 500) / 3 + 1e-9


def test_noise_corrected_band_is_not_wider(closure_panel):
    Y, comp = closure_panel
    cfg = V2_CANDIDATES["V2-UncondR1"]
    prep = prepare_inputs(Y, comp, cfg, CalibSpec(35, 110))
    dx, mu, r = prep["mom"]["dx"], prep["mom"]["mu"], prep["mom"]["r"]
    raw = calibrate_onestep_band(dx, mu, 35, 110, open_days=~prep["closed"])
    nc = calibrate_onestep_band(dx, mu, 35, 110, open_days=~prep["closed"], r_dx=r, noise_correct=True)
    assert nc["global"]["phi_hi"] <= raw["global"]["phi_hi"] + 0.05
    assert nc["noise_var_mean"] > 0
