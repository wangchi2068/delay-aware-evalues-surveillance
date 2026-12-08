"""Regression guard: the refactored legacy configuration reproduces the 77d7f28 SB-DEVA-R on RKI
element-wise (alarm matrix, scores, step e-values, A_prev, boost factors; 2,908 held-out alarms)."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from deva.config import LEGACY
from deva.detectors.sb_deva import CalibSpec, run_sb_deva, run_sbdeva_config
from deva.nuisance.band import calibrate_ambiguity_band
from deva.nuisance.components import estimate_causal_components
from deva.paths import DATA_DIR

REF = Path(__file__).resolve().parent / "data" / "legacy_rki_sbdeva_r.npz"
RKI_SHA = "209568a6f6c12d6c7812caed6ed88c55305472d081a4957fc5caf37547789eb9"
KEYS = ["alarms", "state_score", "e_step", "A_prev", "boost_factors"]


@pytest.fixture(scope="module")
def rki():
    p = DATA_DIR / "rki_states.npz"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == RKI_SHA
    Y = np.load(p)["Y"]
    comp = estimate_causal_components(Y, scales=(1, 3, 7, 14), baseline_mode="deva_unbiased")
    return Y, comp


@pytest.mark.slow
def test_legacy_regression_function_interface(rki):
    Y, comp = rki
    ref = np.load(REF)
    band = calibrate_ambiguity_band(Y, comp["pi_hat"], dev_end_idx=635, d_mature=60)
    out = run_sb_deva(Y, comp, band=band, robust=True, boosted=True, alpha=0.05,
                      lambdas=(0.0, 0.70, 0.88), d_inc=7, cap=5000)
    for k in KEYS:
        if out[k].dtype == bool or k == "boost_factors":
            assert np.array_equal(out[k], ref[k]), k
        else:
            np.testing.assert_allclose(out[k], ref[k], rtol=1e-12, atol=1e-12, err_msg=k)
    assert int(out["alarms"][:, 635:1335].sum()) == 2908
    assert int(out["alarms"].sum()) == 6025


@pytest.mark.slow
def test_legacy_regression_config_interface(rki):
    Y, comp = rki
    ref = np.load(REF)
    out = run_sbdeva_config(Y, comp, LEGACY.with_(track_boost=False), CalibSpec(s_lo=131, s_hi=635))
    for k in KEYS:
        if out[k].dtype == bool or k == "boost_factors":
            assert np.array_equal(out[k], ref[k]), k
        else:
            np.testing.assert_allclose(out[k], ref[k], rtol=1e-12, atol=1e-12, err_msg=k)
