"""Revision r3, P2-1: ablation engine reproduces arms B and C."""

import numpy as np
import pytest

from deva.detectors.online import restarted_ed_bh
from deva.detectors.sb_deva import run_engine
from deva.experiments.ablation_reset_boost import ablation_engine, interp_det_at_fdr


def test_ablation_engine_reproduces_restarted_edbh():
    rng = np.random.default_rng(3)
    K, T = 12, 80
    e = np.exp(rng.normal(-0.05, 0.6, size=(K, T)))
    closed = np.zeros(T, dtype=bool)
    closed[::7] = True
    ref = restarted_ed_bh(e, beta=0.05, start_idx=5, skip=closed)["alarms"]
    got = ablation_engine(e, None, None, None, None, closed, accumulator="sr", boost=False, reset=True,
                          level=0.05, start=5)["alarms"]
    assert np.array_equal(ref, got)
    nores = ablation_engine(e, None, None, None, None, closed, accumulator="sr", boost=False, reset=False,
                            level=0.05, start=5)["alarms"]
    assert nores.sum() >= got.sum()        # without reset a rejected stream keeps rejecting


def test_ablation_engine_reproduces_sbdeva_engine():
    rng = np.random.default_rng(5)
    K, T = 6, 45
    mu = rng.uniform(5, 30, size=(K, T))
    r = np.full((K, T), 8.0)
    dx = rng.negative_binomial(8, 8 / (8 + mu * 1.3)).astype(float)
    phi_lo, phi_hi = np.full(T, 0.9), np.full(T, 1.1)
    ref = run_engine(dx, mu, r, phi_lo, phi_hi, alpha=0.1, lambdas=(0.0, 0.7, 0.88), cap=500.0, start=3,
                     track_boost=False)
    got = ablation_engine(ref["e_step"], mu, r, phi_lo, phi_hi, None, accumulator="discount", boost=True,
                          reset=False, level=0.1, start=3, lambdas=(0.0, 0.7, 0.88), cap=500.0)
    assert np.array_equal(ref["alarms"], got["alarms"])


def test_interp_det_at_fdr():
    pts = [{"fdr": 0.01, "det_14": 0.2}, {"fdr": 0.03, "det_14": 0.4}]
    assert interp_det_at_fdr(pts, 0.02) == pytest.approx(0.3)
    assert interp_det_at_fdr(pts, 0.05) is None
