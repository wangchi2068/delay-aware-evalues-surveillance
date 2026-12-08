"""Revision r3, S-15: e-LOND ignores closed days."""

import numpy as np

from deva.detectors.online import e_lond


def test_elond_skip_closed_days():
    K, T = 3, 40
    e = np.ones((K, T))
    e[1, 31] = 1e9
    skip = np.zeros(T, dtype=bool)
    skip[::2] = True
    a_skip = e_lond(e, alpha=0.05, skip=skip)
    a_old = e_lond(np.where(skip[None, :], 1.0, e), alpha=0.05)
    assert a_skip[1, 31] and a_old[1, 31]
    assert not a_skip[:, skip].any()
    # fewer hypotheses before the signal => larger gamma_j at the signal
    e2 = e.copy()
    e2[1, 31] = 1.0 / (0.05 * 0.0005)
    assert e_lond(e2, alpha=0.05, skip=skip).sum() >= e_lond(np.where(skip[None, :], 1.0, e2), alpha=0.05).sum()
