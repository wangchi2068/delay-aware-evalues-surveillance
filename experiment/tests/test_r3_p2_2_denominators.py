"""Revision r3, P2-2: / S-07 common denominators."""

import numpy as np
import pytest

from deva.experiments.factorial_frontier import _score_mixed


def _toy_panel():
    K, T, es = 4, 30, 2
    alm = np.zeros((K, T), dtype=bool)
    alm[0, 5] = True            # null alarm on an open day
    alm[1, 7] = True            # null alarm on a closed day
    alm[3, 5] = True            # true discovery
    null_mask = np.array([True, True, True, False])
    skip = np.zeros(T, dtype=bool)
    skip[7] = skip[14] = True
    return alm, null_mask, skip, es, T


def test_score_mixed_common_mask_and_eop():
    alm, null_mask, skip, es, T = _toy_panel()
    sc = _score_mixed(alm, null_mask, [], np.zeros_like(alm), es, T, skip, {"alldays": None})
    n_open = (T - es) - 2
    assert sc["n_open"] == n_open
    # EOP counts every null alarm (also the one on a closed day) over open days
    assert sc["eop"] == pytest.approx(2 / n_open)
    assert sc["null_alarms_closed_days"] == 1
    # all-day FDR averages FDP over every evaluation day, open-day FDR only over open days
    assert sc["fdr"] == pytest.approx((0.5 + 1.0) / (T - es))
    assert sc["fdr_open"] == pytest.approx(0.5 / n_open)
    assert sc["eop__alldays"] == pytest.approx(2 / (T - es))
    assert sc["fwer_open"] == pytest.approx(1 / n_open)


def test_score_mixed_identical_mask_gives_identical_denominator_for_all_methods():
    alm, null_mask, skip, es, T = _toy_panel()
    a2 = alm.copy()
    a2[2, 9] = True
    s1 = _score_mixed(alm, null_mask, [], np.zeros_like(alm), es, T, skip)
    s2 = _score_mixed(a2, null_mask, [], np.zeros_like(alm), es, T, skip)
    assert s1["n_open"] == s2["n_open"]
