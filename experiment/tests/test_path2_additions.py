"""Unit tests for Path 2 additions: restarted e-d-BH, baseline error Clopper-Pearson & dataset landscape."""

from __future__ import annotations

import numpy as np

from deva.detectors.online import restarted_ed_bh
from deva.experiments.baseline_error_h1 import _clopper_pearson_95
from deva.experiments.dataset_landscape import VERIFIED_LANDSCAPE


def test_restarted_ed_bh_skip_and_reset():
    # Closed day at t=2 should preserve R unchanged and raise no alarms; rejection at t=3 resets R to 0
    K, T = 4, 6
    e = np.ones((K, T), dtype=np.float64)
    e[0, 1] = 2.0
    e[0, 2] = 999.0  # skipped closed day!
    e[0, 3] = 200.0  # triggers threshold K / beta = 4 / 0.01 = 400
    skip = np.array([False, False, True, False, False, False])
    out = restarted_ed_bh(e, beta=0.01, start_idx=1, skip=skip, reset=True)
    # t=1: R[0]=2*(1+0)=2; t=2 closed: R[0] stays 2, no alarm
    assert out["score"][0, 2] == 2.0
    assert not out["alarms"][:, 2].any()
    # t=3: R[0]=200*(1+2)=600 >= 400 -> alarm, then resets to 0 so t=4 score = 1*(1+0)=1
    assert out["alarms"][0, 3]
    assert out["score"][0, 4] == 1.0


def test_clopper_pearson_bounds():
    lo0, hi0 = _clopper_pearson_95(0, 500)
    assert lo0 == 0.0 and 0.006 < hi0 < 0.008
    lo, hi = _clopper_pearson_95(4, 500)
    assert 0.002 < lo < 0.003 and 0.019 < hi < 0.022


def test_dataset_landscape_rows_present():
    assert len(VERIFIED_LANDSCAPE) >= 13
    assert all("lag0" in d and "n_clusters" in d for d in VERIFIED_LANDSCAPE)
