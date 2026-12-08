"""Revision r3, S-11: early detection window."""

import numpy as np

from deva.evaluation import revision_stats as rs


def test_det_window_counts_pre_onset_alarms():
    alm = np.zeros((1, 50), dtype=bool)
    alm[0, 17] = True
    ev = [{"state_idx": 0, "onset_idx": 20}]
    assert rs.det_window(alm, ev, 0, 50, lo=0, hi=14) == 0.0
    assert rs.det_window(alm, ev, 0, 50, lo=-7, hi=14) == 1.0
