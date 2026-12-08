"""Revision r3, P2-4: FA/yr uncertainty."""

import numpy as np

from deva.evaluation import revision_stats as rs


def test_poisson_rate_and_ratio_ci():
    lo, hi = rs.poisson_rate_ci(9, 1.92)
    assert lo < 9 / 1.92 < hi
    rr = rs.poisson_ratio_ci(49, 9)
    assert rr["ci"][0] < 49 / 9 < rr["ci"][1]
    assert 2.5 < rr["ci"][0] < 3.0 and 11 < rr["ci"][1] < 14     # exact conditional CI (2.6, 12.6)
    lo, hi = rs.block_bootstrap_rate_ci(np.r_[np.zeros(300), np.ones(60)], years=1.0, block=28, n_boot=500)
    assert lo < 60 < hi
