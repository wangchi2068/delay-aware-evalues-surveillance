"""Revision r3, P3-6: cross-fitting."""

import pytest

from deva.evaluation import revision_stats as rs


def test_crossfit_select_evaluates_out_of_half():
    per_rep = {0.01: {i: {"fdr": 0.02, "det_14": 0.3} for i in range(10)},
               0.05: {i: {"fdr": 0.039 if i < 5 else 0.045, "det_14": 0.5} for i in range(10)}}
    res = rs.crossfit_select(per_rep, list(range(5)), list(range(5, 10)), "fdr", 0.04)
    assert res["halves"][0]["selected_setting"] == 0.05            # eligible on half A
    assert res["halves"][0]["eval_fdr"] == pytest.approx(0.045)    # evaluated on half B
    assert res["halves"][1]["selected_setting"] == 0.01            # not eligible on half B
    assert res["fdr"] == pytest.approx((0.045 + 0.02) / 2)


def test_paired_diff_ci_contains_mean():
    d = rs.paired_diff([1, 2, 3, 4.0], [0, 1, 1, 2.0], n_boot=2000)
    assert d["ci95"][0] <= d["diff"] <= d["ci95"][1]
