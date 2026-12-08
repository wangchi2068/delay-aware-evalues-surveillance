"""Gate 4 additions: episode-level false alarms, the lag-0 ablation kernel and the quiet-cell look-back."""

import numpy as np

from deva.evaluation.surveillance import false_alarm_episodes, quiet_cells
from deva.nuisance.components import estimate_causal_components
from deva.predictive import v2_moments
from deva.simulation.dgp import generate_triangle


def test_false_alarm_episodes_merge_short_gaps_and_skip_elevated_runs():
    a = np.zeros((2, 30), dtype=bool)
    truth = np.zeros((2, 30), dtype=bool)
    a[0, [3, 4, 7, 8]] = True          # gap of two days -> one episode
    a[0, [20, 21]] = True              # second episode
    a[1, [10, 11]] = True
    truth[1, 11] = True                # overlaps an elevated day -> not false
    out = false_alarm_episodes(a, truth, 0, 30, days_per_year=30.0, merge_gap=2)
    assert out["episodes"] == 3 and out["false_episodes"] == 2
    assert out["false_episodes_per_panel_year"] == 2.0
    assert false_alarm_episodes(a, truth, 0, 30, days_per_year=30.0, merge_gap=0)["false_episodes"] == 3


def test_quiet_cells_see_elevated_days_before_the_window_start():
    truth = np.zeros((1, 40), dtype=bool)
    truth[0, 15:20] = True             # elevated before s_lo = 20
    q = quiet_cells(truth, 10, 20, 40)
    assert not q[0, 20:29].any() and q[0, 29:40].all()


def test_lag0_kernel_uses_the_lag0_count_and_its_local_mean():
    Y = generate_triangle(np.random.default_rng(5), K=3, T=120, n_waves=0)[0]
    comp = estimate_causal_components(Y)
    m = v2_moments(Y, comp, d_inc=7, kernel="uncond_r1", delay_model="legacy", delay_mode="lag0_local")
    y0 = np.maximum(Y[:, :, 0], 0.0)
    assert np.array_equal(m["dx"], y0)
    s = 100
    assert np.allclose(m["mu"][:, s], np.maximum(y0[:, s - 49:s - 15].mean(axis=1), 0.05))
