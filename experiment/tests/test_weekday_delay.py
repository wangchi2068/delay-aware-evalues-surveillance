import numpy as np

from deva.nuisance.delay import estimate_weekday_delay_profile
from deva.simulation.dgp import generate_triangle


def _tri(seed=3, closed=()):
    Y, *_ = generate_triangle(np.random.default_rng(seed), K=4, T=260, D=41, n_waves=0, closed_weekdays=closed)
    return Y


def test_weekday_delay_conservation_no_double_counting():
    Y = _tri(closed=(6, 0))
    prof = estimate_weekday_delay_profile(Y, d_max=7)
    pi_v = prof["pi_v"]                        # (K, T, 7, d_max+1)
    p_v = np.diff(np.concatenate([np.zeros(pi_v.shape[:3] + (1,)), pi_v], axis=3), axis=3)
    # For every reference weekday the increments over the reporting weekdays v, v+1, ..., v+d_max
    # telescope to the cumulative completeness (no double counting of the reference-weekday level).
    assert np.max(np.abs(p_v.sum(axis=3) - pi_v[..., -1])) < 1e-9
    assert np.all(prof["p"] >= 0)
    # The (s, d) view matches the stratified profile of reference weekday (s - d) mod 7.
    s, d = 200, 3
    v = (s - d) % 7
    assert np.allclose(prof["p"][:, s, d], pi_v[:, s, v, d] - pi_v[:, s, v, d - 1])


def test_weekday_delay_causal():
    Y = _tri()
    s = 220
    base = estimate_weekday_delay_profile(Y[:, : s + 1], d_max=7)
    Yp = Y.copy()
    K, T, D = Y.shape
    rng = np.random.default_rng(0)
    for u in range(T):
        for d in range(D):
            if u + d >= s:                    # cells not observable at s - 1
                Yp[:, u, d] += rng.integers(1, 50)
    pert = estimate_weekday_delay_profile(Yp[:, : s + 1], d_max=7)
    assert np.array_equal(base["p"][:, s], pert["p"][:, s])
    assert np.array_equal(base["pprev"][:, s], pert["pprev"][:, s])


def test_weekday_delay_recovers_closure_pattern():
    Y = _tri(closed=(6, 0))
    prof = estimate_weekday_delay_profile(Y, d_max=7)
    s = 250
    # reporting day s with s mod 7 == 6 (Sunday) or 0 (Monday): nothing is reported -> p ~ 0 at all lags
    for ss in range(s - 6, s + 1):
        if ss % 7 in (6, 0):
            assert np.all(prof["p"][:, ss, :] < 1e-2)
