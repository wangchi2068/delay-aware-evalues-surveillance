import numpy as np
import pytest

from deva.boost import boost_violation, compute_conditional_boost, compute_conditional_boost_factor


@pytest.mark.parametrize("phi_u", [1.30, 1.40, 1.45, 1.80])
@pytest.mark.parametrize("mu,r,A", [(3.0, 5.0, 1.0), (25.0, 8.0, 3.5), (120.0, 40.0, 0.6)])
def test_boost_constraint_dense_grid(phi_u, mu, r, A):
    """Boosted constraint holds against a 401-point phi grid and an extended y range (Minor 4, roadmap 2.3)."""
    band = (0.80, phi_u)
    res = compute_conditional_boost(A, mu, r, m=16, alpha=0.05, pi_band_ratio=band)
    assert res.b >= 1.0
    if res.status in ("bisect", "b_max", "inactive"):
        assert res.constraint <= res.target
        assert boost_violation(res.b, A, mu, r, 16, 0.05, pi_band_ratio=band) <= 1e-8


def test_boost_matches_legacy_value():
    # 77d7f28 __main__ self-check: E[T(b_cond * 3.5 * e)] <= 3.5
    b = compute_conditional_boost_factor(3.5, 4.5, 12.0, m=16, alpha=0.05, pi_band_ratio=(0.80, 1.25))
    assert b >= 1.0
    assert boost_violation(b, 3.5, 4.5, 12.0, 16, 0.05, pi_band_ratio=(0.80, 1.25)) <= 1e-8
