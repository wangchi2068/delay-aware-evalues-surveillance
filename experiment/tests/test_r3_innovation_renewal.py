"""Revision r3, method innovation: RC-e-d-BH / renewal ledger (detectors/renewal.py, experiments/innovation_rc.py).

Includes numerical validity checks under the null: time-averaged FDR <= beta |H0| / K (Prop R1), expected null
alarm count of the floored rule <= n / c (Prop R2), unrejected states < K / beta (Prop R3 lemma), and the exact
conditional-mean tool used by the (H1-bar) audit.
"""

import numpy as np
import pytest

from deva.detectors.online import restarted_ed_bh
from deva.detectors.renewal import (budget_threshold, dc_ed_bh, drift_excess, rc_ed_bh, renewal_fdr_bound,
                                    time_averaged_fdp)


def _lognormal_e(rng, size, sigma=1.0, mean=1.0):
    """e-values with E[e] = mean (log-normal)."""
    return mean * np.exp(rng.normal(-0.5 * sigma ** 2, sigma, size=size))


def test_rc_matches_restarted_edbh_with_closed_days():
    rng = np.random.default_rng(11)
    K, T = 15, 120
    e = _lognormal_e(rng, (K, T), sigma=1.2, mean=1.05)
    skip = np.zeros(T, dtype=bool)
    skip[::7] = True
    for beta in (0.01, 0.05, 0.2):
        ref = restarted_ed_bh(e, beta=beta, start_idx=9, skip=skip)
        got = rc_ed_bh(e, beta=beta, start_idx=9, skip=skip)
        assert np.array_equal(ref["alarms"], got["alarms"])
        assert np.allclose(ref["score"], got["score"])


def test_ledger_identity_is_pathwise():
    rng = np.random.default_rng(12)
    K, T = 20, 300
    e = _lognormal_e(rng, (K, T), sigma=1.5, mean=1.1)
    out = rc_ed_bh(e, beta=0.1, start_idx=4)
    assert out["n_open"] == T - 4
    assert np.allclose(out["ledger"], out["ledger_rhs"], rtol=1e-9, atol=1e-6)
    # drift_excess with c = e reproduces the pathwise right-hand side
    assert np.allclose(drift_excess(out["m_prev"], e, out["open"]), out["ledger_rhs"], rtol=1e-9, atol=1e-6)


def test_unrejected_state_below_K_over_beta():
    rng = np.random.default_rng(13)
    K, T, beta = 10, 500, 0.05
    e = _lognormal_e(rng, (K, T), sigma=2.0, mean=1.3)
    out = rc_ed_bh(e, beta=beta)
    mp = out["m_prev"][:, out["open"]]
    assert np.nanmax(mp) < K / beta


@pytest.mark.parametrize("dependence", ["independent", "comonotone"])
def test_time_averaged_fdr_bound_under_null(dependence):
    """Prop R1 numerically: 400 steps, 15 null streams (E[e] = 1) and 5 strong signals; mean over 150 panels."""
    rng = np.random.default_rng(14 if dependence == "independent" else 15)
    K, k0, T, beta, reps = 20, 15, 400, 0.10, 150
    fdrs, ledg = [], []
    null = np.zeros(K, dtype=bool)
    null[:k0] = True
    for _ in range(reps):
        if dependence == "independent":
            e0 = _lognormal_e(rng, (k0, T), sigma=1.3)
        else:  # identical e-values on every null stream (arbitrary dependence is allowed by Prop R1)
            e0 = np.repeat(_lognormal_e(rng, (1, T), sigma=1.3), k0, axis=0)
        e1 = _lognormal_e(rng, (K - k0, T), sigma=1.0, mean=2.5)
        out = rc_ed_bh(np.vstack([e0, e1]), beta=beta)
        fdrs.append(time_averaged_fdp(out["alarms"], null, out["open"]))
        ledg.append((out["ledger"][null] / out["n_open"]).mean())
    bound = renewal_fdr_bound(beta, k0, K)
    m, se = float(np.mean(fdrs)), float(np.std(fdrs, ddof=1) / np.sqrt(reps))
    assert m <= bound + 3 * se, (m, se, bound)
    # ledger has mean zero under c = 1 (martingale transform); its SE is large because M is heavy tailed
    assert abs(np.mean(ledg)) < 5 * np.std(ledg, ddof=1) / np.sqrt(reps) + 0.05


def test_floored_rule_alarm_count_bound():
    """Prop R2 numerically: E[# null alarms per stream] <= n / c."""
    rng = np.random.default_rng(16)
    K, T, reps = 10, 600, 200
    c = 50.0
    counts = []
    for _ in range(reps):
        e = _lognormal_e(rng, (K, T), sigma=1.5)
        out = dc_ed_bh(e, beta=1.0, c_floor=c)      # beta = 1 => e-BH rejects whenever M >= K / |R|; floor binds
        counts.append(out["alarms"].sum() / K)
    assert np.mean(counts) <= T / c + 3 * np.std(counts, ddof=1) / np.sqrt(reps)


def test_dc_is_subset_of_rc_and_budget_threshold():
    rng = np.random.default_rng(17)
    e = _lognormal_e(rng, (12, 200), sigma=1.5, mean=1.4)
    rc = rc_ed_bh(e, beta=0.05)
    dc = dc_ed_bh(e, beta=0.05, c_floor=500.0)
    # the floor only removes rejections; states can then differ, so compare the first step where they differ
    first = np.argmax((rc["alarms"] != dc["alarms"]).any(axis=0)) if (rc["alarms"] != dc["alarms"]).any() else None
    if first is not None:
        assert not (dc["alarms"][:, first] & ~rc["alarms"][:, first]).any()
    assert budget_threshold(50, 365.25, 5.0) == pytest.approx(50 * 365.25 / 5)
    with pytest.raises(ValueError):
        budget_threshold(50, 365.25, 0.0)


def test_semisyn_replica_matches_conditional_audit_generator():
    from deva.experiments.conditional_audit import _gen_semisyn_null
    from deva.experiments.innovation_rc import gen_semisyn_null_truth
    for mode in ("ar1_drift", "shared_frailty"):
        a = _gen_semisyn_null(np.random.default_rng(5), 6, 60, 41, 5.0, mode)
        b, mu, pi = gen_semisyn_null_truth(np.random.default_rng(5), 6, 60, 41, 5.0, mode)
        assert np.array_equal(a, b)
        assert mu.shape == (6, 60) and pi.shape == (6, 60, 41)
        assert np.all(np.diff(pi, axis=2) >= -1e-12)


def test_exact_cond_mean_matches_monte_carlo_and_is_le1_when_band_covers_truth():
    """The exact conditional mean of the robust e-value under a correctly specified predictive is <= 1, and it
    agrees with a Monte Carlo average over the same conditional law."""
    from deva.experiments.innovation_rc import exact_cond_mean_e
    from deva.evalues import e_robust
    K, T, D, d_inc, r = 1, 30, 10, 3, 4.0
    mu_true = np.full((K, T), 40.0)
    pi_cum = np.repeat(np.linspace(0.3, 1.0, D)[None, None, :], T, axis=1)
    Y = np.zeros((K, T, D))
    rng = np.random.default_rng(3)
    for t in range(T):
        lam = rng.gamma(r, 40.0 / r)
        Y[0, t] = np.floor(lam * pi_cum[0, t])
    s = 20
    # true predictive mean of the arrival sum, used as mu_hat with a band [0.9, 1.1] that covers phi = 1
    p_inc = np.diff(np.concatenate([[0.0], pi_cum[0, 0, :d_inc + 1]]))
    m = mu_true[0, s] * p_inc[0]
    for d in range(1, d_inc + 1):
        y_p = Y[0, s - d, d - 1]
        m += (r + y_p) * mu_true[0, s - d] * p_inc[d] / (r + mu_true[0, s - d] * pi_cum[0, 0, d - 1])
    mu_hat = np.full((K, T), m)
    lo, hi = np.full(T, 0.9), np.full(T, 1.1)
    c = exact_cond_mean_e(Y, mu_true, pi_cum, r, mu_hat, np.full((K, T), r), lo, hi, d_inc, [s])
    assert np.isfinite(c[0, s])
    # Monte Carlo with the same conditional law
    draws = np.zeros(20000)
    nb = lambda mean, shape, n: rng.negative_binomial(shape, shape / (shape + mean), size=n)  # noqa: E731
    draws += nb(mu_true[0, s] * p_inc[0], r, draws.size)
    for d in range(1, d_inc + 1):
        y_p = Y[0, s - d, d - 1]
        rd = r + y_p
        md = rd * mu_true[0, s - d] * p_inc[d] / (r + mu_true[0, s - d] * pi_cum[0, 0, d - 1])
        draws += nb(md, rd, draws.size)
    mc = e_robust(draws, np.full(draws.size, m), np.full(draws.size, 0.9), np.full(draws.size, 1.1),
                  np.ones(draws.size), np.full(draws.size, r))
    assert c[0, s] == pytest.approx(mc.mean(), rel=0.08)
    # robust e-value with a band that covers the true predictive mean: conditional mean <= 1 (H1 holds here)
    assert c[0, s] <= 1.0 + 1e-9


def test_calibrate_from_rows_interpolates_and_flags():
    from deva.experiments.innovation_rc import _CURVE_KEYS, calibrate_from_rows
    nk = len(_CURVE_KEYS)

    def row(cell, fdrs):
        pts = []
        for s, f in zip((0.01, 0.1, 1.0), fdrs):
            v = [float("nan")] * nk
            v[_CURVE_KEYS.index("fdr_open")] = f
            v[_CURVE_KEYS.index("det_14")] = f * 10
            pts.append([s] + v)
        return {"cell": cell, "curves": {"m": pts, "SR": [p[:1] + p[1:] for p in pts[::-1]]}}

    cal = calibrate_from_rows([row("a", (0.02, 0.06, 0.08)), row("a", (0.02, 0.02, 0.08)),
                               row("b", (0.01, 0.02, 0.03))])
    # cell a: mean (0.02, 0.04, 0.08) -> hits 4% exactly at the middle grid point
    assert cal["a"]["m"]["setting"] == pytest.approx(0.1)
    assert cal["a"]["m"]["flag"] == "interpolated"
    assert cal["b"]["m"]["flag"] == "grid_max_below_target" and cal["b"]["m"]["setting"] == 1.0
    # SR thresholds are ordered the other way round (FDR decreases in ARL): same answer on the reversed grid
    assert cal["a"]["SR"]["setting"] == pytest.approx(0.1) and cal["a"]["SR"]["flag"] == "interpolated"


def test_capped_evalues_leave_decisions_unchanged_and_bound_fdp():
    """Prop R1': capping e at K / (beta (1 + M+(s-1))) changes no alarm and no state; rejected streams keep
    min(M, K/beta) >= K / (beta |R_s|), so FDP_s <= (beta/K) sum_{H0} min(D_s, K/beta)."""
    from deva.detectors.renewal import renewal_cap
    rng = np.random.default_rng(18)
    K, T, beta = 25, 300, 0.05
    e = _lognormal_e(rng, (K, T), sigma=2.5, mean=1.2)
    skip = np.zeros(T, dtype=bool)
    skip[::9] = True
    a = rc_ed_bh(e, beta=beta, start_idx=3, skip=skip)
    cap = renewal_cap(a["m_prev"], K, beta) * (1 + 1e-12)     # guard against rounding of (1 + M+) * cap
    e_cap = np.where(np.isfinite(cap), np.minimum(e, cap), e)
    b = rc_ed_bh(e_cap, beta=beta, start_idx=3, skip=skip)
    assert np.array_equal(a["alarms"], b["alarms"])
    assert np.allclose(np.nan_to_num(a["m_prev"]), np.nan_to_num(b["m_prev"]))
    assert np.allclose(b["removed"], np.minimum(a["removed"], K / beta), rtol=1e-9)
    null = np.zeros(K, dtype=bool)
    null[:15] = True
    for t in np.flatnonzero(a["open"]):
        R = a["alarms"][:, t]
        if R.any():
            fdp = (R & null).sum() / R.sum()
            assert fdp <= beta / K * b["removed"][null, t].sum() * (1 + 1e-9) + 1e-12
