import numpy as np

from deva.baselines.classical import B5_LABEL, compute_b5_nbexc_pvalues
from deva.baselines.nowcast import compute_b8_pvalues, run_b8_bayes_nowcast
from deva.detectors.online import e_lond, eprocess_ebh, lord_gamma, sr_e_detector
from deva.evaluation.bootstrap import block_bootstrap_rates, cluster_bootstrap_detection, wave_clusters
from deva.evaluation.surveillance import false_alarm_rate_per_year, null_arl, quiet_cells
from deva.nuisance.components import estimate_causal_components
from deva.simulation.dgp import generate_triangle


def test_b5_label():
    assert B5_LABEL == "B5 NB-exceedance (2x var)"


def test_b8_null_pvalues_roughly_uniform_and_causal():
    Y, fc, _, _, _ = generate_triangle(np.random.default_rng(5), K=8, T=260, n_waves=0)
    comp = estimate_causal_components(Y)
    out = compute_b8_pvalues(Y, comp)
    p = out["pvals"][:, 110:]
    assert 0.2 < np.mean(p) < 0.8
    alarms = run_b8_bayes_nowcast(out["pvals"], alpha=0.05)["alarms"]
    assert alarms[:, 110:].any(axis=0).mean() < 0.25
    # nowcast is close to the final count on average
    ratio = out["nowcast"][:, 150:250].sum() / sum(fc[:, s - 6:s + 1].sum() for s in range(150, 250))
    assert 0.85 < ratio < 1.15
    b5 = compute_b5_nbexc_pvalues(Y, comp)
    assert b5.shape == Y.shape[:2]


def test_lord_gamma_summable():
    assert lord_gamma(10 ** 6).sum() <= 1.0


def test_online_procedures_null_behaviour():
    rng = np.random.default_rng(3)
    K, T = 16, 300
    e = np.exp(rng.normal(-0.5, 1.0, size=(K, T)))      # E[e] = 1
    assert e_lond(e, alpha=0.05).sum() <= 5
    out = sr_e_detector(e, threshold=16 * 20)
    assert out["alarms"].sum() < 40
    eb = eprocess_ebh(e, alpha=0.05)
    assert eb["alarms"].any(axis=0).mean() < 0.1


def test_block_bootstrap_and_clusters():
    rng = np.random.default_rng(0)
    K, T = 16, 400
    truth = np.zeros((K, T), bool)
    truth[:, 100:140] = True
    alarms = rng.random((K, T)) < 0.03
    alarms[:, 100:140] |= rng.random((K, 40)) < 0.5
    bb = block_bootstrap_rates(alarms, truth, 0, T, block_len=28, n_boot=500)
    assert bb["fdp_ci"][0] <= bb["fdp"] <= bb["fdp_ci"][1]
    assert bb["far_ci"][0] <= bb["far"] <= bb["far_ci"][1]
    ids = wave_clusters(np.array([10, 15, 60, 61, 200]), gap=21)
    assert list(ids) == [0, 0, 1, 1, 2]
    cb = cluster_bootstrap_detection(np.array([1, 1, 0, 1, 0]), ids, n_boot=200)
    assert cb["n_clusters"] == 3


def test_surveillance_stats():
    a = np.zeros((4, 365), bool)
    a[0, 10] = a[1, 50] = a[2, 50] = True
    fa = false_alarm_rate_per_year(a, None, 0, 365)
    assert fa["false_alarms"] == 3 and fa["false_alarm_days"] == 2
    arl = null_arl(np.array([[0, 0, 1, 0], [0, 0, 0, 0]], bool))
    assert arl["rmst_first_alarm"] == (3 + 4) / 2 and arl["share_censored"] == 0.5
    truth = np.zeros((2, 100), bool)
    truth[0, 40:50] = True
    q = quiet_cells(truth, 30, 0, 100)
    assert not q[0, 60] and q[0, 85] and q[1, 60]


def test_unclipped_increments_floor_negative_sums():
    """Net per-lag increments may give a negative arrival sum; the sensitivity floors the sum at zero."""
    import numpy as np
    from deva.predictive import arrival_increments
    Y = np.zeros((1, 12, 8))
    Y[0, :, :] = np.arange(8)[None, :] + 5.0          # cumulative counts increasing in the lag
    Y[0, 3, 4:] -= 30.0                                # a large downward revision at lag 4 of reference day 3
    net = arrival_increments(Y, 7, clip_neg_inc=False)
    clipped = arrival_increments(Y, 7, clip_neg_inc=True)
    assert net["dx"].min() >= 0.0 and net["n_negative_sum_floored"] >= 1
    assert np.all(net["dx"] <= clipped["dx"])


def test_eprocess_ebh_log_scale_matches_product_and_survives_overflow():
    import numpy as np
    from deva.detectors.online import eprocess_ebh
    rng = np.random.default_rng(3)
    e = rng.gamma(2.0, 0.5, size=(5, 60))
    out = eprocess_ebh(e, alpha=0.05)
    S = np.zeros(5)
    for t in range(60):
        S = e[:, t] * (S + 1.0 / ((t + 1) * (t + 2.0)))
        assert np.allclose(out["score"][:, t], S, rtol=1e-10)
    big = np.full((2, 400), 1e6)          # product overflows float64 without the log scale
    big[:, 300:] = 0.5
    res = eprocess_ebh(big, alpha=0.05)
    assert np.all(np.isfinite(res["score"])) and res["alarms"][:, 299].all()
