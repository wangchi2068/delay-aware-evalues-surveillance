import numpy as np

from deva.predictive import exact_conv_pmf, nb_pgf_fft_pmf


def test_conditional_predictive_reference_date_model():
    """Simulate the reference-date Poisson-Gamma model, condition on Y(s-1) and compare the lag-d
    increment moments with m_cond and m_cond + m_cond^2 / r_cond (roadmap 2.2, Lemma 4.1(a))."""
    rng = np.random.default_rng(1)
    r1, mu0, pi_prev, p_d = 4.0, 30.0, 0.5, 0.2
    n = 2_000_000
    G = rng.gamma(r1, 1.0 / r1, size=n)
    y_prev = rng.poisson(G * mu0 * pi_prev)
    inc = rng.poisson(G * mu0 * p_d)
    for y in (5, 15, 30):
        sel = y_prev == y
        r_c = r1 + y
        m_c = (r1 + y) / (r1 + mu0 * pi_prev) * mu0 * p_d
        assert abs(inc[sel].mean() / m_c - 1) < 0.02
        assert abs(inc[sel].var() / (m_c + m_c ** 2 / r_c) - 1) < 0.03


def test_conditional_predictive_d0_reduces_to_nb():
    from deva.nb import nb_pmf
    ys = np.arange(400)
    pmf = nb_pgf_fft_pmf(np.array([12.0]), np.array([3.0]), 512)
    assert np.max(np.abs(pmf[:400] - nb_pmf(ys, 12.0, 3.0))) < 1e-12


def test_convolution_moments_and_mass():
    m = np.array([10.0, 5.0, 2.5, 1.0])
    r = np.array([3.0, 20.0, 40.0, 100.0])
    pmf = nb_pgf_fft_pmf(m, r, 1024)
    ys = np.arange(1024)
    assert abs(pmf.sum() - 1) < 1e-10
    mean = (ys * pmf).sum()
    var = ((ys - mean) ** 2 * pmf).sum()
    assert abs(mean - m.sum()) < 1e-8
    assert abs(var - np.sum(m + m ** 2 / r)) < 1e-6
    mix = exact_conv_pmf(m, r, 1024, frailty_shape=5.0, n_quad=32)
    assert abs(mix.sum() - 1) < 1e-8
    mean_mix = (ys * mix).sum()
    assert abs(mean_mix - m.sum()) < 1e-6
