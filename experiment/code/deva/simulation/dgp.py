"""Reference-date Poisson-Gamma reporting-triangle generator (77d7f28 DGP plus stress options).

With all stress options at their defaults the random-number stream and the output are identical to
the shipped ``run_simulation.generate_triangle`` (legacy null-grid and S1-S9 numbers reproduce).
Stress options (roadmap E2) are deterministic transformations or parameter changes that do not add
random draws:

- ``closed_weekdays``  reporting days t with t mod 7 in the set publish nothing; everything that would
                       have been reported is released on the next open reporting day (S10: (6, 0) =
                       Sunday/Monday closure with Tuesday backlog; day index 0 is a Monday, matching the
                       weekday factors dow_true whose two low values are indices 5, 6 = Sat, Sun);
- ``pi_drift``         cumulative reporting fractions scaled by (1 + pi_drift * t / T) (S11a/b, +-0.2);
- ``baseline_trend``   multiplicative non-outbreak trend exp(baseline_trend * t / T) (S12a);
- ``baseline_step``    (t0_frac, factor): baseline multiplied by ``factor`` from day t0_frac*T (S12b);
- ``wave_sd``/``wave_amp``  width (days) and amplitude of the Gaussian waves (S14 sharp short waves).
"""

from __future__ import annotations

import numpy as np

BASE_PI = np.array([
    0.281, 0.494, 0.588, 0.653, 0.702, 0.742, 0.774, 0.800,
    0.822, 0.840, 0.855, 0.867, 0.877, 0.885, 0.891, 0.897,
    0.903, 0.908, 0.913, 0.918, 0.922, 0.926, 0.929, 0.932,
    0.935, 0.937, 0.939, 0.941, 0.943, 0.945, 0.947, 0.949,
    0.950, 0.952, 0.953, 0.955, 0.956, 0.957, 0.958, 0.959,
    0.960,
], dtype=np.float64)

DOW_TRUE = np.array([1.15, 1.10, 1.08, 1.05, 1.02, 0.82, 0.78])
EVAL_START = 110


def delay_profile(kind: str, D: int = 41) -> np.ndarray:
    if kind == "none":
        return np.ones(D, dtype=np.float64)
    p = BASE_PI[:D].copy()
    if kind == "fast":
        p = np.power(p, 0.55)
    elif kind == "slow":
        p = np.power(p, 1.85)
    return np.maximum.accumulate(np.clip(p, 0.05, 1.0))


def apply_reporting_closures(Y: np.ndarray, closed_weekdays) -> np.ndarray:
    """Hold reported cumulative counts constant on closed reporting days (backlog released next open day)."""
    if not closed_weekdays:
        return Y
    K, T, D = Y.shape
    closed = np.isin(np.arange(T + D) % 7, list(closed_weekdays))
    last_open = np.full(T + D, -1)
    lo = -1
    for s in range(T + D):
        if not closed[s]:
            lo = s
        last_open[s] = lo
    Yc = np.zeros_like(Y)
    for t in range(T):
        for d in range(D):
            s_eff = last_open[t + d]
            if s_eff >= t:
                Yc[:, t, d] = Y[:, t, s_eff - t]
    return Yc


def generate_triangle(
    rng: np.random.Generator,
    K: int = 16,
    T: int = 420,
    D: int = 41,
    level_range: tuple[float, float] = (3.0, 150.0),
    r_true: float = 20.0,
    n_waves: int = 4,
    delay_kind: str = "ref",
    shift_at_60: float = 1.0,
    *,
    closed_weekdays: tuple = (),
    pi_drift: float = 0.0,
    baseline_trend: float = 0.0,
    baseline_step: tuple | None = None,
    wave_sd: float = 20.0,
    wave_amp: float = 2.6,
    return_truth: bool = False,
):
    """Returns (Y, final_counts, dates, true_events, true_elev) and, if ``return_truth``, a dict with
    ``base_mu`` (E[final count] without frailty, waves included), ``mu_nowave`` and ``pi_true``."""
    levels = np.exp(rng.uniform(np.log(level_range[0]), np.log(level_range[1]), size=K))
    ts = np.arange(T, dtype=np.float64)
    phase = rng.uniform(0, 2 * np.pi)
    season = 1.0 + 0.25 * np.sin(2.0 * np.pi * ts / 365.0 + phase)
    base_mu = levels[:, None] * season[None, :] * DOW_TRUE[None, np.arange(T) % 7]
    if baseline_trend != 0.0:
        base_mu = base_mu * np.exp(baseline_trend * ts / T)[None, :]
    if baseline_step is not None:
        base_mu = base_mu * np.where(ts >= int(baseline_step[0] * T), baseline_step[1], 1.0)[None, :]
    mu = base_mu.copy()

    wave_mult = np.ones((K, T), dtype=np.float64)
    if n_waves > 0:
        wave_centers = np.linspace(155, T - 45, n_waves) + rng.uniform(-10, 10, size=n_waves)
        for wc in wave_centers:
            is_nat = rng.random() < 0.60
            if is_nat:
                affected = np.ones(K, dtype=bool)
            else:
                affected = rng.random(K) < 0.50
                if not np.any(affected):
                    affected[rng.integers(0, K)] = True
            amp_base = wave_amp * np.exp(rng.normal(0.0, 0.22, size=K))
            sd_w = wave_sd
            gauss = np.exp(-0.5 * ((ts - wc) / sd_w) ** 2)
            for i in range(K):
                if affected[i]:
                    m_add = 1.0 + amp_base[i] * gauss
                    mu[i] *= m_add
                    wave_mult[i] *= m_add

    true_elev = wave_mult >= 1.5
    true_events = []
    min_len = 5 if wave_sd >= 10 else 2
    for i in range(K):
        t = EVAL_START
        while t < T:
            if true_elev[i, t]:
                onset = t
                while t < T and true_elev[i, t]:
                    t += 1
                end = t
                if end - onset >= min_len:
                    true_events.append({"state_idx": i, "onset_idx": int(onset), "end_idx": int(end)})
            else:
                t += 1

    lam = rng.gamma(shape=r_true, scale=mu / r_true)
    final_counts = rng.poisson(lam).astype(np.float64)

    base_pi = delay_profile(delay_kind, D)
    jitter = np.exp(rng.normal(0.0, 0.05, size=(K, 1)))
    Y = np.zeros((K, T, D), dtype=np.float64)
    pi_true = np.zeros((K, T, D), dtype=np.float64) if return_truth else None

    for t in range(T):
        pi_t = np.clip(base_pi[None, :] * jitter, 0.02, 1.0)
        if shift_at_60 != 1.0 and t >= int(0.6 * T):
            pi_t = np.clip(pi_t * shift_at_60, 0.02, 1.0)
        if pi_drift != 0.0:
            pi_t = np.clip(pi_t * (1.0 + pi_drift * t / T), 0.02, 1.0)
        pi_t = np.maximum.accumulate(pi_t, axis=1)
        if return_truth:
            pi_true[:, t, :] = pi_t
        if delay_kind == "none":
            Y[:, t, :] = final_counts[:, t : t + 1]
            continue
        rem = final_counts[:, t].astype(np.int64)
        cum = np.zeros(K, dtype=np.int64)
        prev_p = np.zeros(K, dtype=np.float64)
        for d in range(D):
            p_cond = (pi_t[:, d] - prev_p) / np.maximum(1.0 - prev_p, 1e-9)
            p_cond = np.clip(p_cond, 0.0, 1.0)
            inc = rng.binomial(rem, p_cond)
            cum += inc
            rem -= inc
            Y[:, t, d] = cum.astype(np.float64)
            prev_p = pi_t[:, d]

    Y = apply_reporting_closures(Y, closed_weekdays)
    dates = np.array([f"day_{t:04d}" for t in range(T)])
    if return_truth:
        return Y, final_counts, dates, true_events, true_elev, {"base_mu": mu, "mu_nowave": base_mu, "pi_true": pi_true}
    return Y, final_counts, dates, true_events, true_elev


# 77d7f28 name
_delay_profile = delay_profile
