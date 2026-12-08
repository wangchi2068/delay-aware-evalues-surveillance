"""Assembly of the nuisance components used by every detector."""

from __future__ import annotations

import numpy as np

from .baseline import estimate_baseline_dispersion
from .delay import estimate_pi_hat_legacy, estimate_weekday_delay_profile


def estimate_causal_components(
    Y: np.ndarray,
    scales: tuple[int, ...] = (1, 3, 7, 14),
    baseline_mode: str = "deva_unbiased",
    is_weekly: bool = False,
    use_dow: bool = True,
    asym_up: float = 0.5,
    exp_down: float = 0.5,
    base_win_days: int = 49,
    r1_clip: tuple[float, float] = (2.0, 250.0),
) -> dict:
    """Strictly causal estimation of pi_hat, dow, mu0 and r_{i,w} (77d7f28 interface and numerics).

    At reporting time s ONLY Y[:, u, d] with u + d <= s - 1 is accessed.
    """
    if baseline_mode == "local7w_v1":
        asym_up = 1.0
        exp_down = 1.0
    pi_hat = estimate_pi_hat_legacy(Y, is_weekly=is_weekly, baseline_mode=baseline_mode)
    rest = estimate_baseline_dispersion(
        Y, pi_hat, scales=scales, is_weekly=is_weekly, use_dow=use_dow,
        asym_up=asym_up, exp_down=exp_down, base_win_days=base_win_days, r1_clip=r1_clip,
    )
    return {"pi_hat": pi_hat, **rest}


def add_weekday_delay_profile(Y: np.ndarray, comp: dict, d_max: int, **kw) -> dict:
    """Attach the reporting-weekday delay profile (roadmap 2.1) to ``comp`` (in place) and return it."""
    comp["weekday_delay"] = estimate_weekday_delay_profile(Y, d_max=d_max, pi_fallback=comp["pi_hat"], **kw)
    return comp
