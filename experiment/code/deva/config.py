"""Frozen method configurations.

``LEGACY`` reproduces the 77d7f28 shipped SB-DEVA-R exactly (regression anchor).  The v2 candidates
of roadmap section 2 differ in the predictive kernel and band; the configuration locked at Gate 0
is read from ``experiment/config/sbdeva_v2.json`` by ``load_primary_config``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace

from .paths import CONFIG_DIR


@dataclass(frozen=True)
class SBDevaConfig:
    name: str = "legacy"
    # --- detector ---
    alpha: float = 0.05
    d_inc: int = 7
    lambdas: tuple = (0.0, 0.70, 0.88)
    cap: float = 5000.0                    # C_max of the finite-memory recursion
    robust: bool = True
    boosted: bool = True
    b_max: float = 80.0
    n_bisect: int = 18
    start_daily: int = 35
    start_weekly: int = 6
    # --- predictive law (roadmap 2.2) ---
    kernel: str = "legacy_065_035"         # legacy_065_035 | uncond_r1 | cond_prop | exact_conv
    c_win: float = 1.0
    delay_model: str = "legacy"            # legacy (lag-only pi_hat) | weekday (roadmap 2.1)
    delay_mode: str = "estimated"          # estimated | pi1 | same_lag | lag0_local (roadmap 3.1 ablations)
    clip_neg_inc: bool = True
    # --- weekday delay profile (roadmap 2.1) ---
    wd_w_start: int = 35
    wd_w_end: int = 150
    wd_tau: float = 15.0
    # --- closed reporting days (roadmap 2.1) ---
    closed_day_skip: bool = False
    omega_closed: float = 0.05
    omega_window: int = 56
    # --- band (roadmap 2.3) ---
    band_mode: str = "legacy_pi"           # legacy_pi | onestep_global | onestep_weekday
    band_q: tuple = (0.05, 0.95)
    band_noise_correct: bool = False       # deviation candidate D-006 (systematic part of u_s only)
    phi_clip: tuple = (0.65, 0.98, 1.02, 1.30)
    band_d_mature: int = 60                # legacy band only
    band_min_pooled: float = 200.0         # legacy band only
    # --- diagnostics ---
    track_boost: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    def with_(self, **kw) -> "SBDevaConfig":
        return replace(self, **kw)


LEGACY = SBDevaConfig()

# Roadmap 2 common v2 settings; the kernel/band variants below are the Gate 0 candidates.
_V2_BASE = SBDevaConfig(
    name="v2_base", cap=500.0, delay_model="weekday", closed_day_skip=True,
    band_mode="onestep_global", band_q=(0.05, 0.95), phi_clip=(0.65, 0.98, 1.02, 1.45),
)
V2_CANDIDATES = {
    "V2-CondProp-c0.5": _V2_BASE.with_(name="V2-CondProp-c0.5", kernel="cond_prop", c_win=0.5),
    "V2-CondProp-c1.0": _V2_BASE.with_(name="V2-CondProp-c1.0", kernel="cond_prop", c_win=1.0),
    "V2-UncondR1": _V2_BASE.with_(name="V2-UncondR1", kernel="uncond_r1"),
    "V2-ExactConv": _V2_BASE.with_(name="V2-ExactConv", kernel="exact_conv", c_win=1.0),
}

PRIMARY_CONFIG_FILE = CONFIG_DIR / "sbdeva_v2.json"


def _primary_path():
    import os
    return os.environ.get("DEVA_PRIMARY_CONFIG", str(PRIMARY_CONFIG_FILE))


def config_from_dict(d: dict) -> SBDevaConfig:
    d = dict(d)
    for k in ("lambdas", "band_q", "phi_clip"):
        if k in d and isinstance(d[k], list):
            d[k] = tuple(d[k])
    known = SBDevaConfig.__dataclass_fields__.keys()
    return SBDevaConfig(**{k: v for k, v in d.items() if k in known})


def load_primary_config(path=None) -> SBDevaConfig:
    """The SB-DEVA-R v2 configuration locked at Gate 0 (written by the Gate 0 decision).
    ``DEVA_PRIMARY_CONFIG`` may point to another file (smoke tests only)."""
    with open(path or _primary_path(), encoding="utf-8") as fh:
        payload = json.load(fh)
    return config_from_dict(payload["config"])


def weekly_variant(cfg: SBDevaConfig) -> SBDevaConfig:
    """Weekly-panel version (SurvStat influenza): lag-only delay model, no closed days,
    weekly lambda grid and d_inc as in 77d7f28 (run_empirical.py:551-559)."""
    return cfg.with_(name=cfg.name + "-weekly", lambdas=(0.0, 0.50, 0.75), d_inc=2,
                     delay_model="legacy", closed_day_skip=False,
                     band_d_mature=6, band_min_pooled=50.0,
                     band_mode="onestep_global" if cfg.band_mode == "onestep_weekday" else cfg.band_mode)
