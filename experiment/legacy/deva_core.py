"""Compatibility shim: the 77d7f28 ``deva_core`` API on top of the refactored ``deva`` package.

Used only by the archived scripts in experiment/legacy/ so that the archived JSON files stay reproducible.
"""
import _compat  # noqa: F401

from deva.boost import compute_conditional_boost_factor, compute_exact_boost_factor  # noqa: F401
from deva.detectors.deva_1d import run_deva_v1  # noqa: F401
from deva.detectors.ms_deva import run_deva_v2  # noqa: F401
from deva.detectors.sb_deva import run_sb_deva  # noqa: F401
from deva.ebh import e_bh  # noqa: F401
from deva.ebh import truncation_map as _truncation_map  # noqa: F401
from deva.evalues import RHO_GRID, _compute_log_e_single, _compute_rob_e_vec  # noqa: F401
from deva.nb import nb_logpmf, nb_pmf  # noqa: F401
from deva.nuisance.band import calibrate_ambiguity_band  # noqa: F401
from deva.nuisance.baseline import WINSOR_92_CONSISTENCY  # noqa: F401
from deva.nuisance.components import estimate_causal_components  # noqa: F401
