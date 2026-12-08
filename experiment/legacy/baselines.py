"""Compatibility shim: the 77d7f28 ``baselines`` API (see deva.baselines)."""
import _compat  # noqa: F401

from deva.baselines.classical import *  # noqa: F401,F403
from deva.baselines.classical import compute_b5_boda_pvalues, run_b5_boda  # noqa: F401
from deva.ebh import benjamini_hochberg  # noqa: F401
