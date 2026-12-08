"""Compatibility shim: the 77d7f28 ``eval_metrics`` API (see deva.evaluation)."""
import _compat  # noqa: F401

from deva.ebh import holm_bonferroni  # noqa: F401
from deva.evaluation.events import *  # noqa: F401,F403
from deva.evaluation.events import _episode_overlaps_truth, _rolling_centered_mean_in_split  # noqa: F401
from deva.evaluation.inference import *  # noqa: F401,F403
from deva.evaluation.inference import _leave_one_cluster_out, _signflip_permutation_p  # noqa: F401
from deva.evaluation.metrics import *  # noqa: F401,F403
