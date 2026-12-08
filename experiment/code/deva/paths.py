"""Repository-relative paths. No absolute machine paths anywhere in the code base."""

from __future__ import annotations

import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]          # experiment/code
EXPERIMENT_DIR = CODE_DIR.parent                         # experiment
REPO_ROOT = EXPERIMENT_DIR.parent                        # repository root
DATA_DIR = EXPERIMENT_DIR / "data"
RESULTS_DIR = Path(os.environ.get("DEVA_RESULTS_DIR", str(EXPERIMENT_DIR / "results")))
PAPER_DIR = REPO_ROOT / "paper"
CONFIG_DIR = EXPERIMENT_DIR / "config"


def results_path(name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / name
