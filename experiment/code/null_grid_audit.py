#!/usr/bin/env python
"""Entry point for E1 (implementation: deva/experiments/simulation_suite.py)."""
import sys

import _single_thread  # noqa: F401  (must precede numpy)
from deva.experiments.simulation_suite import main

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--exp" not in argv:
        argv = ["--exp", "E1"] + argv
    sys.exit(main(argv))
