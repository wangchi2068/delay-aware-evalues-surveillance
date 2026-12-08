#!/usr/bin/env python
"""Entry point; the implementation is in deva/experiments/empirical.py."""
import sys

import _single_thread  # noqa: F401  (must precede numpy)
from deva.experiments.empirical import main

if __name__ == "__main__":
    sys.exit(main())
