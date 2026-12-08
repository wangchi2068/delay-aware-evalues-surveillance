#!/usr/bin/env python
"""Entry point; the implementation is in deva/experiments/r_official.py."""
import sys

import _single_thread  # noqa: F401  (must precede numpy)
from deva.experiments.r_official import main

if __name__ == "__main__":
    sys.exit(main())
