#!/usr/bin/env python
"""Gate 0 entry point (see deva/experiments/gate0.py)."""
import sys

import _single_thread  # noqa: F401  (must precede numpy)
from deva.experiments.gate0 import main

if __name__ == "__main__":
    sys.exit(main())
