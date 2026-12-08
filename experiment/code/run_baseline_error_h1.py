#!/usr/bin/env python
"""Entry point for two-parameter baseline error and 500-draw conditional (H1) audit."""
import sys

import _single_thread  # noqa: F401
from deva.experiments.baseline_error_h1 import main

if __name__ == "__main__":
    sys.exit(main())
