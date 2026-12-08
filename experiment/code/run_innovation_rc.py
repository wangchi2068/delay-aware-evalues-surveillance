#!/usr/bin/env python
"""Entry point; the implementation is in deva.experiments.innovation_rc (RC-e-d-BH, pre-registered evaluation)."""
import sys

import _single_thread  # noqa: F401  (must precede numpy)
from deva.experiments.innovation_rc import main

if __name__ == "__main__":
    sys.exit(main())
