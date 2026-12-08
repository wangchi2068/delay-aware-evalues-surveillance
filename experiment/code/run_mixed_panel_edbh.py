#!/usr/bin/env python
"""Entry point for mixed null/non-null panel & calendar-aware restarted e-d-BH benchmark."""
import sys

import _single_thread  # noqa: F401
from deva.experiments.mixed_panel_edbh import main

if __name__ == "__main__":
    sys.exit(main())
