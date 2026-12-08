#!/usr/bin/env python
"""Run the M2 realised conditional audit and M3 semi-synthetic/shared-frailty null checks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _single_thread  # noqa: F401,E402
from deva.experiments.conditional_audit import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
