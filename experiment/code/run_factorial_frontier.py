#!/usr/bin/env python
"""Run the 2xN reporting-calendar factorial & matched-FDR frontier study."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _single_thread  # noqa: F401,E402
from deva.experiments.factorial_frontier import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
