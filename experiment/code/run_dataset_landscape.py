#!/usr/bin/env python
"""Entry point for dataset landscape summary JSON."""
import sys

import _single_thread  # noqa: F401
from deva.experiments.dataset_landscape import main

if __name__ == "__main__":
    sys.exit(main())
