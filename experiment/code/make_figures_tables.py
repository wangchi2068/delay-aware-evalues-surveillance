#!/usr/bin/env python
"""Entry point: every paper figure and table from experiment/results (implementation: deva/reporting/build.py).

  python experiment/code/make_figures_tables.py                   # paper/figures, paper/tables, manifests
  python experiment/code/make_figures_tables.py --check-manifest  # tables reproduce byte for byte + match manifest
"""
import sys

import _single_thread  # noqa: F401  (must precede numpy)
from deva.reporting.build import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
