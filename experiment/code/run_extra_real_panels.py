#!/usr/bin/env python
"""Run the calendar factorial on the three additional SurvStat panels.

The estimator code is unchanged from the RKI/influenza factorial; this driver only supplies the panel and
its fractional development/held-out split.  Results are written to experiment/results/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import _single_thread  # noqa: F401  (must precede numpy)
import numpy as np

from deva.config import load_primary_config
from deva.experiments.common import LEGACY_SIM, load_survstat_extra
from deva.experiments.factorial_frontier import eval_real_factorial
from deva.paths import results_path
from deva.utils.jsonio import dump_json

PANELS = ("pneumococcal", "covid19", "rsv")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", choices=PANELS + ("all",), default="all")
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args(argv)

    primary = load_primary_config()
    names = PANELS if args.panel == "all" else (args.panel,)
    out = {}
    for name in names:
        t0 = time.perf_counter()
        P = load_survstat_extra(name)
        res = eval_real_factorial(P, True, primary, LEGACY_SIM)
        out[name] = {
            "shape": list(P["Y"].shape),
            "dates": [str(P["dates"][0]), str(P["dates"][-1])],
            "split": {k: int(P[k]) for k in ("dev_start", "dev_end", "ho_end", "onset_end")},
            "factorial": res,
        }
        print(f"[extra] {name}: {time.perf_counter() - t0:.1f}s", flush=True)
    path = results_path(f"extra_real_panels_{args.tag}.json")
    dump_json(out, path)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
