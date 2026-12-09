#!/usr/bin/env python
"""K=50 AR(1) drift probe for the renewal ledger (revision r4).

The audit block of the pre-registered evaluation holds K = 16 all-null panels.  This probe repeats the
AR(1)-drift cell at K = 50 with the same generator, front-end, decision rule and capped ledger, to check
whether the inequality of Proposition 4.5 is specific to K = 16.  It reads no earlier result file and
writes ``experiment/results/drift_probe_k50_ar1.json``.

Seeds are ``870000 + rep``, disjoint from the audit block (860000 + 1000 c + rep).

Usage:  python experiment/code/run_drift_probe.py [--reps 15]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "experiment" / "code"))

import deva.experiments.innovation_rc as ir  # noqa: E402

OUT = REPO / "experiment" / "results" / "drift_probe_k50_ar1.json"
BASE_SEED = 870000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ir.AUDIT_K = 50
    spec = {"mode": "ar1_drift", "r": 5.0}
    v2 = ir.load_primary_config().to_dict()
    rows = []
    for rep in range(args.reps):
        task = {"key": f"PROBE|k50_ar1|{rep}", "cell": "k50_ar1", "rep": rep, "spec": spec,
                "v2_cfg": v2, "seed": BASE_SEED + rep}
        rows.append(ir.eval_audit_rep(task))
        print(f"rep {rep + 1}/{args.reps}: fdr={rows[-1]['rc_fdr']:.4f} "
              f"excess={rows[-1]['excess_per_step_capped']:+.4f}", flush=True)

    fdr = np.array([r["rc_fdr"] for r in rows], float)
    exc = np.array([r["excess_per_step_capped"] for r in rows], float)
    bound = 0.05 * (1.0 + exc)
    diff = fdr - bound
    rng = np.random.default_rng(BASE_SEED)
    idx = rng.integers(0, fdr.size, size=(10000, fdr.size))
    boot = fdr[idx].mean(1)
    bootd = diff[idx].mean(1)

    payload = {
        "meta": {
            "git_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                      capture_output=True, text=True).stdout.strip(),
            "script": "experiment/code/run_drift_probe.py",
            "script_sha256": hashlib.sha256(HERE.read_bytes()).hexdigest(),
            "command": "python experiment/code/run_drift_probe.py --reps %d" % args.reps,
            "K": 50, "spec": spec, "beta": 0.05,
            "seeds": f"{BASE_SEED} + rep, rep = 0..{args.reps - 1}",
        },
        "n": len(rows),
        "rc_fdr_mean": float(fdr.mean()),
        "rc_fdr_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "excess_per_step_capped_mean": float(exc.mean()),
        "bound_mean": float(bound.mean()),
        "bound_ci95": [float(np.quantile(0.05 * (1.0 + exc), 0.025)), float(np.quantile(0.05 * (1.0 + exc), 0.975))],
        "diff_mean": float(diff.mean()),
        "diff_se": float(diff.std(ddof=1) / np.sqrt(diff.size)),
        "diff_ci95": [float(np.quantile(bootd, 0.025)), float(np.quantile(bootd, 0.975))],
        "share_fdr_below_bound": float(np.mean(fdr <= bound)),
        "rows": rows,
        "seconds": time.perf_counter() - t0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({payload['n']} reps, {payload['seconds']:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
