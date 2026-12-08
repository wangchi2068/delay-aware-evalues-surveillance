#!/usr/bin/env python
"""Cross-platform driver for every experiment of the revision (roadmap 5.1 run_all.py, review M12).

Runs each stage as a subprocess with the current interpreter (sys.executable) from the repository root;
all paths are repository-relative.  Stages (default order):

  tests     pytest (fast tests, then the slow legacy regression)
  theory    E0  theory checks C1-C11               -> experiment/results/theory_checks.json
  e1        E1  wave-free null grid (200 reps)     -> experiment/results/null_grid_audit_v2.json
  e1clip    E1  r_hat_1 lower clip 0.5 (U-06)      -> experiment/results/null_grid_r1clip_v2.json
  e2        E2  stress scenarios + band frontier   -> experiment/results/stress_simulations.json
  e3        E3  S1-S9 simulation                    -> experiment/results/simulation_s1_s9_v2.json
  e4        E4  RKI + influenza, then audit          -> empirical_*_v3.json (r3), diagnostics_optionA.json
  e5        E5  CRAN surveillance comparators      -> r_official_eval_v2.json (needs R; set RSCRIPT)
  extra     New two-parameter baseline audit, mixed panel + e-d-BH, factorial/frontier, conditional audit and
            dataset landscape (revision r3: mixed panel and factorial write *_v3.json)
  r3        reset x boost/discount ablation (review P2-1) -> ablation_reset_boost_v3_{rki,mixed}.json
  figures   tables and figures                     -> paper/tables, paper/figures

Gate 0 (algorithm lock) is not part of the default run: `python experiment/code/gate0.py --stage A|B ...`.

Examples:
  python experiment/code/run_all.py                      # everything except e5 if R is missing
  python experiment/code/run_all.py --only e1,e3 --workers 8
  python experiment/code/run_all.py --smoke              # every stage on tiny replication counts
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
STAGES = ["tests", "theory", "e1", "e1clip", "e2", "e3", "e4", "e5", "extra", "r3", "figures"]


def _cmd(stage: str, a) -> list[list[str]]:
    py = sys.executable
    rel = lambda p: str((CODE / p).relative_to(ROOT))  # noqa: E731
    w = ["--workers", str(a.workers)]
    rows = ["--rows-dir", a.rows_dir] if a.rows_dir else []
    reps = (["--reps", str(a.reps)] if a.reps else []) if not a.smoke else ["--reps", "2"]
    if stage == "tests":
        return [[py, "-m", "pytest", "-q", "-m", "not slow"], [py, "-m", "pytest", "-q", "-m", "slow"]]
    if stage == "theory":
        return [[py, rel("theory_checks.py")]]
    if stage == "e1":
        return [[py, rel("null_grid_audit.py"), *w, *reps, *rows]]
    if stage == "e1clip":
        return [[py, rel("null_grid_audit.py"), "--exp", "E1clip", *w, *reps, *rows]]
    if stage == "e2":
        return [[py, rel("stress_simulations.py"), *w, *reps, *rows]]
    if stage == "e3":
        return [[py, rel("run_simulation.py"), *w, *reps, *rows]]
    if stage == "e4":
        return [[py, rel("run_empirical.py"), *(["--quick"] if a.smoke else [])], [py, rel("audit_diagnostics.py")]]
    # r3 drivers refuse to run from an uncommitted code tree; smoke runs (outputs outside the results tree) may.
    dirty = ["--allow-dirty"] if a.smoke else []
    if stage == "e5":
        rs = os.environ.get("RSCRIPT") or shutil.which("Rscript")
        if not rs:
            print("[run_all] e5 skipped: no Rscript (set RSCRIPT; see experiment/README_code.md)")
            return []
        return [[py, rel("r_official.py"), "all", "--rscript", rs]]
    if stage == "extra":
        r_m = ["--reps", str(a.reps)] if a.reps else (["--reps", "2"] if a.smoke else [])
        d_m = ["--draws", "20"] if a.smoke else []
        return [
            [py, rel("run_baseline_error_h1.py"), *r_m, *d_m],
            [py, rel("run_mixed_panel_edbh.py"), *w, *r_m, *dirty],
            [py, rel("run_factorial_frontier.py"), *w, *r_m, *dirty],
            [py, rel("run_conditional_audit.py"), *w, *(["--reps", "2"] if a.smoke else [])],
            [py, rel("run_dataset_landscape.py")],
        ]
    if stage == "r3":
        r_m = ["--reps", str(a.reps)] if a.reps else (["--reps", "2"] if a.smoke else [])
        return [[py, rel("run_ablation_reset_boost.py"), "--part", "rki", *dirty],
                [py, rel("run_ablation_reset_boost.py"), "--part", "mixed", *w, *r_m, *dirty]]
    if stage == "figures":
        if a.smoke:
            # Smoke results must never overwrite the manuscript's figures and tables.
            smoke = Path(os.environ.get("DEVA_RESULTS_DIR") or ROOT / "experiment" / "results" / "smoke")
            return [[py, rel("make_figures_tables.py"),
                     "--fig-dir", str(smoke / "figures"), "--tab-dir", str(smoke / "tables")]]
        return [[py, rel("make_figures_tables.py")]]
    raise ValueError(stage)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="comma-separated subset of " + ",".join(STAGES))
    ap.add_argument("--skip", default="", help="comma-separated stages to skip")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--reps", type=int, default=None, help="override replications for e1-e3")
    ap.add_argument("--rows-dir", default=None, help="directory for resumable per-replicate JSONL rows")
    ap.add_argument("--smoke", action="store_true", help="tiny replication counts; outputs go to DEVA_RESULTS_DIR if set")
    a = ap.parse_args()
    stages = [s for s in (a.only.split(",") if a.only else STAGES) if s]
    stages = [s for s in stages if s not in set(a.skip.split(","))]
    env = dict(os.environ)
    if a.smoke and "DEVA_RESULTS_DIR" not in env:
        env["DEVA_RESULTS_DIR"] = str(ROOT / "experiment" / "results" / "smoke")
    t_all = time.perf_counter()
    for st in stages:
        for cmd in _cmd(st, a):
            t0 = time.perf_counter()
            print(f"[run_all] {st}: {' '.join(cmd[1:])}", flush=True)
            r = subprocess.run(cmd, cwd=str(ROOT), env=env)
            print(f"[run_all] {st}: exit {r.returncode} after {time.perf_counter() - t0:.0f}s", flush=True)
            if r.returncode != 0 and st != "theory":
                return r.returncode
    print(f"[run_all] done in {time.perf_counter() - t_all:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
