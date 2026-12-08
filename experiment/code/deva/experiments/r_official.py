"""E5: CRAN ``surveillance`` comparators (farringtonFlexible, bodaDelay, boda) on the RKI panel.

  export    write dates.csv, states.csv and prov_d0..prov_d7.csv (cumulative counts by lag, made monotone
            in the lag with a cumulative maximum, as in the first submission) into <run_dir>
  run       call Rscript run_official.R <run_dir> <run_dir>/out [sections]   (RSCRIPT env var or --rscript)
  evaluate  read <run_dir>/out/alarms_*.csv and evaluate them with the Python event definitions on the
            development and held-out splits -> experiment/results/r_official_eval_v2.json
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np

from ..evaluation.metrics import evaluate_detector
from ..paths import CODE_DIR, RESULTS_DIR, results_path
from ..utils.jsonio import dump_json, load_json
from ..utils.provenance import provenance
from .common import load_rki, rki_dev_events
from .empirical import _panel_setup, _strip


def export(run_dir: Path) -> None:
    R = load_rki()
    run_dir.mkdir(parents=True, exist_ok=True)
    Yc = np.maximum.accumulate(R["Y"][:, :, :8], axis=2)
    for d in range(8):
        np.savetxt(run_dir / f"prov_d{d}.csv", Yc[:, :, d], delimiter=",")
    (run_dir / "dates.csv").write_text("\n".join(map(str, R["dates"])) + "\n")
    (run_dir / "states.csv").write_text("\n".join(map(str, R["names"])) + "\n")


def run(run_dir: Path, rscript: str, sections: str) -> None:
    cmd = [rscript, str(CODE_DIR / "r_official" / "run_official.R"), str(run_dir), str(run_dir / "out"), sections]
    subprocess.run(cmd, check=True)


def evaluate(run_dir: Path) -> dict:
    R = load_rki()
    S = _panel_setup(R, False)
    de, he, ds, oe = R["dev_end"], R["ho_end"], R["dev_start"], R["onset_end"]
    out = {"methods": {}}
    for f in sorted((run_dir / "out").glob("alarms_*.csv")):
        if "limit54_0_0" in f.name:      # invalid in surveillance 1.27.0 (every state errors); superseded by limit54_0_4
            continue
        alm = np.loadtxt(f, delimiter=",").astype(bool)
        ev_d = evaluate_detector(alm, S["ev_dev"], S["truth_dev"], ds, de, onset_start=ds, onset_end=de, n_boot=0)
        ev_h = evaluate_detector(alm, S["ev_ho"], S["truth_ho"], de, he, onset_start=de, onset_end=oe, n_boot=0)
        out["methods"][f.stem.replace("alarms_", "")] = {"dev": _strip(ev_d), "heldout": _strip(ev_h)}
    meta_f = run_dir / "out" / "meta.json"
    if meta_f.exists():
        out["r_meta"] = load_json(meta_f)
    # Rows that are failures of the R call, not detector results, are removed from "methods" and listed here.
    excl = {}
    if "limit54_0_0" in " ".join(f.name for f in (run_dir / "out").glob("alarms_*.csv")):
        excl["farringtonFlexible_limit54_0_0"] = "surveillance 1.27.0 rejects limit54 = c(0, 0) (period must be > 0); replaced by limit54_0_4"
    bo = out.get("r_meta", {}).get("boda", {})
    if bo and int(bo.get("states_ok", 0)) == 0 and "boda_alpha_0.05" in out["methods"]:
        out["methods"].pop("boda_alpha_0.05")
        excl["boda_alpha_0.05"] = "boda() needs the INLA package, which is not installed; every state failed (r_meta.boda.errors)"
    bd = out.get("r_meta", {}).get("bodaDelay", {})
    if bd:
        out["bodaDelay_states_ok"] = int(bd.get("states_ok", 0))
    out["excluded_rows"] = excl
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["export", "run", "evaluate", "all"])
    ap.add_argument("--run-dir", default=str(RESULTS_DIR / "raw" / "r_official"))
    ap.add_argument("--rscript", default=os.environ.get("RSCRIPT", "Rscript"))
    ap.add_argument("--sections", default="farrington,controls,nomin,boda")
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir)
    if args.action in ("export", "all"):
        export(run_dir)
    if args.action in ("run", "all"):
        run(run_dir, args.rscript, args.sections)
    if args.action in ("evaluate", "all"):
        res = evaluate(run_dir)
        res["meta"] = provenance("python experiment/code/r_official.py " + args.action)
        dump_json(res, results_path("r_official_eval_v2.json"))
    return 0
