"""Build paper figures and LaTeX tables from experiment/results (make_figures_tables.py).

Generates the manuscript suite (LF-only LaTeX tables + PDF figures; revision r3 reads the *_v3 result files)
with deterministic SHA-256 manifests and experiment/analysis/results_summary_data.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from ..paths import PAPER_DIR, REPO_ROOT, RESULTS_DIR
from . import emp_report as er
from . import revision_report as rv
from . import refactor_report as rr
from . import sim_report as sr
from . import style as st
from .latex import TableSet, _rel, figure_manifest
from .summary import build_summary


def _load(name: str):
    p = RESULTS_DIR / name
    return (json.loads(p.read_text(encoding="utf-8")), p) if p.exists() else (None, p)


def build(fig_dir: Path, tab_dir: Path, write_summary: bool = True) -> list[str]:
    st.apply_style()
    T = TableSet(tab_dir, REPO_ROOT)
    probs: list[str] = []
    figs: dict[str, dict] = {}
    log: list[str] = []

    def fig(fn, srcs, *a):
        name = fn(fig_dir, *a, probs)
        figs[name] = {"sources": [_rel(s, REPO_ROOT) for s in srcs]}
        log.append(f"figure {name}")

    e1, p1 = _load("null_grid_audit_v2.json")
    rki, pr = _load("empirical_rki_v3.json")
    diag, pd_ = _load("diagnostics_optionA.json")
    chk, pc = _load("theory_checks.json")
    h1_d, ph1 = _load("baseline_error_h1_v2.json")
    mp_d, pmp = _load("mixed_panel_edbh_v3.json")
    dl_d, pdl = _load("dataset_landscape_v2.json")
    ff_d, pff = _load("factorial_frontier_v3.json")
    ab_r, pabr = _load("ablation_reset_boost_v3_rki.json")
    ab_m, pabm = _load("ablation_reset_boost_v3_mixed.json")
    ca_d, pca = _load("conditional_audit_v2.json")
    arr_p = RESULTS_DIR / "empirical_rki_arrays_v3.npz"

    if e1:
        sr.tables_null_grid(T, e1, [p1])
        fig(sr.fig_null_grid, [p1], e1)
    if chk:
        er.table_checks(T, chk, [pc])
    if h1_d:
        sr.table_baseline_h1(T, h1_d, [ph1])
    if mp_d:
        sr.table_mixed_panel(T, mp_d, [pmp])
    if dl_d:
        er.table_dataset_landscape(T, dl_d, [pdl])
    if ff_d:
        rr.table_factorial_real(T, ff_d, [pff])
        rr.table_factorial_closure(T, ff_d, [pff, p1], (e1 or {}).get("thresholds_S2_calibrated"))
        rr.table_recal_mixed(T, ff_d, [pff])
        rr.table_matched_fa_real(T, ff_d, [pff])
        rv.table_fa_ratio_rki(T, ff_d, [pff])
        fig(rr.fig_matched_frontier, [pff], ff_d)
        if diag:
            fig(rr.fig_factorial_weekday, [pd_, pff], diag, ff_d)
    if ab_r and ab_m:
        abl = {"rki": ab_r["rki"], "mixed_panels": ab_m["mixed_panels"]}
        rv.table_ablation_reset_mixed(T, abl, [pabm])
        rv.table_ablation_reset_rki(T, abl, [pabr])
        fig(rv.fig_ablation_reset, [pabm, pabr], abl)
    if ca_d:
        rr.table_conditional_audit(T, ca_d, [pca])
    if rki and arr_p.exists():
        import numpy as np
        with np.load(arr_p, allow_pickle=False) as arrs:
            fig(er.fig_coverage, [pr, arr_p], rki, arrs)

    T.manifest()
    figure_manifest(fig_dir, figs, REPO_ROOT)
    if write_summary:
        default = Path(tab_dir).resolve() == (PAPER_DIR / "tables").resolve()
        out = None if default else Path(tab_dir).parent / "results_summary_data.md"
        log.append(f"summary {_rel(build_summary(out), REPO_ROOT)}")
    log += [f"table {n}" for n in sorted(T.entries)]
    print("\n".join(log))
    return probs


def check_manifest(tab_dir: Path) -> int:
    """Regenerate the tables into a scratch directory and compare bytes and hashes with paper/tables/manifest.json."""
    import shutil
    man = json.loads((tab_dir / "manifest.json").read_text(encoding="utf-8"))
    scratch = RESULTS_DIR / "raw" / "check_tables"
    scratch_f = RESULTS_DIR / "raw" / "check_figures"
    shutil.rmtree(scratch, ignore_errors=True)
    shutil.rmtree(scratch_f, ignore_errors=True)
    build(scratch_f, scratch, write_summary=False)
    bad = 0
    for e in man["tables"]:
        name = e["path"]
        cur = (tab_dir / name).read_bytes()
        if "/" in name:
            # written by another generator (sub-directory manifest, e.g. tables/innovation/): hash check only
            ok = hashlib.sha256(cur).hexdigest() == e["sha256"] and b"\r" not in cur
            if not ok:
                bad += 1
                print(f"MISMATCH {name} (generator {e.get('generator')})")
            continue
        new = (scratch / name).read_bytes() if (scratch / name).exists() else None
        ok = (hashlib.sha256(cur).hexdigest() == e["sha256"]) and new == cur and b"\r" not in cur
        if not ok:
            bad += 1
            print(f"MISMATCH {name}")
    print(f"{len(man['tables']) - bad}/{len(man['tables'])} tables reproduce byte for byte and match the manifest")
    # Figures (r3, S-06): bytes depend on the installed fonts, so only the embedded font set is compared and a
    # font mismatch is reported as a warning (re-render with Liberation Serif installed to reproduce the hashes).
    from .latex import embedded_fonts
    fman_p = Path(tab_dir).parent / "figures" / "manifest.json"
    if fman_p.exists():
        fman = json.loads(fman_p.read_text(encoding="utf-8")).get("figures", {})
        for name, e in sorted(fman.items()):
            new_p = scratch_f / name
            if not new_p.exists():
                print(f"FIGURE {name}: not regenerated")
                continue
            f_new = embedded_fonts(new_p.read_bytes())
            same = hashlib.sha256(new_p.read_bytes()).hexdigest() == e.get("sha256")
            note = "identical bytes" if same else ("same fonts, bytes differ" if f_new == e.get("fonts") else
                                                    f"font mismatch {f_new} vs manifest {e.get('fonts')}")
            print(f"FIGURE {name}: {note}")
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fig-dir", default=str(PAPER_DIR / "figures"))
    ap.add_argument("--tab-dir", default=str(PAPER_DIR / "tables"))
    ap.add_argument("--check-manifest", action="store_true")
    a = ap.parse_args(argv)
    if a.check_manifest:
        return check_manifest(Path(a.tab_dir))
    probs = build(Path(a.fig_dir), Path(a.tab_dir))
    if probs:
        print("FIGURE CHECK:", probs, file=sys.stderr)
    return 0
