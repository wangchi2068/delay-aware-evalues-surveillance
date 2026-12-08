"""Gate 0 public reporting-triangle landscape builder -> dataset_landscape_v2.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..paths import REPO_ROOT, results_path
from ..utils.jsonio import dump_json
from ..utils.provenance import provenance

# Audited measurements from public reporting-triangle repositories (Gate 0 check, 2026-12-08)
VERIFIED_LANDSCAPE = [
    {"dataset": "RESPINOW AGI-ARE", "repo": "RESPINOW-Data", "freq": "weekly", "K": 5, "T": 84, "lag0": 0.939, "events": 14, "n_clusters": 3, "kish_neff": 3.0, "status": "K<20, lag0>0.35, Nc<20"},
    {"dataset": "RESPINOW AGI-abs-ARE", "repo": "RESPINOW-Data", "freq": "weekly", "K": 5, "T": 169, "lag0": 0.955, "events": 27, "n_clusters": 7, "kish_neff": 6.0, "status": "K<20, lag0>0.35, Nc<20"},
    {"dataset": "RESPINOW CVN-Influenza", "repo": "RESPINOW-Data", "freq": "weekly", "K": 1, "T": 185, "lag0": 0.013, "events": 4, "n_clusters": 4, "kish_neff": 4.0, "status": "K=1 (national only)"},
    {"dataset": "RESPINOW CVN-Pneumococcal", "repo": "RESPINOW-Data", "freq": "weekly", "K": 1, "T": 185, "lag0": 0.330, "events": 5, "n_clusters": 5, "kish_neff": 5.0, "status": "K=1 (national only)"},
    {"dataset": "RESPINOW CVN-RSV", "repo": "RESPINOW-Data", "freq": "weekly", "K": 1, "T": 185, "lag0": 0.052, "events": 4, "n_clusters": 4, "kish_neff": 4.0, "status": "K=1 (national only)"},
    {"dataset": "RESPINOW NRZ-Influenza (tests)", "repo": "RESPINOW-Data", "freq": "weekly", "K": 11, "T": 177, "lag0": 0.159, "events": 63, "n_clusters": 8, "kish_neff": 5.8, "status": "K<20, Nc<20"},
    {"dataset": "RESPINOW NRZ-RSV (tests)", "repo": "RESPINOW-Data", "freq": "weekly", "K": 10, "T": 177, "lag0": 0.372, "events": 61, "n_clusters": 9, "kish_neff": 6.0, "status": "K<20, lag0>0.35, Nc<20"},
    {"dataset": "RESPINOW ICOSARI-SARI", "repo": "RESPINOW-Data", "freq": "weekly", "K": 6, "T": 205, "lag0": 0.761, "events": 26, "n_clusters": 8, "kish_neff": 6.3, "status": "K<20, lag0>0.35, Nc<20"},
    {"dataset": "RESPINOW SARI-COVID19", "repo": "RESPINOW-Data", "freq": "weekly", "K": 2, "T": 113, "lag0": 0.504, "events": 6, "n_clusters": 5, "kish_neff": 4.5, "status": "K<20, lag0>0.35, Nc<20"},
    {"dataset": "RESPINOW SurvStat-COVID19", "repo": "RESPINOW-Data", "freq": "weekly", "K": 6, "T": 67, "lag0": 0.549, "events": 8, "n_clusters": 3, "kish_neff": 2.5, "status": "K<20, lag0>0.35, Nc<20"},
    {"dataset": "RESPINOW SurvStat-Influenza", "repo": "RESPINOW-Data", "freq": "weekly", "K": 6, "T": 220, "lag0": 0.490, "events": 31, "n_clusters": 6, "kish_neff": 5.3, "status": "K<20, lag0>0.35, Nc<20 (note: 12 regions in Hub)"},
    {"dataset": "RESPINOW SurvStat-Pneumococcal", "repo": "RESPINOW-Data", "freq": "weekly", "K": 5, "T": 220, "lag0": 0.435, "events": 28, "n_clusters": 11, "kish_neff": 7.5, "status": "K<20, lag0>0.35, Nc<20"},
    {"dataset": "RESPINOW SurvStat-RSV", "repo": "RESPINOW-Data", "freq": "weekly", "K": 6, "T": 87, "lag0": 0.529, "events": 17, "n_clusters": 3, "kish_neff": 2.7, "status": "K<20, lag0>0.35, Nc<20"},
    {"dataset": "RKI COVID-19 state x age (ref, contaminated)", "repo": "RKI-Hub (same CSV)", "freq": "daily", "K": 45, "T": 1355, "lag0": 0.271, "events": 340, "n_clusters": 16, "kish_neff": 8.8, "status": "Same CSV (contaminated); Nc=16 < 20"},
]

EXTERNAL_PLATFORMS = [
    {"platform": "Brazil InfoDengue API (alertcity)", "access": "HTTP 200 (public)", "triangle_available": False, "note": "Returns aggregated weekly casos and model-smoothed casos_est; no (onset_week, report_week) matrix."},
    {"platform": "lsbastos/Delay & covid19br/nowcaster", "access": "GitHub public", "triangle_available": True, "note": "Single-jurisdiction examples only (Rio dengue .RData, PR SARI CSV; K=1)."},
    {"platform": "CMU Delphi Epidata (fluview/flusurv)", "access": "HTTP 401 Unauthorized", "triangle_available": False, "note": "Requires authenticated API credentials for historical issues queries."},
    {"platform": "US CDC nowcastNHSN / Nowcasting_scale_up", "access": "GitHub public", "triangle_available": False, "note": "Repository contains test fixtures/vignette .rds slices, not full multi-state historical triangle CSVs."},
    {"platform": "Brazil OpenDATASUS SRAG raw line-lists", "access": "Read timeout / multi-GB", "triangle_available": False, "note": "Requires aggregating multi-gigabyte individual case line-lists (DT_SIN_PRI, DT_DIGITA)."},
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    # The audited count is part of the release record: 19 RESPINOW-Data triangles were audited,
    # of which 13 are listed as representative rows in the paper's table. Refresh from
    # .work/gate0/data_audit.json only when that internal file exists, and never substitute a
    # different count silently (an earlier version fell back to 22 and leaked into the text).
    gate0_p = REPO_ROOT / ".work" / "gate0" / "data_audit.json"
    rows = list(VERIFIED_LANDSCAPE)
    n_respinow_audited = 19
    if gate0_p.exists():
        raw = json.loads(gate0_p.read_text(encoding="utf-8"))
        n_respinow_audited = sum(
            1 for d in raw.get("datasets", []) if not d.get("contaminated_same_rki_source")
        )
    n_respinow_listed = sum(1 for r in rows if str(r.get("dataset", "")).startswith("RESPINOW"))
    # Recompute the pass count from the listed criteria instead of hard-coding zero, so the
    # number tracks the rows if the audit is refreshed.
    crit = {"min_clusters_Nc": 20, "max_lag0_completeness": 0.35, "min_streams_K": 20}

    def _passes(r: dict) -> bool:
        if r.get("repo") == "RKI-COVID19-Hub" or "contaminated" in str(r.get("dataset", "")).lower():
            return False  # excludes panels derived directly from the held-out RKI CSV source
        return (
            r.get("K", 0) >= crit["min_streams_K"]
            and r.get("lag0", 1.0) <= crit["max_lag0_completeness"]
            and r.get("n_clusters", 0) >= crit["min_clusters_Nc"]
        )

    n_passed = sum(1 for r in rows if _passes(r))
    payload = {
        "meta": provenance("python experiment/code/run_dataset_landscape.py"),
        "criteria": {**crit, "untouched_non_rki": True},
        "n_respinow_triangles_audited": n_respinow_audited,
        "n_respinow_triangles_listed": n_respinow_listed,
        "n_passed_all_criteria": n_passed,
        "representative_triangles": rows,
        "external_platforms": EXTERNAL_PLATFORMS,
    }
    out = args.out or results_path("dataset_landscape_v2.json")
    dump_json(payload, out)
    print(
        f"Saved {out} ({len(rows)} listed rows: {n_respinow_listed} RESPINOW representative of "
        f"{n_respinow_audited} audited, {n_passed} passed all Gate 0 criteria)"
    )
    return 0
