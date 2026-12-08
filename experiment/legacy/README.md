# Archived 77d7f28 experiment scripts

These scripts produced the archived result files of the first submission
(`null_grid_audit.json`, `null_grid_audit_oracle.json`, `null_grid_decomposition.json`,
`calibration_repair.json`, `mu0_repair.json`, `pi_hat_repair.json`, `extra_baselines.json`,
`simulation_s1_s9.json`, `misspec_sweep.json`, `empirical_*.json`, `theory_checks.json`).
They are kept unchanged apart from (i) removed machine-specific paths and (ii) imports, which now go through
thin compatibility shims (`deva_core.py`, `baselines.py`, `eval_metrics.py`) onto the refactored
package `experiment/code/deva/`. The legacy SB-DEVA-R configuration reproduces the archived alarm matrix
element-wise (`experiment/tests/test_legacy_regression.py`).

Run from the repository root, e.g.

```bash
python experiment/legacy/null_grid_audit.py --reps 40 --skip-oracle --out <file>
python experiment/legacy/decompose_null_grid.py
```

The revised analyses (SB-DEVA-R v2, roadmap Option A) are run through `experiment/code/run_all.py`.
`pi_hat_repair.py` is a negative result that no table uses; `repair/deva_repair.py` is the 77d7f28
switchable re-implementation used by `calibration_repair.py` and `decompose_null_grid.py`.

`make_figures_tables.py` is the first-submission figure/table script (moved here unchanged when the revision's
reporting package `experiment/code/deva/reporting/` replaced it). It reads the archived 77d7f28 result files and
writes into `paper/figures` and `paper/tables`, i.e. running it would overwrite the revision's artefacts; it is kept
for reference only.

The `command` fields of the archived `null_grid_audit.json` and `null_grid_audit_oracle.json` were recorded on the
original authors' machine with absolute Windows paths; they have been rewritten to repository-relative form (the script
named there is the first-submission version, now `experiment/legacy/null_grid_audit.py`, and must be run without `-I`
so that the shims on the script directory are importable). No other field of these files was changed.
