# Code layout

The analysis code is one importable package, `experiment/code/deva/`, plus thin entry scripts in
`experiment/code/`. All paths are repository-relative (`deva/paths.py`); every multi-process script
runs one BLAS thread per process (`_single_thread.py`) and persists one JSONL row per finished replicate
so that interrupted runs resume.

| Module | Content |
|---|---|
| `deva/nb.py`, `ebh.py`, `evalues.py`, `boost.py` | NB pmf; e-BH, BH, Holm, truncation map; plug-in and robust e-values; conditional boosting (18-step bisection, constraint bookkeeping, dense-grid violation check) |
| `deva/nuisance/delay.py` | lag-only completeness (77d7f28) and the reporting-weekday-stratified delay profile (roadmap 2.1) |
| `deva/nuisance/baseline.py`, `components.py` | causal baseline `mu0`, day-of-week factors, dispersions `r_{i,w}` |
| `deva/nuisance/band.py` | 77d7f28 ambiguity band and the one-step ratio band (roadmap 2.3) |
| `deva/calendar.py` | F_{s-1}-measurable closed-reporting-day detection (roadmap 2.1) |
| `deva/predictive.py` | arrival sum dX and its predictive law: legacy 0.65/0.35 shape, `uncond_r1`, `cond_prop` (reference-date Gamma-Poisson conditional law with baseline-variance propagation, roadmap 2.2), exact convolution |
| `deva/detectors/sb_deva.py` | SB-DEVA engine (Algorithm 1), legacy interface `run_sb_deva`, configurable `run_sbdeva_config` |
| `deva/detectors/ms_deva.py`, `deva_1d.py`, `online.py` | MS-DEVA, DEVA-1d, AVG-LAGS; e-LOND (summable gamma), SR e-detector, calendar-aware restarted `e-d-BH`, e-process e-BH |
| `deva/baselines/` | B1-B7 (B5 = "B5 NB-exceedance (2x var)"), B8 two-stage Bayesian nowcast-then-detect, development tuning; `calendar_wrappers` (Calendar ON/OFF p-value bundles for the classical comparators: weekday-stratified completeness + closed-day skip mask) |
| `deva/evaluation/` | events/truth, detector metrics, paired inference, block bootstrap, surveillance statistics (false alarms per year, null ARL, alarm timing, weekday rates, quiet cells); `revision_stats` (r3: exact Poisson FA/yr and rate-ratio CIs, moving-block bootstrap, early-window detection, Monte Carlo SEs, replicate-paired differences, split-half cross-fitted recalibration) |
| `deva/simulation/` | reference-date Poisson-Gamma DGP with stress options, S1-S9 and S10-S14, replicate runner |
| `deva/config.py` | `LEGACY` (77d7f28) and the v2 candidates; the locked v2 configuration is `experiment/config/sbdeva_v2.json` |
| `deva/experiments/` | drivers: `gate0`, `theory_checks` (C1-C11), `simulation_suite` (E1-E3 and the r_hat_1 clip sensitivity `E1clip`), `baseline_error_h1`, `mixed_panel_edbh`, `factorial_frontier` (2xN calendar factorial, matched-FDR frontiers, recalibration), `conditional_audit` (realised (H1)/(H2) audit, semi-synthetic nulls), `ablation_reset_boost` (r3: accumulator x boost x reset ablation), `seeds` (r3: shared main-comparison seed block), `dataset_landscape`, `empirical` (E4), `audit_diagnostics`, `r_official` (E5) |
| `deva/reporting/` | paper figures and tables from the result JSON files: `style` (Liberation Serif, >= 7 pt, text-collision QA, PDF + PNG), `latex` (LF-only tables, manifests, embedded-font bookkeeping), `sim_report` (E1-E3, mixed panels), `emp_report` (E0, E4, E5), `refactor_report` (factorial, closure, recalibration, matched alarm burden, conditional audit), `revision_report` (r3: ablation tables/figure, FA/yr ratio table), `summary` (`experiment/analysis/results_summary_data.md`, every number with file and key), `build` (orchestration, `--check-manifest`) |

Entry scripts: `run_all.py` (all stages), `gate0.py`, `theory_checks.py`, `null_grid_audit.py` (E1),
`stress_simulations.py` (E2), `run_simulation.py` (E3), `run_baseline_error_h1.py`, `run_mixed_panel_edbh.py`,
`run_dataset_landscape.py`, `run_empirical.py` (E4), `run_factorial_frontier.py`, `run_conditional_audit.py`,
`run_ablation_reset_boost.py` (r3), `check_paper_refs.py` (r3 manuscript QA), `audit_diagnostics.py`,
`r_official.py` (E5), `data_prep.py` (commit-pinned downloads with an SHA-256 check of the archived vintage),
`make_figures_tables.py`, and the diagnostics `diagnose_power_drop.py`, `diagnose_s14.py` and `diagnose_boost_dense.py`
(independent dense re-evaluation of the boost constraint -> `boost_dense_check.json`).
The archived 77d7f28 scripts are in `experiment/legacy/` (see its README); this includes the first-submission
`make_figures_tables.py`, which reads the archived 77d7f28 result files and is kept only for reference.

Result files of revision r3 (`experiment/results/`, produced from a clean committed tree; see the `meta` block of
each file): `factorial_frontier_v3.json`, `mixed_panel_edbh_v3.json`, `empirical_rki_v3.json`,
`empirical_influenza_v3.json`, `empirical_*_arrays_v3.npz`, `ablation_reset_boost_v3_rki.json`,
`ablation_reset_boost_v3_mixed.json`.  The corresponding `_v2` files are kept unchanged for comparison.

Result files of the previous revision (`experiment/results/`): `theory_checks.json` (E0), `null_grid_audit_v2.json` (E1),
`null_grid_r1clip_v2.json` (E1 r_hat_1 clip sensitivity), `baseline_error_h1_v2.json`, `mixed_panel_edbh_v2.json`,
`dataset_landscape_v2.json`, `stress_simulations.json` (E2), `simulation_s1_s9_v2.json` (E3),
`empirical_rki_v2.json`, `empirical_influenza_v2.json`, `empirical_*_arrays_v2.npz`, `diagnostics_optionA.json` (E4),
`r_official_eval_v2.json` (E5), `gate0_stage{A,B}.json` (Gate 0). The other JSON files are the archived 77d7f28 results;
no figure or table of the revision reads them (the `_v2` suffix keeps both side by side).

Tests: `python -m pytest` from the repository root (`pyproject.toml` sets the path);
`-m slow` runs the element-wise legacy regression on the RKI panel.

Environment: Python 3.11 with `requirements.txt` (exact versions); `requirements-dev.txt` adds pytest.
E5 needs R with `surveillance` 1.27.0 and `jsonlite` (set `RSCRIPT` to the Rscript executable).
