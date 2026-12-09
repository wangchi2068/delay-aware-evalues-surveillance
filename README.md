# Calendar-aware sequential surveillance: a calendar-adjusted reporting-delay front-end for e-value and classical detectors

Code, data, results and manuscript separating a calendar-adjusted reporting-calendar delay front-end from three sequential
e-value back-ends (SR e-detector, calendar-aware restarted e-d-BH, and bounded-memory SB-DEVA-R) and five
calendar-aware classical comparators. The manuscript is `paper/paper.pdf` (36 pages including appendices and
references; source `paper/main.tex`; 29 tables, of which 24 are generated files under `paper/tables/` and 5 are
written in `paper/sections/`; 9 figures, of which 8 are generated files and one is TikZ). The response to the third
review round is `paper/response_to_review_r3.md`; earlier response letters are archived in
`experiment/legacy/review_history/`, and the archived first-submission record is in `experiment/legacy/`.
The calendar front-end is the primary contribution; the three e-value back-ends and the renewal ledger are
evaluated behind it.

## Architecture & key results

- **Unified calendar front-end.** Reporting-weekday stratified completeness on a common reference-date set
  (exact completeness conservation), a calendar-adjusted closed-day skip-step (`omega_s < 0.05`), and composite-null step e-values
  (`Lemma 4.1`, working NB over `[phi_L, phi_U]`) shared identically across classical and e-value comparators.
- **Three e-value decision arms.**
  - **Arm A (`SR e-detector`):** undiscounted, unboosted open-day recursion with threshold `2 K * ARL_0` and reset after
    an alarm (expected null alarms per stream at most `(n + Delta_i(n)) / c`, Prop. 4.8; single-cycle ARL, Prop. 4.3).
  - **Arm B (`restarted e-d-BH`):** open-day e-BH at level `beta` with reset after rejection. A renewal ledger
    (Lemma 4.4, Prop. 4.5) bounds its time-averaged per-day FDR by `beta |H0| / K` under arbitrary cross-stream
    dependence whenever a panel-averaged drift condition holds; capping e-values at `K / (beta (1 + S))` leaves every
    decision unchanged and makes the condition auditable (Prop. 4.7). `RC-e-d-BH` = Arm B at the label-free level
    `beta = alpha = 0.05`.
  - **Arm C (`SB-DEVA-R`):** discounted (`Lambda`), capped (`C_max = 500`), conditionally boosted e-BH (Prop. 4.2
    finite-memory per-time FDR under working-model `(H1)-(H2)`).

## Key empirical & audit findings (`experiment/results/`, `experiment/analysis/results_summary.md`)

1. **2xN reporting-calendar factorial (`factorial_frontier_v3.json`).** On simulated `K = 50` closure panels
   (`S10`, `r = 5`, 60 reps, target 4.00%), Calendar ON lowers classical all-day `FDR_s` 1.51-2.58-fold, yet four of
   five classical rules stay at `15.15-25.24%` (B8 `4.44%` all days, `6.23%` open days); the three e-value arms stay
   at `0.47-0.75%` (`0.66-1.05%` open days). Every procedure in a block now uses the same open-day denominator.
2. **Matched-FDR frontiers (`factorial_frontier_v3.json`).** In-sample oracle at `FDR_s <= 4%`: restarted e-d-BH
   `0.41 / 0.61 / 0.82` det14 vs SB-DEVA-R `0.23 / 0.50 / 0.80` (`r = 2 / 5 / 20`); split-half cross-fit `0.43 / 0.61 /
   0.82` vs `0.26 / 0.51 / 0.80`; paired oracle differences `+0.176 / +0.106 / +0.026` (95% CIs exclude 0).
3. **Prospectively planned evaluation of RC-e-d-BH (`innovation_rc_v1_summary.json`, 200 test replicates per cell, seed
   blocks disjoint from all earlier runs).** Time-averaged `FDR_s` `3.29 / 2.01 / 1.11%` (one-sided 95% upper bounds
   `3.51 / 2.14 / 1.21%`, bound 4%); det14 gain over SB-DEVA-R (`alpha = 0.05`) `+0.184 / +0.135 / +0.050`, over
   e-d-BH (`beta = 0.01`) `+0.102 / +0.091 / +0.057` (Holm p < 0.001). Continuously cross-fitted to 4% on a separate
   tuning block, restarted e-d-BH beats SB-DEVA-R by `+0.175 / +0.138 / +0.048`. The nominal bound is exceeded at
   `r = 1` (`8.58%` against 4%) and under AR(1) drift (`7.60% / 18.94%` at `K = 16 / 50` against 5%); at `r = 20` a
   tuned SB-DEVA-R exceeds untuned RC-e-d-BH by 0.027. At `r = 2` the mixed-panel drift audit is inconclusive, so that
   cell is empirical rather than certified.
4. **Drift-condition audit.** The uncapped drift excess specified before the audit block is not finite (infinite conditional means on
   60-73% of null stream-days); the capped excess is negative in wave-free and shared-frailty panels and positive
   (`+0.905`) under AR(1) drift, the one audited setting where the drift condition fails. The ledger inequality still
   holds there: realised `FDR_s` `8.37%` against the adjusted upper bound `beta(1 + Delta_tilde/n) = 9.52%`. The
   original K=16 audit grid has no `r = 1` cell. A separate K=50, `r = 1` AR(1) audit
   (`innovation_rc_v1k50_audit.json`, 30 replicates, seeds `865000+rep`) gives capped excess `+4.58` (SE 0.39),
   realised `FDR_s` `20.2%` (SE 1.2%) and adjusted bound `27.9%` (SE 2.0%); the inequality holds in 30/30 but is too
   loose to certify the nominal 4%. A K=50 probe on 15 independent AR(1)
   replicates (`drift_probe_k50_ar1.json`) gives capped excess `+3.60`, realised `FDR_s` `16.9%` and bound `23.0%`; the
   inequality holds in 15/15 with a paired margin of 6.0 points (SE 1.1).
5. **Reset x boost x accumulator ablation (`ablation_reset_boost_v3_{rki,mixed}.json`).** Adding reset alone to
   SB-DEVA-R keeps RKI detection at 0.42 and cuts false alarms from 25.6 to 8.3 per year; boosting is neutral at matched
   FDR; the discounted accumulator is conservative.
6. **RKI alarm burden (`table_fa_ratio_rki`).** At comparable detection SB-DEVA-R raises 5.44, 4.25 and 3.65 times the
   false alarms of restarted e-d-BH (exact conditional 95% intervals 2.65-12.61, 2.44-7.85, 2.20-6.32). On influenza,
   SB-DEVA-R (`0.05`) detects one more onset (0.51 vs 0.49) at 1.6 times the false alarms (3.2 vs 2.0 FA/yr). A
   cumulative-FDR comparator (e-LOND) is reported separately: on RKI validation data it detects `0.08` with 1 false alarm
   in 104, against `0.40` with 9 in 625 for restarted e-d-BH at `beta = 0.01`; on influenza `0.29` with 1 in 382
   against `0.44` with 4 in 464.
7. **Theorem boundaries (`null_grid_audit_v2.json`, `conditional_audit_v2.json`).** SB-DEVA-R holds `1.02-2.10%`
   FWER for `r >= 2` and fails at `r = 1`; on realised null stream-days `(H1)` fails on 7.2 / 8.0 / 14.5% and `(H2)` on
   2.9 / 5.8 / 14.8%.
8. **Public reporting-triangle audit (`dataset_landscape_v2.json`).** 0 of 19 RESPINOW-Data triangles and 5 external
   platforms satisfy `K >= 20`, `lag-0 <= 35%` and `N_c >= 20` together.
9. **Dispersion-robust classical baseline (`robust_classical_v1.json`).** Recalibrating B4/B4-Agg/B5 on mixed null
   panels at the same `r` on the non-closure frontier panels of Table 4 (5% per-day FWER, 20 test replicates)
   leaves B4/B5 at 3.4-4.1% FDR at `r=2/5` with detection 0.21-0.33 (0.47-0.49 at `r=20`), far below the e-value
   arms at 4% (0.23-0.82); B4-Agg remains at 15.9%/9.5% FDR at `r=2/5` even at the `1e-7` grid floor. The classical
   failure is therefore not only threshold transport.

10. **Additional weekly real panels (`extra_real_panels_v1.json`).** Three independent SurvStat panels
    (pneumococcal 220 weeks, COVID-19 67, RSV 87; 12 streams each) are weekly, so Calendar ON and OFF coincide
    exactly. The calendar front-end is a no-op there, as it should be; the panels are a negative control for the
    closure correction. The back-end ranking is disease-dependent: pneumococcal held-out FDP is 13-37% for every
    procedure, COVID-19 raises no false alarm, and on RSV B4 detects 0.82 at 11.3% FDP while the e-value arms
    detect 0.18-0.55 at 4.7-9.3%. The paper therefore restricts the back-end superiority claim to the closure
    panels and RKI.

## Reproducing the results

Python 3.11 with pinned dependencies in `requirements.txt` (`requirements-dev.txt` adds pytest). Figures are rendered
with Liberation Serif (Debian/Ubuntu package `fonts-liberation`); without it matplotlib falls back to another font, the
figure contents are unchanged but their bytes (and SHA-256) differ — `--check-manifest` reports this per figure.

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python experiment/code/run_all.py                     # full pipeline (experiments, then tables/figures)
python experiment/code/run_all.py --only extra,e4,r3,figures   # only the stages re-run in revision r3
python experiment/code/analyze_innovation_rc.py      # prospectively planned RC-e-d-BH analysis -> paper/tables/innovation, paper/figures/innovation
python experiment/code/make_figures_tables.py --check-manifest
python experiment/code/check_paper_refs.py            # orphan tables, unreferenced labels, unescaped % in sections
cd paper && bash compile.sh && cp main.pdf paper.pdf  # XeLaTeX + BibTeX -> paper/main.pdf, then the distributed copy
```

The revision-r3 drivers (`run_factorial_frontier.py`, `run_mixed_panel_edbh.py`, `run_empirical.py`,
`run_ablation_reset_boost.py`) refuse to run from an uncommitted code tree (pass `--allow-dirty` for exploratory runs)
and write `*_v3` files next to the earlier `*_v2` files. The r3/r4 result files written by these drivers have a `meta`
block with the full commit SHA, `git describe --dirty`, whether the code tree was dirty, a SHA-256 manifest of
`experiment/code` and `experiment/config`, the exact command line, and the seed formula; the code identity is captured
when the process starts. The older `_v2` and diagnostic files predate this convention and have partial or no meta, as
listed in `experiment/README_code.md`. The E1 null grid uses seeds `1000 + rep`; E3 uses `1000*(idx+1) + rep`;
classical thresholds are calibrated on `90000+` replicates. `git describe --dirty` may carry a `-dirty` suffix from
tracked paper or result files; `git_dirty` and `git_dirty_paths` are scoped to `experiment/code` and
`experiment/config`, so they identify the code state that produced the numbers. Per-replicate rows are appended to
`experiment/results/raw/*.jsonl` as each replicate finishes, so interrupted runs resume where they stopped.

| Stage | Script | Output in `experiment/results/` |
|---|---|---|
| E0 theory checks | `theory_checks.py` | `theory_checks.json` |
| E1 null grid | `null_grid_audit.py` | `null_grid_audit_v2.json`, `null_grid_r1clip_v2.json` |
| E2/E3 stress & sims | `stress_simulations.py`, `run_simulation.py` | `stress_simulations.json`, `simulation_s1_s9_v2.json` |
| E4 RKI & influenza | `run_empirical.py`, `audit_diagnostics.py` | `empirical_*_v3.json` (r3), `diagnostics_optionA.json` |
| 2xN factorial & frontiers | `run_factorial_frontier.py`, `run_mixed_panel_edbh.py` | `factorial_frontier_v3.json`, `mixed_panel_edbh_v3.json` (r3) |
| Reset x boost/discount ablation | `run_ablation_reset_boost.py --part rki` / `--part mixed` | `ablation_reset_boost_v3_rki.json`, `ablation_reset_boost_v3_mixed.json` (r3) |
| Conditional & drift audits | `run_conditional_audit.py`, `run_baseline_error_h1.py` | `conditional_audit_v2.json`, `baseline_error_h1_v2.json` |
| Dataset landscape | `run_dataset_landscape.py` | `dataset_landscape_v2.json` |
| Prospectively planned RC-e-d-BH evaluation | `run_innovation_rc.py --stage {real,tune,audit,test,secondary}` | `innovation_rc_v1_{real,tune,audit,test,secondary}.json` |
| Innovation analysis (6 tables, 3 figures) | `analyze_innovation_rc.py` | `innovation_rc_v1_summary.json`, `paper/tables/innovation/`, `paper/figures/innovation/` |
| K=50 AR(1) drift probe | `run_drift_probe.py` | `drift_probe_k50_ar1.json` |
| Figures & tables (18 generated table files, 5 figures) | `make_figures_tables.py` | `paper/figures/`, `paper/tables/` (SHA-256 manifests) |

`paper/tables/` holds 18 table files generated by `make_figures_tables.py` and 6 in `paper/tables/innovation/`
generated by `analyze_innovation_rc.py`; `paper/tables/manifest.json` lists all 24 with SHA-256 hashes, and all 24 are
`\input` by the manuscript. The manuscript additionally contains 5 hand-written tables in `paper/sections/` (method,
discussion and appendix), 29 tables in total. `check_paper_refs.py --strict` reports 0 orphan tables, 0 unreferenced
labels, 0 unescaped `%` and 0 Markdown backticks for the current manuscript.

**Seeds.** The K = 50 mixed-panel experiments share one main-comparison block (`experiment/code/deva/experiments/seeds.py`):
K0/K = 0.80 cells use `62000 + 1000*ci + rep` (ci = 0 S10 closure, 1 r = 2, 2 r = 5, 3 r = 20), the K0/K = 0.50/0.95 cells
of the nine-cell table use `66000 + 500*j + rep`, and wave-carrying streams use `seed + 500000`. The matched-FDR frontier,
the recalibration tables, the nine-cell table and the ablation are therefore computed on identical panels.

**Run time** (wall clock of the revision-r3 re-runs on an 8-core Linux container):

| Run | Processes | Wall clock |
|---|---|---|
| `run_factorial_frontier.py --reps 60 --workers 6` (RKI + influenza panels, four K = 50 cells x 60 replicates) | 6 | 43.0 min |
| `run_empirical.py` (RKI + influenza) | 1 | 6.0 min |
| `run_ablation_reset_boost.py --part rki` | 1 | 2.7 min |
| `run_mixed_panel_edbh.py --reps 60` (nine cells x 60 replicates + real panels) | 2, then 8 | 137 replicates with 2 workers while the factorial run was finishing, the remaining 403 in 18.4 min with 8 |
| `run_ablation_reset_boost.py --part mixed --reps 60 --workers 8` (three cells x 60 replicates, 8 back-ends x 6 levels) | 8 | 59.5 min |
| `make_figures_tables.py` | 1 | 8 s |
| `python -m pytest -q` (80 tests) | 1 | 33 s |
| `run_drift_probe.py --reps 15` (K=50 AR(1) audit probe) | 1 | 6.2 min |

**Provenance and commit history.** The repository is an orphan root (`1e99d9b`) plus a post-release commit sequence on
`main`; the pre-squash development commits are not reachable, and the commit SHAs recorded inside the result files are
therefore not checkoutable here. They identify the development-tree states at which each stage ran, and the code
identity that can actually be verified is the `script_sha256` manifest written into every `meta` or `provenance`
block. The original protocol document itself is not part of this release; `innovation_rc_v1_summary.json` records its
SHA-256 (`d7938391...632596`), and the hypotheses, seed blocks and decision rule it fixed are those implemented in
`run_innovation_rc.py`. A reconstruction of those elements is provided in
`paper/supplement/innovation_prereg_reconstruction.md`; it is explicitly not the original document. We therefore
describe the evaluation as prospectively planned on a disjoint seed block, not as a verifiable pre-registration. The
`analysis_script_sha256` in that summary refers to the script at the time the summary was written; the released script differs in the layout of the drift-audit table, in the preservation of the
protocol hash when the protocol file is absent, and in the task label, and re-running it reproduces the other five
innovation tables byte for byte.

- The `_v2` files record the pre-squash states `50b3632`, `97af583`, `d0ec809`, `8277c44`, `db89ba5`. Their real-panel
  parts were re-run at the prior release and reproduced value for value (factorial frontier: 12,008 numeric leaves;
  mixed-panel real panels; empirical RKI/influenza except run time).
- The `_v3` and innovation files record `d71e889` (tuning), `cd4aa65` (test), `081d8cb`/`ad32ecb` (secondary and
  audit) and `450c426` (analysis). An independent reproducibility audit compared the 86 scripts in
  `experiment/code` against this release after LF normalisation: 80 match exactly, and the six differences are
  confined to the reporting/orchestration layer, so the computational path that produced the tables matches `1e99d9b`.
  The r3 files replace the `_v2` files for every quantity whose computation changed (open-day denominators, shared
  seeds, quiet windows on weekly data, e-LOND on open days, uncertainty intervals).

The package layout is described in `experiment/README_code.md`. Data provenance and SHA-256 checksums are in
`experiment/data/data_provenance.md`. Result files without the `_v2`/`_v3` suffix and the scripts in `experiment/legacy/`
are the archived record of the first submission; `experiment/legacy/review_history/` keeps the earlier response letters.
