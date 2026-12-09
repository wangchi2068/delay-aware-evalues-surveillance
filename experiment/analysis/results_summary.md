# Results summary for the revised manuscript (SB-DEVA-R v2, roadmap Option A)

This note summarises the full experiments E0-E5 run with the configuration locked at Gate 0
(`experiment/config/sbdeva_v2.json`: V2-UncondR1 kernel, reporting-weekday delay profile, closed-day skip-step,
C_max = 500, global one-step band q = (0.25, 0.75)). It is the reference for writing the Simulation, Application and
Discussion sections. Every number is quoted from a result file in `experiment/results/`; the source is given as
`file` → `key`. The complete set of numbers, one table per result file and with the key pattern of each table, is
generated in `experiment/analysis/results_summary_data.md` by `python experiment/code/make_figures_tables.py`.
Percentages are 100 times the stored fraction. "v2" is SB-DEVA-R v2; "first submission" (code name `legacy`) is the
SB-DEVA-R configuration of commit 77d7f28. No setting was chosen or changed using the RKI held-out period
(2023-01-01 to 2024-11-30).

Figures and tables (all generated, sources in `paper/figures/manifest.json` and `paper/tables/manifest.json`):
fig_02 null grid; fig_03 S2/S8 and delay scenarios; fig_04 RKI/influenza detection and errors; fig_05 alpha and
threshold frontiers; fig_06 reporting weekday (arrivals, open-day FAR); fig_07 band frontier; fig_08 held-out alarm
rasters; fig_09 example wave (Figure 1 of the paper is the TikZ pipeline diagram). Tables: null grid (K = 16, K = 50, diagnostics, FA/yr and ARL), simulation (main and
supplementary), stress, band frontier, held-out main, matched FAR, supplementary methods, ablations, weekday, quiet
subsets, reverse split, sensitivity, timing, paired tests, influenza, influenza false-alarm cells, data diagnostics,
CRAN comparators, theory checks.

## 1. Theory checks (E0)

- 10 of 11 checks pass (`theory_checks.json` → `summary.n_pass`, `summary.n_checks`). C10 (finite-memory bound,
  Proposition 4.2) passes; with C_max = 500 the bound on E[A(s-1)] is 1 + eps(L) with eps(60) = 0.078 and
  eps(70) = 0.022 open reporting steps (`C10.rows[1..2].eps_L`).
- C11 fails: total-variation distance between the exact reference-date conditional law and the working NB exceeds
  the 0.05 tolerance at r1 = 1 (0.142) and r1 = 2 (0.052) (`C11.rows[0..1].tv_condprop_max`). This is a limitation
  for strongly overdispersed reference-date frailty and should be stated as such.

## 2. Wave-free null grid (E1, 200 replicates per cell)

Source: `null_grid_audit_v2.json` → `cells[K<K>_r<r>][<method>]`; table_null_grid(_k50), fig_02.

- v2 per-day FWER, K = 16, r = 1 / 2 / 5 / 10 / 20: 7.92 / 2.10 / 1.35 / 1.15 / 1.15 % (`panel_fwer`); K = 50:
  7.71 / 1.91 / 1.43 / 1.16 / 1.02 %. All cells with r >= 2 are below 5 %; **r = 1 is not controlled**.
- First submission on the same seeds, K = 16: 61.48 / 30.10 / 13.87 / 7.57 / 4.70 %; K = 50: 85.14 / 49.52 / 23.20
  / 12.45 / 7.22 %. Its r = 20, K = 16 value differs from the archived 4.34 % because E1 uses 200 instead of 40
  replicates (the 40-replicate archive was reproduced exactly at intake).
- Classical comparators (thresholds calibrated on S2) exceed 5 % for r <= 5 in every case; B8 Bayesian nowcast + BH
  is the closest (K = 16: 14.15 / 8.49 / 6.17 / 4.88 / 4.04 %). e-LOND never alarms under the null (0.00 % in every
  cell); the SR e-detector stays below 5 % for r >= 2 (K = 16 r = 1: 4.15 %; K = 50 r = 1: 10.03 %).
- Calibration slack of v2: mean robust step e-value 0.50-0.79 and mean E[T(bAe)]/A 0.15-0.55 across cells
  (`mean_e_step`, `mean_T_over_A`); first submission 1.1 x 10^6 and 3.1 x 10^6 at r = 1 (K = 16, 50) and 1.30-3.63 respectively. Maximum
  relative boost violation of v2 about -1e-8 in every cell (`boost_max_rel_violation`, negative = no violation).
- False alarms per panel-year and renewal null ARL, K = 16 (`fa_per_year`, `null_arl.renewal_arl`): v2 r = 5 5.2 per
  year, ARL 73.8 days; r = 20 4.4 per year, ARL 87.3 days.
- r_hat_1 (`_r1_diag`): median relative bias +21 % to +31 % for r >= 2; at r = 1, 92 % of estimates sit at the lower
  clip 2 (`share_lower_clip` 0.922, K = 16), i.e. the working shape is twice the true one.
- U-06 sensitivity (`null_grid_r1clip_v2.json`, same seeds, K = 16, lower clip 0.5): v2 FWER at r = 1 falls from
  7.92 % to 4.26 %, r = 2 from 2.10 % to 2.00 %, r = 5 unchanged at 1.35 % (`cells[K16_r<r>]["SB-DEVA-R v2"].panel_fwer`).
  The r = 1 failure is caused by the clip of r_hat_1. The locked configuration keeps the clip [2, 250]; changing it
  after the held-out evaluation would break the Gate 0 rule, so it is reported as a sensitivity result and a
  recommendation.

## 3. Simulation scenarios S1-S9 (E3, 60 replicates each)

Source: `simulation_s1_s9_v2.json` → `scenarios[<S>].methods[<method>]`; table_simulation(_supp), fig_03.

- Global null S1: per-day FWER v2 1.04 %, first submission 4.32 % (identical to the first submission's published
  value on the same seeds), B7 10.72 %; with S2-calibrated classical thresholds (S1_at_S2_cal) B4 8.20 %, B5 10.72 %,
  B8 3.91 %.
- 14-day detection (alarm-level FDP) v2 versus first submission: S2 0.85 (0.5 %) vs 0.94 (1.9 %); S4 slow reporting
  0.75 (0.4 %) vs 0.88 (1.4 %); S7 K = 50 0.84 (0.4 %) vs 0.92 (1.6 %); S8 small counts 0.63 (0.5 %) vs 0.76 (0.8 %);
  S9 strong overdispersion r = 2 0.28 (0.8 %) vs 0.75 (4.0 %) (`det_14`, `fdp`). Per-day FDR of v2 is at most
  1.8 % in S2-S9 (`per_day_fdr`; S5 1.8 %).
- v2 versus classical comparators in S2: B7 0.90 (3.5 %), B8 0.91 (2.0 %), B4 0.87 (3.2 %), B5 0.82 (5.0 %); under
  slow reporting (S4) v2 0.75 exceeds B7 0.68, B8 0.73, B4 0.59 and B5 0.50.
- Reading: v2 trades 2-13 points of simulated 14-day detection (47 points in S9) for a 1.6-5 times lower FDP and a
  controlled null FWER. Among the core classical comparators (B4, B5, B7, B8), it exceeds all four only under slow reporting (S4), where supplementary B4-Agg (0.93), B6 (0.91) and B3 (0.76) still detect more.

## 4. Stress scenarios and band frontier (E2)

Source: `stress_simulations.json`; table_stress, table_band_frontier, fig_07.

- Sunday/Monday closure with Tuesday backlog, null (S10_closure_null, r = 5): v2 FWER 0.85 % (all days), 1.19 %
  (open days), 0 alarms on closed days; first submission 63.34 % / 85.89 % with 8.03 closed-day alarms per replicate;
  B7 29.04 % / 40.74 % (`scenarios.S10_closure_null.methods[*].{panel_fwer, panel_fwer_open, alarms_on_closed_days}`).
- With outbreaks (S10_closure): v2 det14 0.761 at FDP 0.37 %; first submission 0.997 at FDP 14.45 %; B8 0.903 at
  3.03 %.
- Reporting-completeness drift ±20 % (S11a/b): v2 det14 0.842 / 0.812, FWER 1.72 / 1.30 %. Baseline trend or step
  without outbreaks (S12a/b): v2 FWER 1.11 / 3.33 %, all classical comparators 7.15-14.18 %.
- Strong frailty r = 2 with outbreaks (S13): v2 det14 0.303 (FDP 0.33 %) versus first submission 0.759, B7 0.725,
  B8 0.639.
- Sharp short waves (S14): every method detects (v2 det14 0.999), but the alarm-level FDP of v2 is 32.6 % (first
  submission 37.7 %, B8 30.5 %; B4/B5, which are calibrated per scenario to FDP <= 5 %, 4.6 %) and v2 FWER 8.45 %.
  Diagnostic (`s14_diagnostic.json`, 12 replicates, `experiment/code/diagnose_s14.py`): 99.5 % of v2 false alarms
  fall within 14 days after an elevated period (median 3 days after), i.e. alarms persist after the short labelled
  wave; they are not quiet-period errors.
- Band frontier (`band_frontier[<cell>][q0.75..q0.95]`): null FWER decreases with q_U (r = 2: 2.59 → 0.57 %; r = 5:
  1.23 → 0.43 %; r = 20: 1.05 → 0.35 %) and so does detection (S2: 0.821 → 0.691; S8: 0.635 → 0.406). The locked
  q_U = 0.75 is the most powerful point of the pre-registered grid; every point controls the simulated FWER.

## 5. RKI COVID-19 hospitalisations (E4)

Source: `empirical_rki_v2.json` unless stated; split: development 2021-08-14 to 2022-12-31 (65 onsets), held-out
2023-01-01 to 2024-11-30 (50 onsets) (`split`). Tables: heldout_main, matched_far, heldout_supp, ablations, weekday,
quiet, reverse_split, sensitivity, timing, paired, data_diagnostics; figures fig_04, fig_05, fig_06, fig_08, fig_09.

### 5.1 Main comparison (pre-declared core comparators)

`methods[<method>].{dev, heldout, heldout_block_bootstrap, heldout_fa_per_year}`:

| Method | dev det14 | dev FAR | held-out det14 | FDP [95 % block bootstrap] | FAR [95 % block bootstrap] | FA / panel-year | KM delay (d) |
|---|---|---|---|---|---|---|---|
| v2 | 0.785 | 2.07 % | 0.42 | 2.0 % [0.6, 4.4] | 1.30 % [0.38, 3.08] | 25.6 | 16 |
| first submission | 0.923 | 5.11 % | 0.66 | 3.1 % [1.0, 6.7] | 2.41 % [0.77, 5.10] | 47.5 | 9 |
| B7 provisional-ratio BH | 0.785 | 4.07 % | 0.66 | 3.3 % [0.9, 8.5] | 1.19 % [0.35, 2.65] | 23.5 | 9 |
| B4 Farrington-type (dev FDP <= 7 %) | 0.892 | 6.69 % | 0.76 | 4.8 % [1.9, 9.6] | 1.99 % [0.88, 3.95] | 39.1 | 4 |
| B5 NB-exceedance (2x var) | 0.815 | 5.80 % | 0.80 | 4.8 % [2.0, 9.4] | 1.64 % [0.81, 2.96] | 32.4 | 6 |
| B8 Bayesian nowcast + BH | 0.908 | 6.21 % | 0.62 | 3.0 % [1.0, 6.1] | 3.12 % [0.91, 7.38] | 61.6 | 11 |
| e-LOND | 0.308 | 0.21 % | 0.08 | 1.0 % [0.0, 4.9] | 0.03 % [0.00, 0.09] | 0.5 | -- |

- The first-submission row reproduces the archived held-out numbers (det14 0.66, FDP 3.13 %, FAR 2.41 %, 91 false
  alarms; `methods["SB-DEVA-R legacy"].heldout`).
- Exploratory paired tests of held-out det14 (`paired_vs_v2[<comparator>]`): exact wave-cluster sign-flip p = 0.25
  (first submission, B7, B8) and 0.19 (B4, B5) with 9 wave clusters at the legacy 21-day gap (the released tables use 28 days); wave-cluster bootstrap p 0.0079 (first
  submission), 0.0036 (B7), 0.0003 (B4), 0.0002 (B5), 0.035 (B8); Holm-adjusted 0.064, 0.036, 0.003, 0.002, 0.14
  (`p_cluster_signflip`, `p_wave_cluster`, `p_holm`). v2 detects more than e-LOND (difference +0.34, sign-flip
  p = 0.016). The held-out split has been inspected in earlier rounds; these p-values are descriptive.
- Unified matched-FAR comparison (`matched_far`; budget = development FAR of v2, 2.07 %): held-out det14 v2 0.42,
  B4 (alpha 0.001) 0.42, B8 (alpha 0.003) 0.40, B7 (alpha 0.01) 0.36, B5 (threshold 0.005) 0.36, e-LOND (alpha 0.2,
  development FAR 0.28 %) 0.12; the first submission cannot meet the budget on its alpha grid (lowest development FAR
  3.59 % at alpha 0.005; held-out det14 0.50).
- Frontiers (`frontier`, `classical_frontier`; fig_05): on the development split the v2 alpha frontier lies above
  all classical tuning curves; on the held-out split the B4, B5 and B7 curves lie above v2 at equal FAR.
- Why v2 loses more power out of sample (investigation, `power_drop_diagnostic.json`, `experiment/code/diagnose_power_drop.py`): in the first 14
  open days after held-out onsets, observed arrivals exceed the v2 prediction by a smaller factor (median 1.29 versus
  1.56 in development), r_hat_1 is lower (median 7.8 versus 14.6; 10.0 % versus 1.5 % of cells at the lower clip) and
  counts are smaller (mean 34.4 versus 42.8 per 7-lag sum). The first-submission kernel uses a 2.3-2.9 times larger
  shape, i.e. a narrower predictive law, which is also what inflates its null FWER (Section 2). Ablations restoring
  single first-submission components leave held-out det14 at 0.36-0.44 (Section 5.3). The power loss is the cost of
  the calibrated predictive law, concentrated in small, dispersed waves.

### 5.2 Reporting calendar (roadmap M4)

Source: `diagnostics_optionA.json`; table_weekday, fig_06.

- Held-out arrivals per state and reporting day: Mon 0.17, Tue 44.28, Wed 45.79, Thu 40.61, Fri 37.24, Sat 31.95,
  Sun 0.02; 96 % of held-out Sundays have no arrivals (`arrivals_by_weekday.heldout`).
- Closed days detected by the 8-week rule in the held-out period: 100 Sundays and 86 Mondays, no other weekday
  (`closed_days.heldout`); the recursion state is unchanged over every closed day (maximum change 0.0) and v2 raises no
  alarm on a closed day (`closed_days.max_abs_change_A_prev_over_closed_days`, `alarms_on_closed_days_v2`).
- Held-out FAR on open days, Tue-Sat (`weekday_open_days[<method>].by_weekday`): v2 2.04 / 1.68 / 1.49 / 2.03 /
  1.85 % (chi-square p 0.962, max/min 1.37); first submission 4.09 / 2.62 / 2.79 / 2.39 / 3.33 % (p 0.556); B7 5.02 /
  1.68 / 0.74 / 0.55 / 0.37 % (p 1.5e-9); B4 4.83 / 3.36 / 1.86 / 2.39 / 1.48 % (p 0.010).
- Weekday of the first alarm after held-out onsets (`methods[<m>].heldout_timing.first_alarm_weekday_counts`): v2
  Tue 17, Wed 12, Thu 4, Fri 6, Sat 9 (none on Sun/Mon); first submission Tue 25, Wed 8, Thu 9, Fri 2, Sat 3, Sun 1.
- Public holidays (U-01): no false alarm of v2, the first submission or B7 on a holiday (100 non-elevated cells) or on
  the day after (102 cells) (`holiday_far`).

### 5.3 In-architecture ablations (roadmap M5)

`methods["v2 (...)"]` and the dev-tuned rows; table_ablations. Held-out det14 / FDP / FAR:

- locked v2 0.42 / 2.01 % / 1.30 %;
- pi_hat = 1: 0.38 / 1.58 % / 0.95 % (development det14 0.600 versus 0.785);
- lag-0 count against the mean of past lag-0 counts (B7-type, roadmap 3.1, `methods["v2 (lag-0, same-lag mean)"]`,
  added at Gate 4): 0.36 / 2.2 % / 1.54 % (development 0.66);
- same-weekday empirical mean of the arrival sum (`methods["v2 (same-lag)"]`): 0.26 / 2.11 % / 1.32 % (development
  0.615);
- dev-tuned alpha (both FDP caps select alpha = 0.15 on development, `dev_tuned_alpha`): 0.50 / 2.40 % / 1.80 %;
- negative increments not clipped (per-lag revisions kept, 7-lag sum floored at 0): 0.42 / 1.97 % / 1.27 %;
- C_max = 5000: 0.42 / 2.15 % / 1.59 %; no closed-day skip: 0.42 / 1.95 % / 1.56 %; lag-only delay profile:
  0.44 / 2.40 % / 1.54 %; first-submission band: 0.36 / 1.76 % / 0.98 %; plug-in (no band): 0.42 / 2.25 % / 1.62 %;
  unboosted: 0.36 / 1.39 % / 0.77 %; closed-day rule on a 14-day window (secondary, D-007): 0.42 / 2.02 % / 1.30 %.
- Reading: delay correction (pi = 1) and the arrival sum with a model-based mean (lag-0 and same-weekday rows) are
  the components that carry power on development data; boosting adds about 0.06 held-out det14; negative revisions (0.166 % of held-out increments) and
  the closed-day rule window do not matter.

### 5.4 Finite-memory quiet subsets (roadmap M2)

`methods[<m>].heldout_quiet_subsets[<L>]`; table_quiet. Corrected at Gate 4: the look-back now covers elevated
periods of both splits (before, held-out labels only). v2 false alarms / quiet cells: L >= 45 30 / 1,653 (FAR
1.81 %), L >= 60 28 / 1,119 (2.50 %), L >= 70 22 / 812 (2.71 %), L >= 90 22 / 353 (6.23 %); mean quiet-cell FDP
0.55 / 0.53 / 0.32 / 0.32 %. First submission: FAR 3.27 / 3.75 / 3.20 / 7.37 %. B7: 0.79 / 0.54 / 0.37 / 0.28 %, so
the FAR does not rise with L for every method. The finite-memory bound concerns the FDR
with L counted in open reporting steps: calendar windows of 60 / 70 days contain at least 42 / 50 open steps, giving
alpha (1 + eps) = 8.9 % / 6.4 %, above the observed quiet-cell FDP (`diagnostics_optionA.json` → `finite_memory_bounds`; table_quiet, last row).

### 5.5 Robustness

- Reverse-chronological split (`reverse_split`; band and classical thresholds calibrated on 2023-2024, tested on
  2021-2022, 65 onsets): det14 v2 0.785 (FDP 1.41 %, FAR 2.42 %), first submission 0.923 (2.52 %, 5.24 %), B4 0.892
  (5.70 %, 6.69 %), B5 0.815 (6.11 %, 5.80 %), B8 0.908 (2.72 %, 6.21 %), B7 0.785 (3.59 %, 4.07 %).
- Event threshold 1.3x / 1.7x instead of 1.5x (`sensitivity`): v2 det14 0.24 / 0.62 (55 / 47 onsets), first
  submission 0.47 / 0.74, B7 0.49 / 0.77, B4 0.65 / 0.81, B5 0.65 / 0.83, B8 0.47 / 0.74.
- Alarm timing (`methods[<m>].heldout_timing`): v2 alarms in the 7 days before onset for 12 % of onsets, on the onset
  day for 6 %, continuing a previous-day alarm on the onset day for 2 % (first submission 14 % / 10 % / 4 %).
- Boost constraint: maximum relative violation of v2 on RKI -2.2e-7, i.e. no violation (`boost_violation`).
- Calibrated band of v2: [0.650, 1.037], lower edge at the clip (`band["SB-DEVA-R v2"].global`). Band frontier on RKI
  (`band_frontier`): development det14 0.785 → 0.569 and held-out 0.42 → 0.14 as q_U goes 0.75 → 0.95.

## 6. SurvStat influenza (E4, weekly)

Source: `empirical_influenza_v2.json`; table_influenza, table_flu_false_alarms. Held-out (2023-07-02 to 2025-12-14,
41 onsets): v2 det2 0.51, det4 0.63, FDP 1.25 %, FAR 1.24 %, 8 false alarms; first submission 0.51 / 0.63 /
1.53 % / 1.55 %, 10 false alarms; B5 0.54, B4 (dev FDP <= 7 %) 0.49, B7 0.44, B8 0.27, e-LOND 0.29. All 8 v2
false-alarm cells are also false-alarm cells of the first submission (`diagnostics_optionA.json` →
`influenza_false_alarm_cells`). The weekly one-step band sits at both clips [0.65, 1.02] for every q_U, so the band
frontier is flat (`band_frontier`).

## 7. CRAN surveillance comparators (E5)

Source: `r_official_eval_v2.json`; table_r_official. Held-out det14: farringtonFlexible on 7-day provisional counts
0.06 / 0.18 / 0.22 / 0.34 at alpha 0.001 / 0.01 / 0.05 / 0.10 (identical to the archived first-submission run), on
same-day counts (prov_d0) 0.22 / 0.30 at alpha 0.01 / 0.05, with the minimum-count rule switched off
(limit54 = c(0, 4)) 0.20 / 0.24; alarm-level FDP 11.8-15.5 %. bodaDelay converges in 4 of 16 states
(`bodaDelay_states_ok`) and detects 0.08; boda needs INLA and is excluded (`excluded_rows`). These single-series
implementations have no cross-state multiplicity layer.

## 8. Points the manuscript must state

1. Validity: v2 controls the per-day FWER in every simulated null cell with r >= 2 (max 2.10 %), in the closure and
   drift stress nulls, and in S1; it does not at r = 1 (7.9 %), where a lower r_hat_1 clip restores control in
   simulation (4.26 %). C11 fails at r1 in {1, 2}.
2. Power: v2 is less powerful than the first submission everywhere and, on the RKI held-out split, less powerful than
   tuned classical comparators (det14 0.42 versus 0.62-0.80); at a matched development FAR it is on par with B4 and
   B8. The development split favoured v2; the held-out split did not.
3. Reporting calendar: the Tuesday false-alarm spike is gone (open-day FAR 1.49-2.04 %, chi-square p 0.96); closed
   days carry the state unchanged.
4. S14: e-value recursions keep alarming for days after a sharp wave ends, which the event definition counts as false
   alarms.

## 9. Path 2 calibration, mixed-panel & landscape extensions

1. **Two-parameter baseline-error & conditional `(H1)` audit** (`baseline_error_h1_v2.json` → `wavefree_baseline_error`,
   `real_data_dev_bias`, `h1_audit_grid`; `table_baseline_h1_grid`):
   - Wave-free 35-day estimator $\sigma_{\mathrm{est}}$ (`r = 1, 2, 5, 10, 20`): 0.363, 0.266, 0.191, 0.159, 0.149
     (squared error $\sigma_{\mathrm{est}}^2$ strictly below Remark 4.1 bound $(1-\kappa)/(r+\kappa)$ at every $r$:
     0.132 <= 0.625 at $r=1$; 0.036 <= 0.147 at $r=5$). Frailty $1/\sqrt{r}$ (`inverse-sqrt(r) stress`) is 1.50--2.75$\times$ wider
     (note: the `inverse-sqrt(r) stress` column uses the RKI band `[0.650, 1.037]`, not C11's `[0.9, 1.1]` band).
   - Across 500 draws per cell at measured $\sigma_{\mathrm{est}}$ and prediction-time shift $\delta_{\mathrm{bias}}=1.00$:
     0/500 (0.0%, 95% CI [0.0, 0.7]%) violations at $r\in\{10,20\}$, 4/500 (0.8% [0.2, 2.0]%) at $r=5$, 18/500
     (3.6% [2.1, 5.6]%) at $r=2$, 58/500 (11.6%) at $r=1$ (vs zero-dispersion control 26/500 at $r=1$, 14/500 at $r=2$).
     Under RKI non-elevated shift $\delta_{\mathrm{bias}}=0.63$ (via `band["SB-DEVA-R v2"]["u_mean"]` giving 0.631; influenza
     is 0.273, outside the scanned grid): 0/500 at $r\ge 5$. Prediction-time shift $\delta_{\mathrm{bias}}\ge 1.15$--$1.30$
     breaks (H1) (458/500 = 91.6% at $r=20, \delta=1.30$).
2. **Mixed null/non-null panel ($K=50$, DGP-fixed $\mathcal{H}_0$, 60 replicates) & calendar-aware restarted e-d-BH**
   (`mixed_panel_edbh_v2.json` → `mixed_panel`, `real_panels_edbh`; `table_mixed_panel` lists all 9 cells including `B4-Agg`):
   - `SB-DEVA-R v2` controls $\mathrm{FDR}_s \le \alpha K_0/K$ across all nine cells: 0.45--2.10% vs target
     2.50--4.75% ($r=5$: 0.65%, 1.30%, 1.55%; $r=2$: 0.78%, 1.85%, 2.10%; $r=20$: 0.45%, 0.72%, 1.10%).
   - Restarted `e-d-BH` ($\beta=0.005, 0.01$): $\mathrm{FDR}_s$ 0.16--2.43%, EOP 0.0055--0.0270; at $r=5, K_0/K=0.80$,
     `e-d-BH (0.01)` det14 0.49 vs v2 0.45. S2-calibrated classical comparators reach 4.76--49.36% (`B4-Agg` 65.53% at $r=2$).
     Proposition 4.3 separates open-step threshold alarm count / ARL (a) from single-stopping-time e-d-BH FDP bound (b)
     (which is >1 and vacuous at the reported $K=50, |\mathcal{H}_0|=40, \mathbb{E}[N_{\mathrm{open}}]=310$ operating points).
   - Held-out RKI: `SR-e-detector` det14 0.380 (FAR 0.24%, 4.7 FA/yr, 4.7 ep/yr); measured restarted `e-d-BH` ($\beta=0.001..0.02$)
     det14 0.280--0.400 (FAR 0.16--0.32%; $\beta=0.01$ gives 0.400 at 0.24% FAR vs v2 0.420 at 1.30% FAR).
   - Held-out Influenza: `SR-e-detector` det2 0.415 (FAR 0.47%); measured restarted `e-d-BH` 2-week detection 0.366--0.463 (36.6--46.3%, FAR 0.47--0.78%).
3. **Public dataset landscape audit** (`dataset_landscape_v2.json`; `table_dataset_landscape`):
   - 19 audited `RESPINOW-Data` reporting triangles (13 representative rows shown in table) + 5 external surveillance platforms:
     0 untouched public triangles satisfy $K\ge 20$, $\text{lag-0}\le 35\%$, and $N_c\ge 20$ simultaneously.

## 10. Refactored 2xN factorial, matched-FDR frontier & conditional/drift audits

1. **`2xN` reporting-calendar factorial** (`factorial_frontier_v2.json`; `table_factorial_real`, `table_factorial_closure`):
   - `S10_closure_r5_k0_80` ($K=50$, Sun/Mon closed, 60 reps, target $\mathrm{FDR}_s\le 4.00\%$): Calendar OFF -> ON reduces classical $\mathrm{FDR}_s$ roughly by half yet classical rules stay at `15.15–25.24%` (`B8`: `4.44%`, open FWER `9.71%`), whereas all three e-value arms reach `0.47–0.75%` (`restarted e-d-BH (0.01)`: `0.47%` FDR, `0.78%` open FWER, `0.37` det14; `SB-DEVA-R`: `0.54%` / `1.46%` / `0.34`; `SR e-det.`: `0.75%` / `1.12%` / `0.38`).
   - RKI COVID-19 validation (50 onsets): Calendar ON collapses `B7` (`0.66 -> 0.24`, Tue FAR `5.02% -> 0.93%`), cuts `B4/B5/B8` FAR (`1.99->1.56%`, `1.64->1.40%`, `3.12->2.22%`), and raises `e-d-BH (0.01)` (`0.32 -> 0.40` at `4.7 FA/yr`) and `SR e-detector` (`0.32 -> 0.38` at `4.7 FA/yr`). M5 shape ablations: `v1 legacy` `0.64` -> `v1 + Cal ON` `0.50` -> `Cal ON + v1 narrow shape` `0.56` -> `SB-DEVA-R (r1)` `0.42`. Boost status counts on RKI: `bisect` `17,002`, `b_max` `198`, zero `b_one` / `tail`.
2. **Matched-FDR & per-cell recalibrated frontiers** (`factorial_frontier_v2.json`; `table_recal_mixed`, `table_matched_fa_real`, `fig_matched_frontier`):
   - Mixed $K=50$ panels ($r\in\{2,5,20\}$, $K_0/K=0.80$): at realized $\mathrm{FDR}_s\le 4.00\%$, `restarted e-d-BH` reaches `0.41 / 0.61 / 0.82` vs `0.23 / 0.50 / 0.80` (`SB-DEVA-R`) and `<= 0.25 / 0.52 / 0.79` (recalibrated Calendar-ON classical comparators).
   - RKI validation: `e-d-BH` reaches `0.40–0.56` at `4.7–10.4 FA/yr` (vs `SB-DEVA-R` needing `25.6–38.1 FA/yr` for `0.42–0.58`). Influenza: `SR e-det.` (`ARL=20w`), `e-d-BH (0.03)`, and `SB-DEVA-R (0.02..0.03)` tie at `0.49` (`1.6–2.0 FA/yr`), with `SB-DEVA-R (0.05)` reaching `0.51` at `3.2 FA/yr`.
3. **Realised conditional audit & semi-synthetic nulls** (`conditional_audit_v2.json`; `table_realised_phi`, `table_semisynthetic_nulls`):
   - Realised $\varphi_{i,s}$ exceeds $\phi_U$ on `29.3–36.5%` of null stream-days (`E[e|F] > 1` on `7.2% / 8.0% / 14.5%` at $r=2/5/20$, medians `0.556 / 0.407 / 0.294`, Sim FWER `1.43% / 1.40% / 0.91%`).
   - Shared cross-state frailty ($r=5$): `0.61–1.42%` across all three e-value arms vs `6.83–28.30%` classical. AR(1) stochastic log-drift: `4.83% / 15.23%` (`e-d-BH`) vs `6.44% / 19.83%` (`SR e-det.`), `18.09% / 33.59%` (`SB-DEVA-R`), `29.28–50.81%` (classical).
