> **Archived.** This response letter belongs to an earlier review round of the SB-DEVA-R submission (primary method then: SB-DEVA-R v2). It does not describe the current manuscript (`paper/main.tex`), whose three e-value back-ends and calendar front-end are described in the repository README; it is kept only as part of the review history.

# Response to the review of "Delay-aware e-values for multi-jurisdiction outbreak detection"

We thank the reviewer for a detailed and technically careful report. The revision is a substantial redesign. The
method of the first submission is retained only as a reference configuration, **SB-DEVA-R v1**; the primary method
is **SB-DEVA-R v2**. Its candidate configurations and several constants were set in a revision plan written after
exploratory analyses of all RKI data, including prototypes evaluated on the held-out period; within that candidate set
the configuration was selected on simulated and development data only (Section 3.5, Appendix C). All numbers below come
from the result files of the revision in `experiment/results/` (file and key are given where useful); section, table
and figure numbers refer to the revised manuscript (`paper/paper.pdf`).

Summary of the main changes:

- a reporting-weekday delay profile with exact conservation and a closed-day skip-step (Section 3.2);
- the exact conditional law of the arrival sum under a reference-date Poisson-Gamma model (Lemma 4.1) and a
  variance argument for the working shape `r_{i,1}` (Remark 4.1); the heuristic 0.65/0.35 weights are removed;
- a one-step ratio ambiguity band (Section 3.3) and its validity-power frontier (Table 12, Figure 7);
- a finite-memory validity statement (Proposition 4.2) that covers jurisdictions after an earlier outbreak, with
  the cap reduced from 5,000 to 500;
- a Gate-0 (written-rule) configuration selection on simulated and development data only (Section 3.5);
- a 200-replicate null grid for every comparator including r = 1 (Tables 3, 4, 17, 18), stress scenarios S10-S14
  (Table 6), a matched-FAR comparison (Table 8), in-architecture ablations (Table 11), a reverse-chronological split
  (Table 24), block-bootstrap intervals and exact sign-flip p-values labelled exploratory (Tables 7, 21);
- new comparators: a two-stage Bayesian nowcast rule B8, the Shiryaev-Roberts e-detector, e-process e-BH, and a
  corrected e-LOND with a summable test-level sequence;
- idealised results moved to Appendix B, the contribution list rewritten, the bibliography reduced to the sources
  the argument uses (38 entries) with the four requested additions.

The revision does not resolve every concern in the direction the first submission hoped. v2 holds the simulated
level for every dispersion shape r >= 2 but not at r = 1, and on the held-out RKI period it detects fewer onsets than
the first version and than tuned classical comparators. We report these results as they are.

---

## Major comments

### M1. Miscalibration in the regime of the application; repair not adopted

**Response.** We agree. The primary method is now v2, which includes the shared shape `r_{\Delta X} = r_{i,1}` as one
of several changes and was selected at Gate 0 under a hard criterion of per-day FWER <= 5.5 % in every null cell with
r >= 2 and K in {16, 50} (<= 5 % in the main cells).

- (a) v2 is used on every panel and scenario (S1-S14, K = 50, RKI, influenza); v1 is reported next to it everywhere.
  Null grid (200 replicates per cell): v2 per-day FWER at K = 16 for r = 1/2/5/10/20 is 7.92/2.10/1.35/1.15/1.15 %,
  at K = 50 7.71/1.91/1.43/1.16/1.02 % (`null_grid_audit_v2.json` -> `cells[K*_r*]["SB-DEVA-R v2"].panel_fwer`;
  Tables 3 and 17, Figure 2). The ordering of the detection results changed: v2 detects less than v1 in every
  scenario (Table 5) and on held-out RKI (0.42 vs 0.66, Table 7).
- (b) Every comparator is run on the same wave-free grid with thresholds calibrated on S2 (Tables 3 and 17). All
  classical comparators exceed 5 % at r <= 5; the closest is B8 (6.17 % at r = 5, 4.04 % at r = 20).
- (c) The mechanism is derived in Remark 4.1 (Section 4.1): with an estimated baseline, a relative error shared by all
  lags adds `sigma^2 mu^2` to the variance; the working variance with shape `r_{i,1}` covers it if
  `sigma^2 <= (1 - kappa)/(r + kappa)`, whereas the variance-matched shape leaves no room and the interpolated v1 shape
  little. The grid now uses 200 replicates per cell and includes r = 1. The dispersion estimator's bias is reported
  (Table 18): median relative bias +21 % to +31 % for r >= 2; at r = 1, 92 % of estimates sit at the lower clip 2.
  v2 does **not** control the level at r = 1 (7.92 %); with the lower clip lowered to 0.5 it is 4.26 %
  (`null_grid_r1clip_v2.json`), reported as a sensitivity result (Section 5.4) because the configuration had already
  been fixed and evaluated.
- (d) E[e_rob] and E[T(bAe)]/A are reported by r (Table 18, Figure 2c,d): v2 0.50-0.79 and 0.15-0.55 in every cell;
  v1 up to about 10^6 and 1.30-3.63.

**Changes.** Sections 3.3-3.5, 4.1, 5.4; Tables 3, 4, 17, 18; Figure 2. Files: `null_grid_audit_v2.json`,
`null_grid_r1clip_v2.json`, `gate0_stageA.json`, `gate0_stageB.json`, `experiment/config/sbdeva_v2.json`.

### M2. The guarantee excludes the entire evaluation; a finite-memory version

**Response.** We proved the finite-memory statement (Proposition 4.2). If a jurisdiction satisfies the step-wise
validity hypotheses over its last L open reporting steps, whatever happened before, then
`E[A_i(s-1)] <= 1 + eps(L)` with `eps(L) = (C_max - 1)/|Lambda| sum_lambda lambda^L`, and the per-time FDR among such
jurisdictions is at most `alpha |H0^(L)| (1 + eps(L)) / K` under arbitrary dependence. The induction is exact and the
bound is attained when e = 1 and the state starts at the cap (check C10, `theory_checks.json` -> `C10.rows`). The cap
was reduced from 5,000 to 500, which divides eps(L) by ten (eps(60) = 0.078, eps(70) = 0.022, eps(90) = 0.0017). L
counts open reporting steps, because closed days are skipped.

As an empirical proxy, the held-out evaluation is restricted in Table 10 to state-days whose preceding L calendar
days, including the end of 2022, contain no elevated day (a non-elevated day need not satisfy (H1), so these subsets
approximate the hypotheses rather than verify them). For v2, 1,653 / 1,119 / 812 / 353 state-days qualify for
L >= 45 / 60 / 70 / 90, the mean quiet-cell FDP is 0.55 / 0.53 / 0.32 / 0.32 %, and the bounds at the smallest number
of open steps in such windows (31 / 42 / 50 / 64) are 20.8 / 8.9 / 6.4 / 5.2 % (`empirical_rki_v2.json` ->
`methods["SB-DEVA-R v2"].heldout_quiet_subsets`; `diagnostics_optionA.json` -> `finite_memory_bounds`). The quiet-cell
FAR of v2 rises from 1.81 % to 6.23 % because 22 false alarms remain while the number of quiet state-days falls, whereas
that of B7 falls from 0.79 % to 0.28 %; the proposition bounds the FDR, not the FAR. (An earlier version of this
analysis looked back over held-out labels only and missed the late-2022 waves; the counts above are corrected.)

**Changes.** Section 4.2 (Proposition 4.2, Remark 4.2), Section 6.4, Table 10, Appendix A (C10).

### M3. Working model not coherent; exact conditional predictive

**Response.** Lemma 4.1 states the reference-date Poisson-Gamma model used by the simulations, the estimators and
the nowcast comparator, and derives (a) the conditional law `NB(m_d, r + y_d)` of each lag's increment given
F_{s-1}, (b) the convolution law of the arrival sum, and (c) the marginal law and the reporting-time frailty under
which the working NB is exact. Proposition 4.2 now has explicit step-wise hypotheses (H1)-(H2), and Section 4.2 lists
the model conditions that imply them. Numerically (check C11), the conditional-mean working law with propagated shape
is within total-variation distance 0.05 of the exact law for r1 >= 5 and fails at r1 = 1 and 2 (0.142, 0.052); the
unconditional working law of v2 has median distance 0.034-0.083, above 0.05 for r1 <= 5. C11 also draws data from the
exact law (with the baseline error as a shared frailty) and evaluates the step e-values and boosts of both kernels:
for the primary kernel, which ignores the counts already reported for each reference date, the conditional mean of
the step e-value exceeds one in 40 %, 62.5 % and 89 % of the conditioning histories at r1 = 20, 10 and 5 (medians 0.81,
1.68, 8.1), and the mean of the boosted truncated statistic is 0.63, 0.83 and 1.24 (`theory_checks.json` ->
`C11.rows[*].uncond_r1_*`). Hypothesis (H1) is therefore a working assumption under the reference-date model, and the
level of v2 under that model is an empirical result of the null grid; Sections 4.2 and 7.4 and Appendix A say so.
The 0.65/0.35 weights are removed. An exact
convolution kernel was implemented but costs about 25 minutes per simulated panel and was assessed through C11 rather
than run as a detector (deviation recorded).

**Changes.** Sections 3.3, 3.5, 4.1, 4.2, 7.4; Appendix A; Table 15; files `theory_checks.json` (C11),
`experiment/code/deva/predictive.py`.

### M4. Reporting-weekday structure

**Response.** We confirmed the pattern in the distributed hub file itself (no processing step creates it). v2 models
the reporting calendar: delay probabilities are stratified by reporting weekday on a common reference-date set, which
conserves completeness exactly (Eq. 2); closed days are detected from past arrivals (Eq. 3) and skipped without
decaying the recursion state (100 Sundays and 86 Mondays in the held-out period; maximum change of the state over
closed days 0.0; no alarm on a closed day; Table 25). The band is calibrated on the one-step ratio (Eq. 7). A
Sunday/Monday closure scenario with Tuesday backlog is added (S10): v2 0.85 % per-day FWER (1.19 % on open days),
v1 63.34 % (85.89 %), B7 40.74 % on open days (Table 6). False-alarm rates by reporting weekday are reported for every
core method (Table 9, Figure 6): v2 1.49-2.04 % on Tuesday to Saturday (chi-square p = 0.962), v1 4.09 % on Tuesday.
Holiday-specific delay fractions are not modelled; no v2, v1 or B7 false alarm occurred on the 100 holiday state-days
or the 102 days after (`diagnostics_optionA.json` -> `holiday_far`).

**Changes.** Sections 3.1, 3.2, 6.3, 5.6; Tables 6, 9, 23, 25; Figure 6.

### M5. Value of delay modelling and of the e-value machinery

**Response.**
- In-architecture ablations (Table 11): `pi_hat = 1` gives held-out det14 0.38 (development 0.60); testing the
  lag-0 count of each reference date against the mean of past lag-0 counts, as B7 does, gives 0.36 (development 0.66);
  keeping the arrival sum but replacing its model-based mean by an empirical same-weekday mean gives 0.26 (development
  0.62); v2 gives 0.42 (development 0.78). The arrival sum with a model-based mean carries power on both splits; delay
  correction matters mainly on the slower development reporting.
- B7 is now described as an implicit same-lag delay adjustment (Section 3.6). In simulation it does not hold its level
  (10.71 % at r = 20, Table 3) and it has the strongest weekday artefact on RKI (Tuesday 5.02 % vs Saturday 0.37 %).
- Matched FAR (Table 8): at the development FAR of v2 as common budget, held-out det14 is 0.42 for v2 and B4, 0.40
  for B8, 0.36 for B7 and B5, 0.12 for e-LOND; false-alarm episodes per panel-year are 5.7 for v2, 6.3 for B4, 4.7 for
  B8, 7.3 for B5 and 11.0 for B7.
- Episode-level false alarms (runs of alarm days of one state, gaps of at most two days merged) are reported for every
  method (Tables 7, 8, 20): at the tuned settings v2 has 5.7 per panel-year, v1 11.5, B7 16.7, B4 21.9, B5 20.9, B8 7.3
  and e-LOND 0.5.
- Equal tuning: tuning alpha of v2 on development by the same FDP rules selects alpha = 0.15 under both caps;
  held-out det14 0.50, FDP 2.4 %, FAR 1.80 % (Table 11).
- The alpha frontier responds monotonically (held-out det14 0.32 to 0.58 and FAR 0.40 to 1.93 % for alpha 0.005 to
  0.20; Figure 5).
- e-LOND was re-implemented with a summable sequence; it detects 8 % of held-out onsets at FAR 0.03 %. The operating
  point argument is given in Section 7.2: preferring v2 means accepting about 25.6 false state-days per year on the
  RKI panel (5.7 episodes) and a per-time guarantee in exchange for about five times the detection.
- The pre-declared primary comparison (Table 7) contains v2, v1, B7, B4, B5, B8 and e-LOND with detection within 7/14/21
  days, FDP and FAR with block-bootstrap intervals, false alarms per panel-year and the Kaplan-Meier delay.

**Changes.** Sections 3.6, 6.2, 6.5, 7.1, 7.2; Tables 7, 8, 11, 20; Figures 4, 5.

### M6. E-value benefits, the impossibility result, and the 15 % maximum

**Response.** The word "evades" is removed. Section 2.2 and Remark 4.2 state that the per-time design gives up both
finite-ARL and stopping-time guarantees in exchange for a discounted recursion, and they describe the e-process route
of Dandapanthula and Ramdas. The Shiryaev-Roberts e-detector (Shin et al.) and e-process e-BH are added as
comparators; false alarms per panel-year and renewal null ARL are reported for all methods (Table 4): at r = 5 and
K = 16, v2 5.2 per year (ARL 73.8 days), v1 61.5 (7.2), SR e-detector 3.1 (119.5), e-process e-BH 0.5 (738.1),
e-LOND 0. On RKI, v2 has 25.6 false alarms per panel-year (Table 7). The statement about the 15.0 % maximum over
reporting times is removed from the manuscript; at intake we reproduced the reviewer's binomial calculation
(median maximum 15.0 %, 10-90 % range 12.5-17.5 %), and the archived note now says so
(`experiment/legacy/analysis/null_grid_audit.md`).

**Changes.** Sections 2.2, 4.2 (Remark 4.2), 5.4, 7.2; Table 4.

### M7. Fragile inference and repeated inspection of the held-out data

**Response.**
- The exact wave-cluster sign-flip p-value is reported next to the wave-cluster bootstrap p-value in the main table
  (Table 7) and in Table 21 with Holm adjustment and McNemar p. Sign-flip p = 0.19-0.25 against v1, B7, B4, B5, B8.
- All held-out p-values are labelled exploratory (Sections 3.7, 6.2, 7.4). The selection of the v2 configuration
  (kernel and band quantiles) used no held-out data, but the held-out period was examined in earlier versions and in
  the exploratory analyses behind the revision plan, which also fixed several constants (Section 3.5, Table 16).
- A reverse-chronological split is added (Table 24): band and classical thresholds calibrated on 2023-2024, evaluated
  on 2021-2022 (65 onsets); v2 det14 0.78 at FAR 2.42 %, B7 0.78 at 4.07 %, v1/B4/B5/B8 0.82-0.92 at 5.24-6.69 %.
  The 2021-2022 period was development data for v1 and for the selection of v2, so this is not untouched data.
- Development events end at the split boundary, so the tails of 14 elevated periods running into January 2023 (295
  state-days) count as non-elevated; carrying them over lowers the held-out FAR of v2 from 1.30 % to 1.21 % and that of
  B7 from 1.19 % to 0.75 % (Table 22, Section 6.6).
- The significant results against the precursor DEVA-1d are no longer part of the argument; DEVA-1d appears only
  in the supplementary tables.
- FDP and FAR intervals use a circular moving-block bootstrap over days with all states kept together (28-day blocks,
  1,000 resamples; Section 3.7, Table 7).
- Detection by onset threshold 1.3 and 1.7 is summarised in the main text (Section 6.6) with Table 22.
- Alarm lead and lag: alarms in the 7 days before onset for 12 % of onsets, on the onset day for 6 %, a third of which
  continue a previous alarm; weekday of the first alarm (Table 23); quartiles of the delay to the first alarm 9 / 16 /
  26 days for v2, 3 / 9 / 16 for B7 and 2 / 5 / 9 for B5 (Section 6.3).

**Changes.** Sections 3.7, 6.2, 6.6, 7.4; Tables 7, 21-24.

### M8. Simulation design close to the working model

**Response.** Stress scenarios S10-S14 cover the five requested features (Table 6): (i) Sunday/Monday closure with
backlog, (ii) completeness drift of +-20 %, (iii) non-outbreak trend and step, (iv) strong reference-date frailty
r = 2 with outbreaks, (v) sharp short waves (sd 3 days). v2 keeps the null FWER at 0.85-3.33 % in the null stress
scenarios; S13 shows the detection cost of strong frailty (0.30 vs 0.76 for v1). S14 gives v2 an alarm-level FDP of
32.6 %, of which 99.5 % of false alarms fall within 14 days after a labelled wave (`s14_diagnostic.json`); this is
reported as a property of e-value recursions and of the event definition (Sections 5.6, 7.3). The generator already
uses reference-date frailty, so S13 repeats S9 on independent seeds; this is stated. A frailty shared across
jurisdictions, which the request under (iv) also covers, is not simulated; Section 7.4 lists this as a limitation. The global null is now examined
at r in {1, 2, 5, 10, 20} for every comparator. The earlier dispersion-misspecification sweep with known nuisances is
not repeated; the null grid with estimated nuisances replaces it.

**Changes.** Sections 5.2, 5.6, 7.3; Table 6; file `stress_simulations.json`.

### M9. Propositions with little content for the evaluated rule

**Response.** Propositions 4.4-4.6 of the first submission are moved to Appendix B as Propositions B.1-B.3, labelled
as motivation for an idealised recursion, and removed from the contribution list. Appendix B notes that delay
dominance is an instance of the data-processing inequality for binomial thinning. Proposition 4.3 (misspecification)
is reduced to its part (1); the text after it states that the boosted factor's only model-free bound K/alpha is
vacuous and that the boosted rule is assessed numerically (checks C5, C6) and in the stress scenarios. The figure
panel that "verified" the old part (2) is removed.

**Changes.** Sections 1, 4.3, Appendix B.

### M10. Band calibrated on a different quantity

**Response.** The band is now calibrated on the pooled one-step ratio of the arrival sum to its predictive mean over
open, non-elevated development days (Eq. 7). The frontier over q_U in {0.75, ..., 0.95} is reported (Table 12,
Figure 7): simulated null FWER falls from 2.59 % to 0.57 % at r = 2 while S2 detection falls from 0.821 to 0.691 and
S8 from 0.635 to 0.406; on RKI the development detection falls from 0.785 to 0.569 and the held-out detection from
0.42 to 0.14. The selected q_U = 0.75 was chosen at Gate 0 on simulated and development data. It is the narrowest
point of the pre-registered grid, and Section 7.1 now states that the band is a calibration choice on this frontier
rather than a coverage statement (on RKI a quarter of the non-elevated development days lie above its upper edge by
construction) and that the weekly influenza predictive over-predicts by a factor of about 3.7.

**Changes.** Sections 3.3, 5.7, 6.6; Table 12; Figure 7.

### M11. Comparator construction and the reference implementations

**Response.** B5 is renamed "NB-exceedance (2x var)" in code, tables and text. A two-stage nowcast-then-detect
comparator B8 is added, using the reference-date Poisson-Gamma posterior of Hoehle and an der Heiden for the
not-yet-reported counts and propagating the nowcast variance into the exceedance test (Section 3.6). The CRAN runs now
include `farringtonFlexible` on same-day counts (`prov_d0`: det14 0.22 / 0.30 at alpha 0.01 / 0.05) and with the
minimum-count rule disabled (0.20 / 0.24) (Table 14, Section 6.8); the text states that these rows describe the
packages as configured, not their achievable performance. Archived real-time hub nowcasts were not used as a
comparator; this is listed as a limitation (Section 7.4). B8 uses the lag-only delay profile, which Section 3.6 now
states.

**Changes.** Sections 3.6, 6.8, 7.4; Tables 1, 14; file `r_official_eval_v2.json`.

### M12. Reproducibility and data vintage

**Response.**
- `requirements.txt` pins exact versions (`numpy==2.4.6`, `scipy==1.17.1`, `pandas==3.1.1`, `matplotlib==3.11.2`).
- A single driver `experiment/code/run_all.py` runs every stage from the repository root with the current interpreter
  and relative paths; all analysis notes are in English and contain no machine-specific paths (first-submission notes
  are archived in `experiment/legacy/analysis/`).
- Data vintage (Section 3.1): the hub documents each row of the file as the count initially reported for a reference
  date followed by the reported changes to the previous day over the next 80 days, which can be negative; their
  cumulative sum is the count available d days later. We use it without reconstruction. Reference dates are the dates
  on which the positive test was registered. Negative increments occur in 1,490 of 896,000 held-out lag increments
  (0.166 %).
- Clipping sensitivity: keeping all per-lag revisions changes held-out det14, FDP and FAR from 0.42 / 2.0 % / 1.30 %
  to 0.42 / 2.0 % / 1.27 % (Table 11).
- `data_prep.py` now downloads from commit-pinned URLs: the archived CSVs are byte-identical to the hub files at
  hospitalization-nowcast-hub commit be7d729 (2024-12-20, the last update of the file) and RESPINOW-Hub commit d681dc2
  (2026-01-15), and fresh downloads reproduce the recorded SHA-256 values. `data_prep.py` also refuses an input file
  whose checksum differs from the archived vintage unless a newer release is requested explicitly
  (`experiment/tests/test_data_vintage.py`; data availability statement).

**Changes.** Sections 3.1, 3.8; README.md; `experiment/README_code.md`; `requirements.txt`.

---

## Minor comments

1. **Definitions.** Table 2 defines every error measure with its unit and states which one the theory bounds.
2. **Numerical density; precursor.** The abstract is 247 words including keywords, opens with "naive single-day
   e-value baselines", contains one result sentence, and no longer refers to DEVA-1d. Repeated numbers were removed
   from the introduction, discussion and conclusion.
3. **Prop. 4.2 formulation.** Proposition 4.2 is stated conditionally on step-wise validity (H1)-(H2); the model
   conditions that imply them follow it. The MS-DEVA-R remark now states that its validity rests on the marginal law
   and the disjoint baseline window, not on conditioning (Section 4.2).
4. **"Exact" boosting.** Section 3.4 says "numerically exact to within a relative tolerance of 10^-8". An
   independent dense-grid re-evaluation of the constraint (401 band points, summation to the 1 - 1e-14 quantile)
   gives a largest relative constraint value of -1.5e-5 over 1,000 boosted cells of the final RKI run and -2.2e-6 over
   5,000 cells from five replicates of each null-grid cell (`boost_dense_check.json`,
   `experiment/code/diagnose_boost_dense.py`); Table 25 reports the bisection's own value (-2.2e-7).
5. **Dispersion clip.** Shares at each bound are reported in simulation (Table 18) and on RKI (Table 25: 12.8 % /
   13.1 % of held-out state-days at the lower / upper clip); the effect of the lower clip on FWER is quantified
   (Section 5.4).
6. **Repair language.** "Restores the level" no longer appears; levels are reported as numbers with replicate counts.
7. **K = 50.** A short paragraph in Section 5.4 explains the K = 50 behaviour with the diagnostic Tables 17 and 18.
8. **Multi-scale claim.** The claim about union rules inflating the FDR by |W| is removed.
9. **Influenza cells.** The false-alarm cells are listed (Table 26): all eight v2 cells are also v1 cells. The text
   states that the panel is a weak test of delay handling, that the band sits at its clips (Section 6.7) and that with
   41 onsets the differences among v2, B4 and B5 are within sampling error (standard error about 0.08).
10. **Comparator labels.** The core comparators are pre-declared (Section 3.6, Table 1); the remaining procedures
    are in the supplementary Tables 19 and 20.
11. **Related work.** Lee and Ren, Fithian and Lei, Zrnic et al. and Hoehle and an der Heiden are added and used
    (Sections 2.1, 2.2, 2.4, 4.1); the off-topic citations on conformal, prediction-powered and selective inference
    are removed; the "come closest" sentence is replaced by the e-detector precedent (Section 2.2).
12. **Bootstrap intervals.** Replaced by the block bootstrap over days (Section 3.7).
13. **Early-detection time.** Distribution of the weekday of the first alarm, lead/continuation shares (Table 23) and
    quartiles of the delay to the first alarm (Section 6.3).
14. **Authorship and declarations.** The Declarations now contain placeholders for author contributions (CRediT) and
    for the use of artificial intelligence tools, to be completed by the authors under the publisher's policy. The
    author block is unchanged and must be completed by the authors.
15. **Computing statement.** The hardware description is removed; Section 3.8 gives the time of one RKI run on a
    single thread (8.5 s).
16. **Figures.** Captions state what each figure shows and no longer restate numbers.

---

## Questions

1. **Why was the shipped configuration primary?** It no longer is. The real-panel results of v2 are in Tables 7-11
   and 13, including FAR by weekday (Table 9).
2. **Sunday/Monday pattern.** It is present in the distributed hub file (96 % of held-out Sundays without any new
   notification) and reflects the publication calendar from 2023. With reports on five of seven days, completeness is
   defined per reference weekday on a common reference-date set (Eq. 2), and closed days are skipped (Eq. 3).
3. **What does Proposition 4.2 say about the RKI cells?** It applies to state-days whose step e-values were valid over
   the last L open reporting steps. Table 10 evaluates the state-days without an elevated day in the preceding L
   calendar days as an empirical proxy (1,653 to 353 state-days for L = 45 to 90) and gives the bound for each L.
   eps(L) is explicit.
4. **Joint model for the NB law.** Lemma 4.1(c): a reporting-time frailty shared by all lags gives the NB law
   exactly; the reference-date model gives the convolution of Lemma 4.1(b). C11 compares them numerically: median
   total-variation distance to the exact law 0.034-0.083 for the working law of v2 and 0.16-0.29 for the interpolated
   v1 shape (Section 4.1). Remark 4.1 compares the variance of the working law with that of independent reference dates
   and with the interpolated v1 shape.
5. **B7 and pi = 1.** B7 is described as an implicit same-lag delay adjustment. SB-DEVA-R v2 with pi_hat = 1 detects
   0.38 within 14 days on held-out RKI (0.60 on development); with B7's lag-0 count and local lag-0 mean inside the
   architecture 0.36 (0.66); with an empirical same-weekday mean of the arrival sum 0.26 (0.62) (Table 11).
6. **False alarms per year and ARL; v2 vs e-LOND.** Table 4 (simulation) and Table 7 (RKI). Section 7.2 states what
   a user accepts by preferring v2: about one false state-day every two weeks on a 16-state panel and a per-time
   guarantee, for about five times the detection of e-LOND (3.5 times at a matched budget).
7. **Hyperparameters.** Appendix C (Table 16) lists every constant, its origin and the analysis that varies it.
   Constants inherited from v1 have no documented selection history and are flagged as not independent of the
   held-out period. Constants new in v2 (cap, weekday window and prior, closed-day rule, band clips) were set in the
   revision plan, which followed exploratory analyses including held-out prototypes; Table 16 now says so. Only the
   kernel and the band quantiles were selected afterwards by a written rule on simulated and development data.

---

## Deviations from what was requested

- Hub-archived real-time nowcasts are not used as a comparator (M11); B8 implements the Bayesian nowcast route instead.
- Holiday-specific delay fractions are not modelled (M4); the holiday false-alarm rate is reported.
- The detection-delay or power statement for the evaluated rule is not proved (M9); the idealised results are
  moved to an appendix.
- The level at r = 1 is not controlled by the primary configuration (M1(c)); the remedy (lower dispersion clip) is
  reported as a sensitivity result and a recommendation.
- A frailty shared across jurisdictions is not simulated (M8(iv)); it is listed as a limitation.
- The constants new in v2 were set in a revision plan that followed exploratory analyses including the held-out period
  (M7, Q7); only the kernel and the band quantiles were selected afterwards on simulated and development data.
