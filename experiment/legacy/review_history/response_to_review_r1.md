> **Archived.** This response letter belongs to an earlier review round of the SB-DEVA-R submission (primary method then: SB-DEVA-R v2). It does not describe the current manuscript (`paper/main.tex`), whose three e-value back-ends and calendar front-end are described in the repository README; it is kept only as part of the review history.

# Response to peer review

Manuscript: *Delay-aware e-values for multi-jurisdiction outbreak detection* (SB-DEVA-R)
Review: `review.md`, recommendation major revision, 4/10, confidence 4/5.
This response covers the six substantive weaknesses (W1–W6) and the presentation items
(W9). New evidence is in `experiment/results/` and summarised in `experiment/analysis/`;
the revised manuscript is `paper/paper.pdf` (28 pages).

## Summary of what changed

| Item | Reviewer position | Our position after the checks | Action in the manuscript |
|---|---|---|---|
| W1 central guarantee at low dispersion | Fails: 13%/29% at r=5/2 | **Confirmed, and worse**: 13.77%/29.90%; also 7.72% at r=10 and 7.60% at r=20 with K=50 | New wave-free grid (Table 3), oracle decomposition, scope subsection in the Introduction, explicit limitation |
| W1 remedy | Reframe or recalibrate | **Both**: a repair (`r_ΔX = r_1`) brings r=5/2 to 3.35%/5.50%, with a stated power cost | New Section 5.5 and Table 3; abstract and conclusion rewritten |
| W2 per-time, not anytime-valid | Major | **Accepted** | Guarantee scope paragraph; “not a supermartingale” stated in abstract, Introduction, §7.3 |
| W3 detection not comparable at matched error | Major | **Accepted** | Alarm- and episode-level FDP, tolerance FDP, persistence, 2024 low-count numbers in abstract/main text |
| W4 handicapped precursor, 4.1 effective clusters | Major | **Partly refuted**: the averaged-over-lags comparator detects only 12.0%, so the gap is not the family size; cluster fragility confirmed | New Tables 6 and 9, e-LOND comparator, effective-cluster and leave-one-cluster-out reporting |
| W5 “leak-free” vs method development | Moderate–major | **Partly accepted**: delay profile by split now reported; hyper-parameter disclosure added | New delay-by-split sentence; §7.4 wording |
| W6 in-house comparators | Moderate | **Addressed**: CRAN `surveillance` (`farringtonFlexible` and `surveillance::bodaDelay`) added in Section 6.6 / Table 10; standalone `bodaDelay` archived on CRAN | Primary Tables 2 and 4--7 now use “Farrington-type”/“bodaDelay-style” labels, paired with official R runs in Table 10 |
| W9 `%` escape, 4.31 vs 4.32, overclaim | Minor–moderate | **Accepted** | `(44.0\%)` fixed; all “uniquely providing” removed; numbers unified |

## W1. The central finite-sample guarantee fails under moderate overdispersion

**Confirmed.** Using the paper's own `generate_triangle` and the full `deva_core` pipeline on a
wave-free panel (K=16, T=420, 310 evaluation days, seeds 1000–1039, no injected waves):

| r_true | SB-DEVA-R per-day FWER | Reviewer (60 reps) |
|---|---:|---:|
| 20 | 4.34% (SE 0.40) | 4.60% |
| 10 | 7.72% (SE 0.56) | — |
| 5 | **13.77%** (SE 0.68) | **13.18%** |
| 2 | **29.90%** (SE 1.20) | **29.46%** |
| 20, K=50 | **7.60%** (SE 0.53) | — |

The r=20 cell reproduces S1, so the replication is faithful. The K=50 cell is an additional
finding the review did not report: at r=20 the level already fails when the panel doubles.

**Mechanism (new).** With all nuisance parameters true the same grid gives 0.37%, 1.47% and
3.13% at r=20/5/2. A single-component decomposition (6 replications per cell) separates the
channels:

| Replaced by truth | r=5 | r=2 |
|---|---:|---:|
| nothing (all estimated) | 14.84% | 29.73% |
| baseline μ₀ only | **1.40%** | **6.02%** |
| arrival fractions π only | 15.59% | 30.75% |
| dispersion r only | 10.86% | 19.46% |
| μ₀ and r | 0.91% | 2.42% |

The inflation is driven by the estimated baseline, not by the delay increments and not by the
boost arithmetic. The baseline is estimated on a 35-day local window; the ratio μ̂₀/μ₀ has a
median near 0.95 but a 5–95% span of 0.71–1.26 at r=5 (0.63–1.37 at r=2). The shipped shape
formula then raises the shape by a factor near 2.9, which thins the negative-binomial tail,
so a modest baseline underestimate is enough to push the e-value over the threshold. The
level is therefore controlled by the variance structure, and the tail thickness is the
operative lever. (An earlier internal note attributed the gap to π̂; that attribution came
from a code path that set the ambiguity band to zero at the same time and was wrong.)

**Repair (new).** Setting r_ΔX = r_1, the shared-frailty shape implied by Lemma 4.1, gives
1.36% at r=20, 3.35% at r=5 and 5.50% at r=2 (24 replications per cell). The cost is 14-day
detection falling from 0.877 to 0.848 in S2 and from 0.787 to 0.722 in S8. The independent
reference-date shape r_1·eff is worse (18.83%/39.45%), a one-step-ahead arrival band is too
conservative (0.62 S2 detection), and inflating μ inside the boost constraint does almost
nothing — consistent with the π̂ diagnosis. We report the repair as a candidate default and
state its cost; we do not claim the guarantee is restored at all nuisance configurations.

## W2. The guarantee is per reporting time and the sequential machinery does not deliver anytime validity

**Accepted.** The revised text states in the abstract, in a dedicated “What the guarantee
does and does not cover” subsection, and in §7.3 that (i) the statement is marginal over the
data at each fixed s, (ii) it concerns jurisdictions null at all earlier times, (iii) after
discounting, capping and boosting the statistic is not a supermartingale, so there is no
Ville bound, no average-run-length statement and no optional-stopping guarantee, and (iv) the
maximum over s of the per-day false-alarm rate is 15.0% at r=20 in the same 40 replications,
so 4.32% is a daily average and not a uniform level.

We also implemented e-LOND (Xu & Ramdas, 2024) on the same arrival-sum e-values. It detects
50.0% at 2.2% FDP and 0.50% FAR, against 66.0%/3.1%/2.41% for SB-DEVA-R. This is a
sensitivity–false-alarm trade-off, not dominance, and we now say so.

## W3. Detection is not comparable at matched error, and the headline FDP is deflated by alarm persistence

**Accepted.** New metrics on the stored alarms:

| Method | alarm FDP | episode FDP | FDP ±7 d pad | persistence (cells/episode) |
|---|---:|---:|---:|---:|
| SB-DEVA-R | 3.1% | 4.7% (31/665) | 1.9% | 4.4 |
| B4 relaxed | 4.8% | 6.1% (59/974) | 3.4% | 1.6 |
| B5 | 4.8% | 6.0% (52/866) | 3.3% | 1.5 |

The alarm-level denominator is about three times larger for SB-DEVA-R, so the 3.1% figure is
the more favourable of the two summaries. We now report both, and we state that relaxed
Farrington-type (76.0%, FAR 1.99%) and bodaDelay-style (80.0%, FAR 1.64%) detect more at matched FAR,
including in the abstract. The 2024 low-count year (41.2% against 58.8%/64.7%) is in the
abstract, the results and the discussion.

## W4. The significant gains are against the authors' own precursor, with few effective clusters

**Partly refuted.** We implemented the comparator the review asked for: average the W+1=10
single-day robust e-values within each state, then e-BH over K=16. On held-out RKI it detects
**12.0%** at 3.5% FDP and 0.64% FAR, essentially the same as DEVA-1d-R (10.0%). Removing the
K(W+1) multiplicity therefore does not recover the power; pooling newly arrived notifications
into a single count and accumulating over reporting time does. The attribution in §7.1 is now
supported by this comparator rather than asserted.

**Confirmed.** The nine wave clusters have sizes 16, 13, 13, 3, 1, 1, 1, 1, 1; the Kish
effective number is 4.1. We now report this, an exact cluster-label sign-flip p-value, and
leave-one-cluster-out ranges: against B4 relaxed [−0.135, −0.054], against B5
[−0.189, −0.081]. The classical deficit is not produced by a single wave.

## W5. Leak-free holds for estimators, not for method development

**Partly accepted.** The delay profile now appears by split: reference-day fractions 24.1%
(development) and 35.8% (held-out), day-seven 75.8% and 89.6%, so the held-out period reports
faster than the pooled 28.1%. The comparison is therefore not between identical reporting
regimes, and we say so. Hyper-parameter values (ρ grid, λ grid, C_max, the 0.65/0.35 shape
interpolation, the trend clip, the band clips, d_inc, window offsets) are listed in §3 with
the statement that the 0.65 weight is a working choice, not a derived quantity.

We cannot demonstrate pre-specification from a consolidated revision repository history. The text no
longer says “pre-specified” where that cannot be supported; the Holm families are described
as declared in the analysis plan (defined explicitly in Section 3.1).

## W6. Comparators are in-house reimplementations tuned unequally

**Accepted and now addressed.** The CRAN reference implementations were run on the same
panel (Section 6.6, Table 10). `surveillance::farringtonFlexible` on the 7-day provisional
counts (`prov_d7`) with weekday stratification, one reference year (`b=1`), a two-week window,
and default `limit54=(5,4)` low-count suppression detects 22.0% within 14 days at an
alarm-level FDP of 13.8% and an outside-event FAR of 1.77% at α=0.05, and 34.0% at 13.0% FDP
at α=0.10. `surveillance::bodaDelay` with its reporting-triangle interface detects 8.0% at
26.8% FDP. Both are single-series rules without a cross-state multiplicity layer, whereas the
in-house comparators use a causal 35-day local baseline tuned on development data (and only
B4 pairs exceedances with cross-state BH on the thinned provisional scale; B5 also omits
cross-state BH).

The manuscript now labels the in-house comparators “Farrington-type” and
“bodaDelay-style” consistently across abstract, text, tables and conclusion, and Limitation 6 states what the CRAN
benchmark does and does not cover. Grid-edge selections (B3/B6 h=4, B5 0.05, B4-Agg α=0.1)
are disclosed with the full grid ranges. The `bodaDelay` package itself has been archived from
CRAN (the download returns 404); the implementation used is `surveillance::bodaDelay`.

## W9. Presentation and internal consistency

- **Fixed.** `discussion.tex` line 40 had an unescaped `%`, which commented out the trailing
  clause and reversed the meaning of the sentence. It now reads `(44.0\%)`, and the compiled
  PDF contains the full “while trailing 7%-calibrated B4relaxed …” sentence. We audited all
  section sources for unescaped `%`: none remain.
- **Fixed.** “≤ 4.31% across S1–S8” now reads “≤ 4.32% across S1–S8 (4.32% in S1, ≤ 4.31% in
  S2–S8)”.
- **Removed.** “uniquely providing finite-sample panel error control”, “exact state-level FDR
  control” and “comparable sensitivity” are gone or qualified.

## What we did not do

- The repair is evaluated on the daily K=16 simulation grid only; K=50, held-out RKI COVID-19 and the weekly influenza pipeline were not re-run under the repair.
- The decomposition and the null grid use the paper's own generator for the daily
  configuration.
- The baseline error that the decomposition identifies as dominant is suppressed by the
  repair but not eliminated: `r_ΔX = r1` absorbs it through a thicker tail, and the residual
  level at r=2 is 5.5%. We do not claim the guarantee is restored at all nuisance
  configurations.
- π-hat repair was tested and does not help (smoothing and a monotone-concave constraint both
  leave the level unchanged), which is consistent with the decomposition; the negative result
  is reported in `experiment/analysis/calibration_repair.md`.

