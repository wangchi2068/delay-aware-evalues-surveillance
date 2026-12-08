# Methodological evolution and split discipline

## 1. Evolution of the method

1. **DEVA-1d (single-day e-BH).** Single-day right-truncated counts were tested across `m = K (W + 1)`
   jurisdiction-day pairs (`W = 9` daily, `4` weekly). At low counts the first rejection needs an e-value of
   `m / alpha`, which isolated provisional counts rarely reach.
2. **MS-DEVA-R (static multiscale mixture).** Window sums over several scales were averaged per jurisdiction and
   tested across `m = K` states without sequential memory.
3. **SB-DEVA-R v1 (first submission, commit 77d7f28).** Arrival sums over the last `d_inc` lags, a discounted
   Shiryaev-Roberts recursion `E_i(s) = A_i(s-1) e_i(s)` with cap 5,000, conditional boosting and e-BH over the
   `K` states; lag-only delay profile, a band calibrated on the cumulative completeness, and the interpolated shape
   `r1 (0.65 eff + 0.35)`. Archived records: `experiment/legacy/analysis/`.
4. **SB-DEVA-R v2 (this revision, roadmap Option A).** Reporting-weekday delay profile with exact conservation,
   closed-day skip-step, working law `NB(sum_d p_d mu0, r1)`, one-step ratio band, cap 500 justified by the
   finite-memory bound, and the same conditional boost and e-BH. Several constants were set in a revision plan after
   exploratory analyses that included held-out prototypes; within that candidate set, the kernel and band specification (form and quantiles) were
   fixed at Gate 0 on simulated data and the RKI development split only (`experiment/config/sbdeva_v2.json`,
   `experiment/results/gate0_stage{A,B}.json`).

## 2. Split discipline of the revision

- **Causal estimation.** At reporting time `s` every nuisance estimator reads only cells `Y[:, u, d]` with
  `u + d <= s - 1` (perturbation test in `experiment/tests/`).
- **Band calibration.** The one-step band uses development reporting days only.
- **Classical comparators.** Thresholds are selected on the development split (RKI 2021-08-14 to 2022-12-31;
  influenza 2022-03-06 to 2023-07-02) under the rules dev FDP <= 5 % and <= 7 % and applied unchanged to the held-out
  period; the matched-FAR table uses the development FAR of v2 as the budget.
- **Configuration selection.** Within the candidate set fixed by the revision plan (whose constants reflected earlier
  exploratory prototypes on all RKI data), no held-out quantity (2023-01-01 to 2024-11-30) entered Gate 0; the triangle
  was truncated at 2022-12-31 for every Gate 0 computation. Sensitivity analyses run after the held-out evaluation
  (for example the lower clip of the dispersion estimate) are reported but do not change the configuration.
- **Exploratory status.** The held-out period was examined in earlier versions of the analysis; held-out p-values
  are labelled exploratory, and a reverse-chronological split (calibration on 2023-2024, test on 2021-2022) is
  reported.

## 3. Data archive checksums (SHA-256)

| File | Bytes | SHA-256 |
|---|---|---|
| `experiment/data/COVID-19_hospitalizations.csv` | 29,735,867 | `748d7a124216959725ff760b5d195846e14827d901f70ed59c4f0304a36057b0` |
| `experiment/data/reporting_triangle-survstat-influenza.csv` | 336,314 | `20e3084b39b582641b299209d4321fdfd9490e39d93042b17841fc69993d2a7a` |
| `experiment/data/rki_states.npz` | 431,379 | `209568a6f6c12d6c7812caed6ed88c55305472d081a4957fc5caf37547789eb9` |
| `experiment/data/rki_state_age.npz` | 445,099 | `ba47d0831978088df1233d29ad0099e9c2ec7f84d8df8b1d3286bd642d5ba145` |
| `experiment/data/survstat_influenza.npz` | 26,164 | `c5a7c3423061175fb412a62a0051a62c174afaca84f87f068ea74a56f9030e41` |
