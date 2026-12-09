# Data provenance — RKI COVID-19 hospitalisations & RESPINOW SurvStat panels

Both public reporting triangles are stored locally in `experiment/data/` and reconstructed deterministically by `experiment/code/data_prep.py` with zero held-out or boundary leakage.

## Panel 1: RKI/KIT COVID-19 hospitalisations (daily)

| Item | Value |
|---|---|
| Source | KITmetricslab / RKI COVID-19 hospitalisation nowcast hub |
| URL | https://raw.githubusercontent.com/KITmetricslab/hospitalization-nowcast-hub/be7d729bb8effbc9e572b5c369a4dd5853482c73/data-truth/COVID-19/COVID-19_hospitalizations.csv (hub commit of 2024-12-20, the last update of the file) |
| Local CSV | `experiment/data/COVID-19_hospitalizations.csv` (28.4 MB) |
| Derived arrays | `experiment/data/rki_states.npz` `(16, 1355, 81)`, `experiment/data/rki_state_age.npz` `(20, 1355, 81)` (age strata filtered strictly on counts observed by 2022-12-31) |
| Splits | Development: 2021-04-06 to 2022-12-31 (evaluated from 2021-08-14, 65 events); Held-out: 2023-01-01 to 2024-11-30 (onsets `<= 2024-10-14`, 50 events, leaving 20 days tail maturity inside CSV) |
| Delay profile | Pooled fraction visible over all dates (incl. right-censored tail): 0.281 ($d=0$), 0.494 ($d=1$), 0.653 ($d=3$), 0.800 ($d=7$), 0.891 ($d=14$); over fully matured reference dates ($s \le T-81$): 28.2\%, 49.8\%, 66.2\%, 81.4\%, 90.9\% |

## Panel 2: RESPINOW-Hub SurvStat Influenza (weekly)

| Item | Value |
|---|---|
| Source | KITmetricslab / RESPINOW-Hub RKI SurvStat influenza notifications |
| URL | https://raw.githubusercontent.com/KITmetricslab/RESPINOW-Hub/d681dc2edc12d1c77d2f9048e21e6ef923879e24/data/survstat/influenza/reporting_triangle-survstat-influenza.csv (hub commit of 2026-01-15) |
| Local CSV | `experiment/data/reporting_triangle-survstat-influenza.csv` (336 KB) |
| Derived array | `experiment/data/survstat_influenza.npz` `(12, 220, 12)` (12 regional units, `age_group=00+`, true lag-0 = `value_-1w`, lag-1 = `value_0w`, lags 2..11 = `value_1w..value_10w`) |
| Splits | Development: 2022-03-01 to 2023-07-01 (weekly Sunday dates 2022-03-06 to 2023-06-25); Held-out: 2023-07-02 to 2025-12-20 (weekly Sunday dates through 2025-12-14; onsets `<= 2025-11-15`, 41 events, leaving 4 weeks tail maturity inside CSV) |
| Delay profile | Median true lag-0 / final ratio is **0.503** when weekly counts are at least 10 (50.3% completeness at report week) |

## Archive Checksums (SHA-256)

| File | Bytes | SHA-256 |
|---|---|---|
| `experiment/data/COVID-19_hospitalizations.csv` | 29,735,867 | `748d7a124216959725ff760b5d195846e14827d901f70ed59c4f0304a36057b0` |
| `experiment/data/reporting_triangle-survstat-influenza.csv` | 336,314 | `20e3084b39b582641b299209d4321fdfd9490e39d93042b17841fc69993d2a7a` |
| `experiment/data/rki_states.npz` | 431,379 | `209568a6f6c12d6c7812caed6ed88c55305472d081a4957fc5caf37547789eb9` |
| `experiment/data/rki_state_age.npz` | 445,099 | `ba47d0831978088df1233d29ad0099e9c2ec7f84d8df8b1d3286bd642d5ba145` |
| `experiment/data/survstat_influenza.npz` | 26,164 | `c5a7c3423061175fb412a62a0051a62c174afaca84f87f068ea74a56f9030e41` |

`experiment/code/data_prep.py` verifies the two CSV checksums above before use and refuses a different vintage
(for example a fresh download from the hub's main branch) unless `allow_new_vintage=True` is passed.

The archived CSVs are byte-identical to the hub files at the pinned commits (git blob hashes
`34af04eff24894ce84a63d793e4246815cbfc51f` and `6a2bde3c30dd255285eeb5a5f0d08218a5cd3532`, compared with the
GitHub contents API on 2026-12-07). The hospitalisation hub documents each row of the file as the count initially
reported for a reference date (*Meldedatum*) followed by the reported changes to the previous day for the next 80
days, which can be negative because of reporting irregularities; `data_prep.py` accumulates these changes into the
cumulative triangle.

## Panels 3--5: additional RESPINOW-Hub SurvStat notifications (weekly)

| Item | Value |
|---|---|
| Source | KITmetricslab / RESPINOW-Hub SurvStat reporting triangles |
| Hub commit | `d681dc2edc12d1c77d2f9048e21e6ef923879e24` (the influenza commit already used above) |
| Local CSVs | `experiment/data/reporting_triangle-survstat-{covid19,pneumococcal,rsv}.csv` |
| Derived arrays | `experiment/data/survstat_{covid19,pneumococcal,rsv}.npz` |
| Construction | `experiment/code/prepare_extra_panels.py`, same lag convention as influenza (`value_-1w` = true lag-0, `value_0w` = lag-1, `value_1w..value_10w` = lags 2..11) |
| Split rule | First 60% of weeks development, last four weeks reserved for reporting delay, onsets stop four weeks before the end; no held-out reference date is used for tuning |

| Panel | Shape | Dates | Development end | Held-out end | Onset end |
|---|---|---|---|---|---|
| Pneumococcal | `(12, 220, 12)` | 2021-11-07 to 2026-01-18 | 132 | 216 | 212 |
| COVID-19 | `(12, 67, 12)` | 2024-10-13 to 2026-01-18 | 40 | 63 | 59 |
| RSV | `(12, 87, 12)` | 2024-05-26 to 2026-01-18 | 52 | 83 | 79 |

### Additional archive checksums (SHA-256)

| File | SHA-256 |
|---|---|
| `experiment/data/reporting_triangle-survstat-covid19.csv` | `dceba1b72dc23643abed70c1aff23fead8622312ba6b7f529ef75424259146da` |
| `experiment/data/reporting_triangle-survstat-pneumococcal.csv` | `71ea9b1bcbe35d9a0d3f552687f3e645caeb0efc934447789557431ff4996a75` |
| `experiment/data/reporting_triangle-survstat-rsv.csv` | `d886b9a6049b3690fad5f4abc743aaed1969906a75a47508e56d2479fb016add` |
| `experiment/data/survstat_covid19.npz` | `37d46b0f34c5977c8c7d09adfae67f59caaa51adc38743b3b74bbaac1fea6df4` |
| `experiment/data/survstat_pneumococcal.npz` | `5e7aec549ae0f9a64e6df4bca121ea7ac7748abde10dd162aab388fb4ca555c9` |
| `experiment/data/survstat_rsv.npz` | `7aebb0958e7f8368702444e694059e5b585ad452f2c575acd4eed55c152d239d` |

`prepare_extra_panels.py` verifies the CSV checksums before rebuilding the arrays. The held-out metrics are in
`experiment/results/extra_real_panels_v1.json`; the appendix table is a direct transcription of that file.
