# Archive (first submission, 77d7f28): averaged-over-lags, e-LOND and online e-BH comparators

Archived record of the extra comparators added after the first review round. Command:

```bash
python experiment/legacy/extra_baselines.py
```

Data: RKI `rki_states.npz`, held-out 2023-01-01 to 2024-11-30, onsets up to 2024-10-14 (50 events), K = 16,
alpha = 0.05, the causal nuisance estimates and band of the first submission. Result file:
`experiment/results/extra_baselines.json`.

| Method | det7 | det14 | det21 | alarm FDP | FAR | episode FDP | alarms | KM (days) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SB-DEVA-R (first submission) | 0.44 | 0.660 | 0.76 | 3.1 % | 2.41 % | 4.7 % | 2908 | 9.0 |
| AVG-LAGS-R | 0.06 | 0.120 | 0.22 | 3.5 % | 0.64 % | 6.7 % | 690 | 41.0 |
| e-LOND (first-submission version) | 0.28 | 0.500 | 0.58 | 2.2 % | 0.50 % | 2.8 % | 863 | 14.0 |
| online e-BH | 0.02 | 0.140 | 0.28 | 2.2 % | 0.13 % | 2.8 % | 226 | 41.0 |

Reading recorded at the time: averaging the W + 1 single-day e-values per state removes the K(W + 1) multiplicity
but not the low-count power barrier.

Caveat found during the revision: the e-LOND implementation archived here used the non-summable sequence
`gamma_t = w0 / (t + 1)`, so its online FDR guarantee was not established. The revision re-implements e-LOND with a
summable LORD sequence (`experiment/code/deva/detectors/online.py`, `e_lond`); the archived version is kept only as
`e_lond_legacy` to reproduce this table. The revised e-LOND is far more conservative (held-out det14 0.08 at
alpha = 0.05, `experiment/results/empirical_rki_v2.json`).
