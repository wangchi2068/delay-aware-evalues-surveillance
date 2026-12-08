# Archive (first submission, 77d7f28): wave-free null-grid audit and mechanism decomposition

This note records the null-grid audit of the first-submission configuration (SB-DEVA-R v1). It is kept as an
archive; the revision's null grid is produced by `experiment/code/null_grid_audit.py` (200 replicates per cell,
`experiment/results/null_grid_audit_v2.json`) and is summarised in `experiment/analysis/results_summary.md`.

Correction recorded at the time: an early version of this note attributed the inflation to differencing noise in
the estimated arrival fractions. That was wrong, because the `oracle_pi` branch of the audit replaced the fractions
and at the same time set the band to `(0, 0)`. The single-component decomposition below keeps the band calibrated on
the estimated fractions.

Commands (repository root; archived scripts under `experiment/legacy/`):

```bash
python experiment/legacy/null_grid_audit.py --reps 40 --workers 6 --skip-oracle
python experiment/legacy/null_grid_audit.py --reps 40 --oracle-reps 20 --workers 6 --skip-main \
    --only r20_K16_oracle_all,r10_K16_oracle_all,r5_K16_oracle_all,r2_K16_oracle_all \
    --out experiment/results/null_grid_audit_oracle.json
python experiment/legacy/decompose_null_grid.py
python experiment/legacy/calibration_repair.py --workers 4
python experiment/legacy/mu0_repair.py --workers 4
```

Result files: `experiment/results/null_grid_audit.json`, `null_grid_audit_oracle.json`,
`null_grid_decomposition.json`, `calibration_repair.json`, `mu0_repair.json`. The 40-replicate main grid was
rerun at intake of the revision and reproduced bit for bit.

## Main grid (40 replicates, wave-free, K = 16 unless stated)

| r | per-day FWER | SE | maximum over days | replicates above 5 % |
|---|---:|---:|---:|---:|
| 20 | 4.34 % | 0.40 | 15.0 % | 33 % |
| 10 | 7.72 % | 0.56 | 25.0 % | 78 % |
| 5 | 13.77 % | 0.68 | 32.5 % | 100 % |
| 2 | 29.90 % | 1.20 | 50.0 % | 100 % |
| 20, K = 50 | 7.60 % | 0.53 | 17.5 % | 75 % |

The maximum over days is not evidence of time heterogeneity: with a per-day rate of 4.34 % and 40 replicates,
binomial noise alone gives a median maximum over 310 days of about 15 %.

## Single-component decomposition (6 replicates, band fixed)

| replaced by its true value | r = 5 | r = 2 |
|---|---:|---:|
| nothing | 14.84 % | 29.73 % |
| baseline mu0 only | 1.40 % | 6.02 % |
| arrival fractions only | 15.59 % | 30.75 % |
| dispersion only | 10.86 % | 19.46 % |
| mu0 and dispersion | 0.91 % | 2.42 % |

The estimated baseline was the main channel; the ratio of estimated to true baseline had a median near 0.95 and a
5-95 % range of 0.71-1.26 at r = 5 (0.63-1.37 at r = 2). The interpolated shape `r1 (0.65 eff + 0.35)` thinned the
negative-binomial tail and amplified that error; with `r_dX = r1` the same seeds gave 2.85 % (r = 5) and 5.54 % (r = 2).

## Repair strategies (null 24 replicates, power 20 replicates)

| strategy | r = 20 | r = 5 | r = 2 | S2 det14 | S8 det14 |
|---|---:|---:|---:|---:|---:|
| first submission | 4.48 % | 14.35 % | 30.47 % | 0.877 | 0.787 |
| `r_dX = r1` | 1.36 % | 3.35 % | 5.50 % | 0.848 | 0.722 |
| `r_dX = r1 eff` | 5.90 % | 18.83 % | 39.45 % | 0.884 | 0.791 |
| one-step band on dX | 0.07 % | 0.89 % | 4.34 % | 0.624 | 0.488 |
| `r1 x 0.5` | 2.00 % | 6.18 % | 22.74 % | 0.868 | 0.752 |
| baseline shrinkage + floor | 5.68 % | 10.26 % | 22.48 % | 0.831 | 0.757 |

These archived findings motivated the shared-shape kernel and the one-step band of SB-DEVA-R v2; the v2
configuration itself was selected afresh at Gate 0 on new seeds.
