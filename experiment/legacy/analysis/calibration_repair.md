# Archive (first submission, 77d7f28): calibration repairs of the shape, band, baseline and boost

Archived record of the pre-declared repair strategies evaluated for the first-submission configuration. The
revision replaced this exploratory comparison by the pre-specified Gate 0 selection (`experiment/code/gate0.py`,
`experiment/results/gate0_stage{A,B}.json`).

Commands (repository root):

```bash
python experiment/legacy/calibration_repair.py --self-test
python experiment/legacy/calibration_repair.py --workers 4    # 24 null / 20 power replicates
python experiment/legacy/mu0_repair.py --workers 4            # baseline repairs
python experiment/legacy/pi_hat_repair.py --workers 3         # arrival-fraction repairs (negative result)
```

Every strategy was declared before it was run, with one configuration each; none was tuned on the FWER grid.

## Shape, band and boost (`calibration_repair.json`)

| strategy | configuration | FWER r = 20 | FWER r = 5 | FWER r = 2 | S2 det14 | S8 det14 |
|---|---|---:|---:|---:|---:|---:|
| S0_current | first submission | 4.48 % | 14.35 % | 30.47 % | 0.877 | 0.787 |
| S1_shared | `r_dX = r1` | 1.36 % | 3.35 % | 5.50 % | 0.848 | 0.722 |
| S2_indep | `r_dX = r1 eff` | 5.90 % | 18.83 % | 39.45 % | 0.884 | 0.791 |
| S3_dxband | one-step band on dX | 0.07 % | 0.89 % | 4.34 % | 0.624 | 0.488 |
| S4_r1half | `r1 x 0.5` | 2.00 % | 6.18 % | 22.74 % | 0.868 | 0.752 |
| S5_boostinfl | boost with mean x 1.15 | 4.58 % | 14.60 % | 30.81 % | 0.885 | 0.789 |
| S6_shared_r1half | S1 + S4 | 0.55 % | 0.78 % | 2.51 % | 0.780 | 0.646 |
| S7_indep_dxband | S2 + S3 | 0.11 % | 1.65 % | 7.02 % | 0.651 | 0.492 |

## Baseline repairs (`mu0_repair.json`, 20 / 16 replicates)

| strategy | r = 20 | r = 5 | r = 2 | S2 det14 | S8 det14 |
|---|---:|---:|---:|---:|---:|
| M0_raw | 5.48 % | 13.27 % | 31.68 % | 0.868 | 0.793 |
| M1_longwin | 7.06 % | 12.16 % | 25.53 % | 0.843 | 0.794 |
| M2_floor | 4.16 % | 11.00 % | 28.34 % | 0.839 | 0.766 |
| M3_both | 5.68 % | 10.26 % | 22.48 % | 0.831 | 0.757 |

Raising the null mean also raises the alternative mean, so baseline repairs lose detection without restoring the
level; the variance structure was the effective lever.

## Arrival-fraction repairs (`pi_hat_repair.json`, negative result)

Smoothing and monotone-concave constraints on the estimated fractions did not improve the FWER (r = 5: 14.8 % to
15.2 %; r = 2: 32.6 % to 33.0 %), consistent with the decomposition in `null_grid_audit.md`.

## Conclusion recorded at the time

The shared shape `r_dX = r1` was the only strategy close to the nominal level with acceptable detection, but r = 2
remained at 5.5 % and real-data dispersion estimates were lower than r = 20. The revision adopted the shared shape
inside a broader redesign (reporting calendar, one-step band, finite-memory cap) and selected the final configuration
at Gate 0.
