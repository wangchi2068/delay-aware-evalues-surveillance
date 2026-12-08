# Archive (first submission, 77d7f28): CRAN `surveillance` reference implementations

Archived record of the first CRAN run. The revision reruns these comparators, adds `prov_d0` and a no-minimum-count
row, and records the environment in the result file: `python experiment/code/r_official.py all` (set `RSCRIPT` to
the Rscript executable; R with `surveillance` 1.27.0 and `jsonlite`), output
`experiment/results/r_official_eval_v2.json`.

The first run exported the monotone RKI triangle to CSV (`experiment/code/r_official/prov_d<d>.csv`, `matured.csv`,
`dates.csv`, `states.csv`, generated and git-ignored), ran `experiment/code/r_official/run_official.R` and evaluated
the alarm files into `experiment/results/r_official_eval.json`. The revision's `r_official.py` performs the same
three steps from the repository root with relative paths.

## Implementation notes that affect the results

1. `bodaDelay` needs the reporting triangle in `control$reportingTriangle$n`, with as many rows as observations and
   `observed` equal to the row sums.
2. The alarm slot of `farringtonFlexible` covers only `control$range`; aligning it with the full series is required.
3. With about ten years of daily data only one reference year (`b = 1`) is feasible.
4. Weekday stratification (`noPeriods = 7`) requires the monitored range to start after day 370.
5. Run time: about 3-4 s per state for `bodaDelay`, about 85 s per alpha for `farringtonFlexible` (first run).

## Held-out RKI results of the first run (50 events, 14-day horizon)

| Method | det7 | det14 | FDP | FAR | episode FDP |
|---|---:|---:|---:|---:|---:|
| `farringtonFlexible` alpha = 0.001 | 0.020 | 0.060 | 11.8 % | 0.26 % | 13.2 % |
| `farringtonFlexible` alpha = 0.01 | 0.080 | 0.180 | 13.8 % | 0.82 % | 12.8 % |
| `farringtonFlexible` alpha = 0.05 | 0.100 | 0.220 | 13.8 % | 1.77 % | 12.5 % |
| `farringtonFlexible` alpha = 0.10 | 0.220 | 0.340 | 13.0 % | 2.62 % | 11.5 % |
| `bodaDelay` alpha = 0.05 | 0.080 | 0.080 | 26.8 % | 1.69 % | 25.7 % |

The single-series CRAN rules have no cross-state multiplicity layer and were run with seven-day provisional counts,
one reference year and the default minimum-count rule, so these rows describe the packages as configured, not their
achievable performance. The revision's rerun reproduces the four `farringtonFlexible` rows.
