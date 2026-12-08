# Run logs of the full experiments (Option A revision, 2026-12-07)

One log per stage of `experiment/code/run_all.py` (commands in `experiment/README_code.md`). Absolute paths of the
machine that ran them are replaced by `<repo>`, `<workspace>` and `<python-lib>`. The R tracebacks at the end of
`e5_r_official.log` and `e5_r_official_part2.log` are the two failures described in the revision notes (the script was
edited while Rscript was reading it; `jsonlite` was missing when `meta.json` was written); the alarm files written
before each failure are used, and part 3 completed the stage.

| Log | Stage | Result file |
|---|---|---|
| `e1_null_grid.log` | E1 wave-free null grid, 200 replicates per cell (7 workers) | `null_grid_audit_v2.json` |
| `e1_r1clip.log` | E1 sensitivity, lower clip of r_hat_1 = 0.5 (U-06) | `null_grid_r1clip_v2.json` |
| `e2_stress.log` | E2 stress scenarios and band frontier | `stress_simulations.json` |
| `e3_s1_s9.log` | E3 scenarios S1-S9 | `simulation_s1_s9_v2.json` |
| `e4_empirical.log` | E4 RKI and influenza, then audit diagnostics (last of four runs) | `empirical_*_v2.json`, `diagnostics_optionA.json` |
| `e5_r_official*.log` | E5 CRAN surveillance (three parts: farrington and prov_d0 rows; limit54 c(0,4) and bodaDelay; bodaDelay rerun writing meta.json) | `r_official_eval_v2.json` |
