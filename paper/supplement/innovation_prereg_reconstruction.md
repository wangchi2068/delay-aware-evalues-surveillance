# Protocol reconstruction for the RC-e-d-BH evaluation

**Status.** The original protocol file, `audit/innovation_prereg.md`, is **not** part of the public
release. Its SHA-256 is recorded in `experiment/results/innovation_rc_v1_summary.json` as
`d79383917cbf45c8df38749ef3f1da3d922a61b79b9e20353e23141e0a632596`. This document reconstructs the
hypotheses, seed blocks, calibration rule, and decision rule from the released implementation
(`experiment/code/deva/experiments/innovation_rc.py`) and the manuscript. It is **not byte-identical**
to the original and must not be cited as the original protocol; it is provided so that a reader can
audit what the code fixes. The original is not part of the release, so the evaluation is described as
prospectively planned on a disjoint seed block, not as a verifiable pre-registration.

## Design fixed before the test block

- Panels: simulated `K = 50`, `K_0/K = 0.80` (40 wave-free null streams, 10 four-wave streams),
  `T = 420`, `D = 41`, reference-date delay profile, Sunday/Monday closure with Tuesday backlog.
- Cells: `r = 2, 5, 20`; 200 test replicates per cell.
- Method under test: restarted e-d-BH at `beta = alpha = 0.05`, no tuning (RC-e-d-BH).
- Comparators: SB-DEVA-R at its locked `alpha = 0.05`; restarted e-d-BH at `beta = 0.01`;
  SR e-detector at ARL 20; the calibrated classical rules B4, B4-Agg, B5, B8.
- Estimand: time-averaged open-day per-day `FDR_s` (average FDP over open days), and 14-day onset
  detection. Open days are defined by the calendar front-end's closed-day mask, shared by all
  procedures in a cell.

## Hypotheses and decision rule

- **H-A (primary, FDR):** RC-e-d-BH has time-averaged open-day `FDR_s` at most 4% in each of the
  three cells, judged by the one-sided 95% percentile upper bound over replicates.
- **H-B (primary, detection):** RC-e-d-BH has higher 14-day detection than SB-DEVA-R at
  `alpha = 0.05` in each cell.
- **H-C (primary, detection):** RC-e-d-BH has higher 14-day detection than restarted e-d-BH at
  `beta = 0.01` in each cell.
- **Decision:** the evaluation is positive if H-A holds in all three cells and H-B is significant in
  all three cells. H-B and H-C use one-sided paired cluster-bootstrap tests (`B = 10,000`) with Holm
  adjustment over the six tests.
- **H-E (key secondary):** at a common 4% target, continuously cross-fitted restarted e-d-BH has
  higher detection than cross-fitted SB-DEVA-R; this is a secondary comparison, not part of the
  primary decision.

## Calibration fixed before the test block

The tuning block (`700000 + 1000*c + rep`) is disjoint from the test block. For each cell and
comparator, the tuning rule forms the running-max envelope of the mean open-day `FDR_s` curve over
the grid and selects the setting by log-linear interpolation at 4.00%. RC-e-d-BH is not tuned; its
level is fixed at `beta = alpha = 0.05`.

## Seed blocks

- Tuning: `700000 + 1000*c + rep`; tuning cells `r2 = 0`, `r5 = 1`, `r20 = 2`.
- Test: `800000 + 1000*c + rep`; test cells `r2 = 0`, `r5 = 1`, `r20 = 2`, plus the secondary
  cells at `K_0/K = 0.50/0.95` with their own block.
- Audit: `860000 + 1000*c + rep`; audit cells in the order recorded in `AUDIT_CELLS`.
- Wave-carrying streams: `seed + 500000`.
- Post-hoc K=50, `r = 1` AR(1) audit (not part of the prospective test block): `865000 + rep`, 30 replicates; this is
  reported as a post-hoc boundary check, not as part of the prospective test block.

## Deviations and post-hoc analyses

The K=50, `r = 1` AR(1) audit, the dispersion-robust classical calibration, and the protocol
reconstruction itself were added after the prospective test block. They are labelled as post-hoc
in the manuscript and are not used to support the primary H-A/H-B/H-C decision.
