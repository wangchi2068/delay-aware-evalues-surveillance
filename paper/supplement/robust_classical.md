# Dispersion-robust classical baseline (supplement)

This supplement separates the effect of **threshold transport** from the e-value layer. The manuscript's
classical thresholds are tuned on the real development split and then applied to the simulated S10 closure
panels. At `r <= 5` the simulated null is more overdispersed than the calibration panel, so the transported
thresholds are invalid under the null.

To compare on the **same panels as the matched-FDR frontier** (Table 4), this supplement uses non-closure
mixed panels at `r in {2, 5, 20}`, not the S10 closure panels of Table 3.

## Calibration

- Panels: `K = 50`, `K_0/K = 0.80` (40 wave-free null streams, 10 four-wave streams), `T = 420`,
  no reporting closures, reference-date delay profile.
- For each `r in {2, 5, 20}`, 12 **mixed null** calibration panels (same signal proportion as the test
  panels) are generated on a disjoint seed block. For each classical method and each threshold in the grid,
  the per-day null-familywise error rate is computed on the 40 null streams over open days.
- The robust threshold is the largest grid value with mean per-day FWER at most 5%; if no value qualifies,
  the grid floor is used. The grid floor is `1e-7` for B4/B4-Agg and `1e-6` for B5.
- The calibrated thresholds are applied to 20 test panels on the manuscript's shared seed block
  (`62000 + 1000*c + rep`). The fixed (transported) comparator uses the S2 null-grid values
  `B4 = B4-Agg = 1e-3`, `B5 = 5e-3`.

## Results

Mean over 20 test replicates. `det` is 14-day onset detection; `FDR` is the time-averaged open-day
per-day false discovery rate; `setting` is the threshold.

| r | method | robust setting | robust det | robust FDR | fixed setting | fixed det | fixed FDR |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | B4 | 1e-6 | 0.252 | 4.13% | 1e-3 | 0.569 | 18.44% |
| 2 | B4-Agg | 1e-7 | 0.458 | 15.86% | 1e-3 | 0.736 | 42.27% |
| 2 | B5 | 5e-4 | 0.211 | 3.42% | 5e-3 | 0.505 | 18.52% |
| 5 | B4 | 1e-4 | 0.327 | 3.66% | 1e-3 | 0.434 | 8.03% |
| 5 | B4-Agg | 1e-7 | 0.518 | 9.48% | 1e-3 | 0.823 | 31.09% |
| 5 | B5 | 1e-3 | 0.237 | 3.60% | 5e-3 | 0.489 | 12.73% |
| 20 | B4 | 3e-3 | 0.487 | 2.62% | 1e-3 | 0.393 | 1.45% |
| 20 | B4-Agg | 1e-7 | 0.616 | 2.85% | 1e-3 | 0.852 | 17.91% |
| 20 | B5 | 1e-3 | 0.467 | 3.48% | 5e-3 | 0.643 | 12.65% |

## Reading

- **B4 and B5 can be calibrated** to roughly 3.4--4.1% FDR at `r = 2/5`, but their detection falls well below
  the transported-threshold values (e.g. B4 at `r = 2`: 0.252 vs 0.569; B5: 0.211 vs 0.505). At `r = 20`
  the robust B4 has higher detection than the fixed one because the fixed threshold is over-conservative
  (1.45% FDR).
- **B4-Agg cannot be calibrated** on mixed panels at `r = 2/5`: even at the grid floor `1e-7` it realises
  15.9% and 9.5% FDR. A likely mechanism is that its p-values share the component estimates that are contaminated by
  the 20% signal streams, so the null recalibration does not transfer. This is a property of the baseline, not of the
  e-value layer.
- At the same 4% target the e-value arms detect 0.23--0.41 at `r = 2`, 0.50--0.61 at `r = 5`, and
  0.77--0.82 at `r = 20` (Table 4 of the manuscript), so the ranking survives a dispersion-robust
  classical calibration.

## Provenance

- Code: `experiment/code/run_robust_classical.py`
- Result: `experiment/results/robust_classical_v1.json`
- Command: `python experiment/code/run_robust_classical.py --reps 20 --cal-reps 12 --tag v1`
- This is a **post-hoc** analysis, added after the pre-registered test block; it is not part of the
  H-A/H-B/H-C decision.
