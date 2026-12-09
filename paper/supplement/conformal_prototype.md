# Calendar-aware conformal e-BH: first prototype

This is an **exploratory** prototype, not a pre-registered result.

## Design

- Score: `log1p` of the calendar front-end's step e-value (the model-based evidence).
- Conformal p-value: rank of the current score among past scores on the same weekday
  (rolling window).
- p-to-e calibrator: `e = kappa * p^(kappa-1)` with `kappa=0.5`.
- Conformal e-process: product of the per-day e-values, capped at `1e6`.
- e-BH across streams at each open day, `beta=0.05`.
- Panels: K=50; all-null AR(1) at r=1 (seeds `865000+rep`); mixed panels at r=1/5/20
  (seeds `800000+1000*c+rep`); 5 replicates per cell.

## Results

### Own-stream calibration (v1/v2)

Zero alarms in every cell: FDR 0, detection 0. The per-stream same-weekday window has at
most 26 calibration values, so the smallest p-value is ~1/27, the e-value increment is at
most ~2.9, and the product never reaches the e-BH threshold `K/beta = 1000`. **Too
conservative to be useful.**

### Pooled standardized calibration (v3)

Scores standardized by each stream's past median/MAD; calibration pool = all streams'
standardized past scores on the same weekday.

| cell | FDR | detection | reps with FDR <= 5% |
|---|---:|---:|---:|
| null r=1 | 17.4% | 0 | 0/5 |
| mixed r=1 | 0.83% | 0.033 | 5/5 |
| mixed r=5 | 0.87% | 0.094 | 5/5 |
| mixed r=20 | 9.3% | 0.117 | 2/5 |

The pooled version has some alarms, but it is **not valid** at the r=1 null (17.4% FDR):
the AR(1) drift breaks the exchangeability of the calibration window. Detection is also
far below RC (0.50-0.80 at r=5/20). More power and a block/weighted conformal construction
are needed.

## Reading

- Naive conformal calibration of the model e-value does not solve r=1: the own-stream
  version is valid but powerless; the pooled version has power but its null FDR is 17%.
- The failure is the **exchangeability under drift**, not the conformal idea itself. A
  block/weighted conformal e-process with a larger calibration pool and a stronger e-value
  could work, but it is a research project (2-4 months), not a revision patch.
- The **mixture/universal e-value** route is more promising for a positive r=1 result
  because it keeps the model's power and fixes the `sup_phi` denominator; the conformal
  route discards the model and therefore starts from a much weaker evidence scale.

## Provenance

- Code: `experiment/code/run_conformal_probe.py`
- Results: `experiment/results/conformal_probe_v{1,2,3}.json`
- Command: `python experiment/code/run_conformal_probe.py --reps 5 --tag v3`
