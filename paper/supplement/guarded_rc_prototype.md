# Guarded RC-e-d-BH: prototype results and theory memo

This is an **exploratory** memo, not part of the pre-registered test. It records the first
cross-fitted/guarded prototype and the theoretical direction it supports.

## Prototype design

- Guard: `beta_guard = beta / (1 + A_hat)`, where `A_hat` is the capped panel-averaged drift
  `(1/n) sum(c_i(s)-1)` computed on the null streams (oracle in-sample for this prototype).
- Audit panels: K=50, r=1, AR(1) drift, 30 replicates, seeds `865000+rep` (default clip) and
  `866000+rep` (clip 0.5).
- Test panels: K=50, K0/K=0.80, r=2/5/20, non-closure, 10 replicates.
- The guard is **oracle in-sample**: `A_hat` uses the DGP's null labels. A deployable version must
  estimate `A_hat` on an independent calibration block (quiet cells or a time split).

## Results

### r >= 2: the guard is essentially free

| r | beta_guard | FDR unguarded | FDR guarded | det unguarded | det guarded |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.0415 | 3.43% | 3.09% | 0.5095 | 0.4966 |
| 5 | 0.0492 | 2.53% | 2.45% | 0.6143 | 0.6143 |
| 20 | 0.0500 | 1.05% | 1.05% | 0.7994 | 0.7994 |

The guard binds only at r=2 (drift +0.031), costs 0.013 detection, and lowers FDR. At r=5/20 the
drift is negative or zero, so `beta_guard = beta` and nothing changes. This is the empirical hook
for a **PAC-FDR theorem**: cross-fit the drift estimate, lower the level only when the estimate is
positive, and the power cost is paid only where the nominal bound would fail.

### r = 1: level-only guard fails

Default working-shape clip 2.0 (30 replicates):

| beta | 0.05 | 0.02 | 0.01 | 0.005 | 0.002 | 0.001 |
|---|---:|---:|---:|---:|---:|---:|
| FDR | 20.24% | 17.08% | 14.81% | 12.73% | 10.87% | 9.66% |

Clip 0.5 (30 replicates):

| beta | 0.05 | 0.02 | 0.01 | 0.005 | 0.002 | 0.001 |
|---|---:|---:|---:|---:|---:|---:|
| FDR | 15.33% | 12.33% | 10.70% | 8.98% | 7.37% | 6.30% |

Even a 50-fold lower level does not reach 5%, and the clip only moves the floor from ~9.7% to
~6.3%. The failure is therefore **not a level problem**; it is the e-value/working-model
construction at r=1. A level-only guard cannot certify 5%.

## Theory direction

### A. Cross-fitted PAC-FDR guard (positive, for r >= 2)

If a calibration block independent of the test block gives a one-sided `1-alpha` upper bound
`A_hat` on the capped drift, then running RC-e-d-BH at `beta/(1+A_hat)` gives

`P(FDR <= alpha) >= 1 - alpha`

under exchangeability of the calibration and test null blocks and bounded e-values. The guard is
free when the drift is negative (r=5/20) and costs little at r=2. This is a finite-sample,
label-free alternative to the conditional drift assumption.

### B. r = 1 floor (negative result)

The decision-preserving cap `kappa = K/(beta(1+S))` grows as `beta` falls. The capped excess
`A(beta)` therefore grows, and `beta(1+A(beta))` has a positive limit; the empirical floor is
~9.7% (clip 2.0) and ~6.3% (clip 0.5). A theorem can formalize this from the tail asymptotics of
Eq. (11): at `r_true = 1` the uncapped conditional mean diverges, the cap controls it only at a
`beta`-dependent scale, and no `beta` makes the nominal bound hold. This turns the r=1 failure into
a theorem and explains why the guard must fail there.

### C. Mixture / universal e-value (the only positive r=1 fix)

Replace the `sup_phi` denominator by a mixture over the working shape and use a universal-inference
running intersection. The resulting e-value is valid for the composite null at a log-factor cost;
the FDR bound becomes `beta(1+log(1/pi_min))` or similar. This is a 2-3 month research project, not
a revision patch.

## Bottom line

The prototype supports a **two-part** theory contribution:

1. a cross-fitted PAC-FDR guard that is essentially free for r >= 2;
2. an r=1 floor theorem showing that no level-only guard (and no clip in the tested range) can
   certify 5%, so a mixture/universal e-value is required for a positive r=1 guarantee.

This is more defensible than claiming an unconditional theorem: the positive result is real where
the bound is informative, and the negative result explains the boundary rigorously.
