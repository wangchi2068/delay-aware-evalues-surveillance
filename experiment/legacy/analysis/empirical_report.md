> Archive (first submission, 77d7f28): first-submission empirical report, kept unchanged as the record of the first version (SB-DEVA-R v1). Its numbers come from the archived result files and are superseded by the revision (`experiment/analysis/results_summary.md`, `paper/`).

# Empirical Validation Report — Conditionally Boosted Sequential Delay-Aware e-BH (`SB-DEVA-R`)

Leak-free evaluation record produced deterministically by `experiment/code/run_empirical.py`,
`experiment/code/theory_checks.py`, and `experiment/code/run_simulation.py`. Results are saved in:
- `experiment/results/empirical_rki.json`
- `experiment/results/empirical_influenza.json`
- `experiment/results/theory_checks.json`
- `experiment/results/simulation_s1_s9.json`
- `experiment/results/misspec_sweep.json`

## 1. Headline Findings

1. **RKI COVID-19 (16 states, daily, 50 held-out events across 9 temporal wave clusters):**
   - **SB-DEVA-R (primary)** detects **66.0%** within 14 days (44.0% at 7d, 76.0% at 21d, 48/50 within 60d, KM median delay 9.0d) at **3.1% FDP** ([1.7%, 4.7%]) and **2.41% FAR** (91/2,908 alarms). Held-out arrival-fraction diagnostics confirm **99.5%** of 416 matured pooled days fall inside the calibrated band `[0.842, 1.138]`; at the noisier individual state-day cell level ($n=5,485$), **85.8%** lie inside the band and **0.55%** exceed the `1.30` safeguard.
   - Using the unified event-weighted cluster estimator ($N_c=9$ waves, 42/50 onsets in 3 major waves) with pre-specified 4-comparator family Holm adjustments: `SB-DEVA-R` beats every e-value baseline (`DEVA-1d-R` `+56.0` pp, wave CI `[+0.292, +0.914]`, family $p_{\mathrm{Holm}}=0.0085$; `DEVA-1d-P` `0.0023`; `Seq-DEVA-R` `5.02e-4`; `MS-DEVA-R` `0.0023`). Within the classical family, `SB-DEVA-R` is directionally higher than `B4_strict` (52.0%, wave CI `[+0.048, +0.244]`, raw $p_{\mathrm{cluster}}=0.0221$, $p_{\mathrm{Holm}}=0.0885$) and trails relaxed `B4_relaxed` (76.0%, FAR 1.99%, $p_{\mathrm{Holm}}=0.2425$), `B6` (76.0%, FAR 2.62%), `B4-Agg` (72.0%, FAR 5.32%), and `B5_bodaDelay` (80.0%, FAR 1.64%, $p_{\mathrm{Holm}}=0.2425$). Sensitivity across persistence/gap rules (`7d/28d`: 0.446 @ 0.010 FDP; `21d/84d`: 0.673 @ 0.040 FDP) preserves FDP $\le 4.9\%$.

2. **RESPINOW SurvStat Influenza (12 regions, weekly, 41 held-out events across 3 seasonal waves, 50.3% lag-0 completeness resolving to 99.97% by lag-2):**
   - **SB-DEVA-R** and **SB-DEVA-P** both detect **51.2%** within 2 weeks (63.4% at 4w, KM delay 2.0w) at **1.5% FDP** ([0.3%, 2.9%], FAR **1.55%**). Held-out arrival diagnostics confirm **91.4%** of 128 pooled weeks (**84.0%** of 1,330 state-weeks, `0.0% > 1.30`) lie inside `[0.980, 1.023]`.
   - Across $N_c=3$ seasons ($\mathrm{df}=2$), directional gains over `DEVA-1d-R` (`+14.6` pp, wave CI `[+0.071, +0.231]`, $p_{\mathrm{Holm}}=0.3367$) and exploratory contrasts over `B1_naive` (`+22.0` pp, wave CI `[+0.143, +0.286]`, raw $p_{\mathrm{cluster}}=0.0356$) accompany comparable performance against `B4` (48.8%, wave CI `[-0.071, +0.077]`, FAR 1.09%) and `B5_bodaDelay` (53.7%, wave CI `[-0.143, +0.071]`, FAR 1.24%), with `B4-Agg` reaching 61.0% (FAR 1.71%).

3. **Theory Checks (C1–C9):** **9/9 PASS**, including exact conditional sequential boosting across $A_{\mathrm{prev}}\in\{1,5,25\}$ (0 solver/model violations), C4 matched-marginal shared frailty (`0.00119`), borderline $\phi=\phi_U$ weak-alternative check (`0.00794`), sequential `SB-DEVA-R` (`0.00117`), and C5 mixture IS matching exact summation within **0.55%**.

4. **ADEMP Simulations (S1–S9), $r$-Sensitivity, & Dependent Sweep:**
   - **Per-day $\mathrm{FDR}_s$ (theorem target) vs Non-elevated FWER (`SB-DEVA-R`):** Per-day marginal $\mathrm{FDR}_s$ stays $\le 4.32\%$ across all of S1–S8 (`4.32, 2.87, 2.99, 1.99, 3.00, 4.31, 3.42, 1.13`%) and sits at its nominal boundary **`5.05%`** (`SE 0.55%`, 95% CI `[3.97%, 6.13%]`) under $r=2$ (S9). Stricter per-day non-elevated FWER is $\le 4.52\%$ across stationary $K=16$ regimes S1–S5 (`4.32, 4.32, 4.47, 3.07, 4.52`%), `1.90%` in S8, `6.74%` (`SE 0.97%`) under S6, `6.55%` (`SE 0.76%`) at $K=50$ in S7, and `8.35%` (`SE 0.95%`) at $r=2$ in S9. Under S2-calibrated thresholds on S1, all 5 classical comparators violate 5% (`8.20%–21.63%`).
   - **S4 / S8 / S9 Detection:** S4 slow delays **0.879** (0.014 FDP) vs `B4` 0.582; S8 small counts **0.761** (0.008 FDP) vs `B4` 0.545 (with `B4-Agg` 0.928 / `B6` 0.918 incurring `5.97%–6.97%` non-elevated FWER); S9 **0.749** (0.040 FDP) vs `B4` 0.544.
   - **Dependent $K=16$ misspecification sweep & $r$-arm:** Empirical single-step and sequential `SB-DEVA-R` panel FDR stay $\le 0.0065$ and $\le 0.0150$ inside `[0.85, 1.15]`, crossing 0.05 sequentially near `1.27x` and reaching `0.0190 / 0.0575 <= 0.1102` ($\gamma^{\mathrm{boost}}_{\max}\alpha$) at `1.30x`; across $r_{\mathrm{true}}/r_{\mathrm{model}}\in[0.5,2.0]$ ($r\ge 6$), max sequential FDR $\le 0.0175$.
