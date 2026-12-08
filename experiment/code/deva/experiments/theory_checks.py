"""E0 theory checks: C1-C9 (77d7f28, reproduced) + C10 finite-memory bound + C11 exact convolution vs NB.

C10 (roadmap 2.4, new Proposition 4.2).  Worst-case history: every recursion state sits at the cap,
E^(lam)(s-L) = C_max, after which L - 1 open null steps follow with exactly calibrated step e-values
(plug-in NB e-values at the true null, E[e | F] = 1).  Checks, for L in {30, 60, 70, 90} and 5,000 runs:
  (a) the Monte Carlo mean of A(s-1) is below 1 + eps(L), eps(L) = (C_max - 1)/|Lambda| sum_lam lam^L
      (allowing 3 Monte Carlo SEs), for C_max = 500 and 5,000;
  (b) the per-day FDR of e-BH applied to {A_i(s-1) e_i(s)} over K = 16 quiet streams is <= alpha (1 + eps(L)).
C11 (roadmap 2.2, Q4).  For r_1 in {1, 2, 5, 10, 20}: total-variation distance between the exact law of the
arrival sum given F_{s-1} (discrete convolution of the per-lag conditional NB laws, mixed over the shared
baseline-estimation frailty Gamma(r_1 / c_win), c_win = 1) and (i) the working NB(mu, r_pred) of V2-CondProp,
(ii) NB(mu, r_1) of V2-UncondR1 and (iii) the 77d7f28 shape r_1 (0.65 eff + 0.35).  Pass: TV(i) < 0.05 for all r
(threshold fixed before the first run).  Also reported: E[e_rob] and E[T(b e)] of the working-NB e-value and boost
(band 0.9-1.1, K = 16) when the data follow the exact law at phi = 1 (validity under the exact law).
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from scipy.stats import nbinom

from ..boost import compute_conditional_boost_factor
from ..ebh import e_bh, truncation_map
from ..evalues import e_plugin, e_robust
from ..nb import nb_pmf
from ..paths import results_path
from ..predictive import exact_conv_pmf
from ..simulation.dgp import delay_profile
from ..utils.jsonio import dump_json
from ..utils.provenance import provenance

LAMBDAS = (0.0, 0.70, 0.88)


def eps_L(L: int, cap: float, lambdas=LAMBDAS) -> float:
    return (cap - 1.0) / len(lambdas) * float(np.sum(np.asarray(lambdas) ** L))


def check_c10(n_runs: int = 5000, K: int = 16, alpha: float = 0.05, seed: int = 101) -> dict:
    """(a) deterministic worst case e == 1 (a valid e-value with E[e] = 1): A(s-1) must equal 1 + eps(L);
    (b) random light-tailed null e-values (NB plug-in likelihood ratio with a single alternative rho = 1.25,
    E[e | F] = 1): Monte Carlo mean of A(s-1) <= 1 + eps(L) and FDR of e-BH on A e <= alpha (1 + eps(L))."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    mu, r = 20.0, 10.0
    rho = np.array([1.25])
    rows, ok = [], True
    for cap in (500.0, 5000.0):
        for L in (30, 60, 70, 90):
            eps = eps_L(L, cap)
            # (a) deterministic
            Ed = np.full(len(LAMBDAS), cap)
            for _ in range(L - 1):
                Ed = np.array([(1.0 - lam) + lam * min(Ed[li], cap) for li, lam in enumerate(LAMBDAS)])
            A_det = float(np.mean([(1.0 - lam) + lam * min(Ed[li], cap) for li, lam in enumerate(LAMBDAS)]))
            pd_ = abs(A_det - (1.0 + eps)) <= 1e-9 * (1.0 + eps)
            # (b) random
            E = np.full((len(LAMBDAS), n_runs, K), cap)
            for _ in range(L - 1):
                y = rng.poisson(rng.gamma(r, mu / r, size=(n_runs, K)))
                e = e_plugin(y, mu, r, rho_grid=rho)
                for li, lam in enumerate(LAMBDAS):
                    E[li] = e * ((1.0 - lam) + lam * np.minimum(E[li], cap))
            A = np.mean([(1.0 - lam) + lam * np.minimum(E[li], cap) for li, lam in enumerate(LAMBDAS)], axis=0)
            y = rng.poisson(rng.gamma(r, mu / r, size=(n_runs, K)))
            e_s = e_plugin(y, mu, r)
            fdp = np.zeros(n_runs)
            for k in range(n_runs):
                rej, _ = e_bh(A[k] * e_s[k], alpha=alpha)
                fdp[k] = float(rej.any())         # all streams null -> FDP = 1{any rejection}
            mA, seA = float(A.mean()), float(A.std(ddof=1) / np.sqrt(A.size))
            fdr, se_f = float(fdp.mean()), float(fdp.std(ddof=1) / np.sqrt(n_runs))
            pa = mA <= 1.0 + eps + 3 * seA
            pf = fdr <= alpha * (1.0 + eps) + 3 * se_f
            ok &= bool(pa and pf and pd_)
            rows.append({"C_max": cap, "L": L, "eps_L": eps, "A_worst_case_e1": A_det, "pass_worst_case_equality": bool(pd_),
                         "mean_A": mA, "se_A": seA, "bound_A": 1.0 + eps,
                         "fdr_ebh_Ae": fdr, "se_fdr": se_f, "bound_fdr": alpha * (1.0 + eps),
                         "pass_A": bool(pa), "pass_fdr": bool(pf)})
    return {"pass": bool(ok), "rows": rows, "n_runs": n_runs, "K": K, "lambdas": list(LAMBDAS),
            "null_step_law": f"NB(mu={mu}, r={r}); random part uses the plug-in LR with rho=1.25 (E[e]=1)",
            "seconds": time.perf_counter() - t0}


def _tv(p: np.ndarray, q: np.ndarray) -> float:
    n = max(len(p), len(q))
    p = np.pad(p, (0, n - len(p)))
    q = np.pad(q, (0, n - len(q)))
    return 0.5 * float(np.abs(p - q).sum())


def check_c11(levels=(5.0, 40.0, 150.0), n_draws: int = 40, d_inc: int = 7, c_win: float = 1.0,
              seed: int = 111, tol: float = 0.05) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    pi = delay_profile("ref", 41)
    p = np.concatenate([[pi[0]], np.diff(pi[: d_inc + 1])])
    pprev = np.concatenate([[0.0], pi[:d_inc]])
    rows, ok = [], True
    for r1 in (1.0, 2.0, 5.0, 10.0, 20.0):
        tv_v2, tv_unc, tv_leg, tv_noframe = [], [], [], []
        e_mean_exact, t_ratio_exact = [], []
        e_mean_unc, t_ratio_unc = [], []
        for mu0 in levels:
            for _ in range(n_draws):
                # conditioning information: Y_{s-d}(s-1) drawn from the reference-date model
                G = rng.gamma(r1, 1.0 / r1, size=d_inc + 1)
                yprev = rng.poisson(G * mu0 * pprev)
                rd = r1 + yprev
                md = (r1 + yprev) / (r1 + mu0 * pprev) * mu0 * p
                rd[0], md[0] = r1, mu0 * p[0]
                mu = md.sum()
                var = np.sum(md + md ** 2 / rd)
                r_eff = mu ** 2 / max(var - mu, 1e-12)
                r_pred = 1.0 / (1.0 / r_eff + c_win / r1)
                a = r1 / c_win
                rmin = min(r_pred, a)
                n = 1 << int(np.ceil(np.log2(max(64, nbinom.isf(1e-13, rmin, rmin / (rmin + 3 * mu)) + 2))))
                exact = exact_conv_pmf(md, rd, n, frailty_shape=a, n_quad=48)
                exact0 = exact_conv_pmf(md, rd, n, frailty_shape=None)
                ys = np.arange(n)
                m_unc = mu0 * p.sum()
                eff = np.clip(m_unc ** 2 / np.sum((mu0 * p) ** 2), 1, 4)
                r_leg = min(r1 * (0.65 * eff + 0.35), 120.0)
                tv_v2.append(_tv(exact, nb_pmf(ys, mu, r_pred)))
                # validity of the working-NB robust e-value / boost when data follow the exact law (phi = 1)
                band = (0.9, 1.1)
                e_y = e_robust(ys.astype(float), np.full(n, mu), np.full(n, band[0]), np.full(n, band[1]),
                               np.ones(n), np.full(n, r_pred))
                reliable = np.where(exact > 1e-13, exact, 0.0)   # FFT round-off floor ~1e-17 removed
                e_mean_exact.append(float(reliable @ e_y))
                b = compute_conditional_boost_factor(1.0, mu, r_pred, 16, 0.05, pi_band_ratio=band)
                t_ratio_exact.append(float(exact @ truncation_map(b * e_y, 16, 0.05)))
                # the same validity check for the primary kernel V2-UncondR1: unconditional mean, shape r_1
                # (floored at 1.5 as in deva.predictive), same band and K (Gate 4 review G5)
                r_unc = max(r1, 1.5)
                e_u = e_robust(ys.astype(float), np.full(n, m_unc), np.full(n, band[0]), np.full(n, band[1]),
                               np.ones(n), np.full(n, r_unc))
                e_mean_unc.append(float(reliable @ e_u))
                b_u = compute_conditional_boost_factor(1.0, m_unc, r_unc, 16, 0.05, pi_band_ratio=band)
                t_ratio_unc.append(float(exact @ truncation_map(b_u * e_u, 16, 0.05)))
                tv_noframe.append(_tv(exact0, nb_pmf(ys, mu, r_eff)))
                # unconditional comparators against the unconditional law of the arrival sum with frailty
                tv_unc.append(_tv(exact, nb_pmf(ys, m_unc, r1)))
                tv_leg.append(_tv(exact, nb_pmf(ys, m_unc, r_leg)))
        row = {"r1": r1, "tv_condprop_max": float(np.max(tv_v2)), "tv_condprop_median": float(np.median(tv_v2)),
               "tv_exactconv_vs_nb_reff_no_frailty_max": float(np.max(tv_noframe)),
               "tv_uncond_r1_median": float(np.median(tv_unc)), "tv_legacy_shape_median": float(np.median(tv_leg)),
               "exact_law_max_E_e_rob": float(np.max(e_mean_exact)),
               "exact_law_max_E_T_boosted": float(np.max(t_ratio_exact)),
               "exact_law_median_E_e_rob": float(np.median(e_mean_exact)),
               "exact_law_mean_E_e_rob": float(np.mean(e_mean_exact)),
               "uncond_r1_exact_law_max_E_e_rob": float(np.max(e_mean_unc)),
               "uncond_r1_exact_law_median_E_e_rob": float(np.median(e_mean_unc)),
               "uncond_r1_exact_law_mean_E_e_rob": float(np.mean(e_mean_unc)),
               "uncond_r1_exact_law_max_E_T_boosted": float(np.max(t_ratio_unc)),
               "uncond_r1_exact_law_mean_E_T_boosted": float(np.mean(t_ratio_unc)),
               "share_draws_E_e_rob_above_1": float(np.mean(np.array(e_mean_exact) > 1.0)),
               "uncond_r1_share_draws_E_e_rob_above_1": float(np.mean(np.array(e_mean_unc) > 1.0)),
               "pass": bool(np.max(tv_v2) < tol)}
        ok &= row["pass"]
        rows.append(row)
    return {"pass": bool(ok), "rows": rows, "tolerance": tol, "levels_mu0": list(levels), "n_draws_per_level": n_draws,
            "c_win": c_win, "d_inc": d_inc,
            "note": "uncond/legacy TV compare unconditional working laws with the conditional exact law (informative only)",
            "seconds": time.perf_counter() - t0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-c1-c9", action="store_true")
    args = ap.parse_args(argv)
    results: dict = {}
    if not args.skip_c1_c9:
        from .theory_checks_c1_c9 import main_c1_c9
        results.update(main_c1_c9())
        results.pop("summary", None)
    print("\n[C10] finite-memory forgetting bound ...", flush=True)
    results["C10"] = check_c10()
    results["C10"]["title"] = "Finite-memory forgetting bound E[A(s-1)] <= 1 + eps(L) (Prop 4.2 v2)"
    print(f"       -> {'PASS' if results['C10']['pass'] else 'FAIL'} ({results['C10']['seconds']:.1f}s)")
    for row in results["C10"]["rows"]:
        print(f"       C_max={row['C_max']:.0f} L={row['L']}: worst-case A={row['A_worst_case_e1']:.6f}; E[A]={row['mean_A']:.4f} <= {row['bound_A']:.4f}; "
              f"FDR={row['fdr_ebh_Ae']:.4f} <= {row['bound_fdr']:.4f}")
    print("\n[C11] exact conditional convolution vs working NB ...", flush=True)
    results["C11"] = check_c11()
    results["C11"]["title"] = "Exact reference-date conditional convolution vs working NB (Lemma 4.1(a))"
    print(f"       -> {'PASS' if results['C11']['pass'] else 'FAIL'} ({results['C11']['seconds']:.1f}s)")
    for row in results["C11"]["rows"]:
        print(f"       r1={row['r1']}: TV(CondProp) max={row['tv_condprop_max']:.4f} median={row['tv_condprop_median']:.4f}; "
              f"exact-law max E[e_rob]={row['exact_law_max_E_e_rob']:.4f}, max E[T(b e)]={row['exact_law_max_E_T_boosted']:.4f}")
    keys = [k for k in results if k.startswith("C")]
    n_pass = sum(bool(results[k]["pass"]) for k in keys)
    results["summary"] = {"n_pass": n_pass, "n_checks": len(keys), "all_pass": n_pass == len(keys),
                          "status": {k: bool(results[k]["pass"]) for k in sorted(keys, key=lambda x: int(x[1:]))}}
    results["meta_v2"] = provenance("python experiment/code/theory_checks.py")
    out = args.out or results_path("theory_checks.json")
    dump_json(results, out)
    print(f"checks passed: {n_pass}/{len(keys)}; JSON written to {out}")
    return 0 if n_pass == len(keys) else 1
