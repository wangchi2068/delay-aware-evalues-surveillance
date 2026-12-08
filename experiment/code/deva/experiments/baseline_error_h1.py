"""Two-parameter (sigma_est, delta_bias) baseline-error & 500-draw conditional (H1) audit (Review B M1/M2/C1)."""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.stats import beta as beta_dist

from ..evalues import RHO_GRID, e_robust
from ..nb import nb_pmf
from ..nuisance.components import estimate_causal_components
from ..paths import RESULTS_DIR, results_path
from ..predictive import exact_conv_pmf
from ..simulation.dgp import EVAL_START, delay_profile, generate_triangle
from ..utils.jsonio import dump_json
from ..utils.provenance import provenance


def _clopper_pearson_95(k: int, n: int) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return lo, hi


def measure_wavefree_baseline_error(
    rs: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 20.0),
    reps: int = 20,
    K: int = 16,
    T: int = 420,
    d_inc: int = 7,
) -> dict:
    """Measure empirical delta = mu0_true / mu0_hat of the 35-day causal estimator across r."""
    out: dict = {}
    for r_true in rs:
        deltas = []
        kappas = []
        for rep in range(reps):
            rng = np.random.default_rng(2000 + rep)
            Y, _fc, _dt, _evs, _elev, truth = generate_triangle(
                rng, K=K, T=T, D=41, r_true=r_true, n_waves=0, delay_kind="ref", return_truth=True
            )
            comp = estimate_causal_components(Y, scales=(1, 3, 7, 14), baseline_mode="deva_unbiased")
            mu0_hat = comp["mu0"][:, EVAL_START:]
            mu0_true = truth["mu_nowave"][:, EVAL_START:]
            deltas.append((mu0_true / np.maximum(mu0_hat, 1e-6)).ravel())
            pi_tr = truth["pi_true"]
            for s in range(EVAL_START, T):
                m_d = []
                for d in range(d_inc + 1):
                    p_d = pi_tr[:, s - d, d] - (pi_tr[:, s - d, d - 1] if d > 0 else 0.0)
                    m_d.append(p_d * truth["mu_nowave"][:, s - d])
                m_d = np.stack(m_d, axis=0)
                tot_m = np.maximum(m_d.sum(axis=0), 1e-6)
                kappas.append(float(np.median(np.sum(m_d ** 2, axis=0) / (tot_m ** 2))))
        all_d = np.concatenate(deltas)
        sd_d = float(np.std(all_d))
        med_kap = float(np.median(kappas))
        rem_lim = float((1.0 - med_kap) / (r_true + med_kap))
        out[str(int(r_true))] = {
            "r_true": r_true,
            "reps": reps,
            "delta_median": float(np.median(all_d)),
            "delta_mean": float(np.mean(all_d)),
            "sigma_est": sd_d,
            "sigma_est_var": sd_d ** 2,
            "log_delta_sd": float(np.std(np.log(np.maximum(all_d, 1e-4)))),
            "delta_q05": float(np.quantile(all_d, 0.05)),
            "delta_q95": float(np.quantile(all_d, 0.95)),
            "median_kappa": med_kap,
            "remark_4_1_limit": rem_lim,
            "remark_4_1_satisfied": bool((sd_d ** 2) <= rem_lim),
            "c11_stress_sigma": float(1.0 / np.sqrt(r_true)),
            "c11_stress_to_measured_ratio": float((1.0 / np.sqrt(r_true)) / sd_d),
        }
    return out


def two_param_h1_audit(
    sigma_summary: dict,
    rs: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 20.0),
    delta_biases: tuple[float, ...] = (0.63, 1.00, 1.15, 1.30),
    n_draws: int = 500,
    band: tuple[float, float] = (0.650, 1.037),
    mu0_ref: float = 40.0,
    d_inc: int = 7,
    seed: int = 202612,
) -> list[dict]:
    """500-draw conditional (H1) violation audit over (sigma_est, delta_bias) using exact_conv_pmf."""
    rng = np.random.default_rng(seed)
    pi = delay_profile("ref", 41)
    p_inc = np.concatenate([[pi[0]], np.diff(pi[: d_inc + 1])])
    pprev = np.concatenate([[0.0], pi[:d_inc]])
    rows: list[dict] = []
    for r_true in rs:
        sig_est = sigma_summary[str(int(r_true))]["sigma_est"]
        sig_stress = 1.0 / np.sqrt(r_true)
        sigma_specs = [
            ("zero", 0.0),
            ("measured_35d", sig_est),
            ("stress_inv_sqrt_r", sig_stress),
        ]
        # Pre-draw n_draws prior reporting histories y_hist under the reference-date model
        g_hist = rng.gamma(r_true, 1.0 / r_true, size=(n_draws, d_inc + 1))
        y_hists = rng.poisson(g_hist * mu0_ref * pprev[None, :])
        y_hists[:, 0] = 0

        mu_work = float(mu0_ref * p_inc.sum())
        r_work = max(float(r_true), 1.5)
        y_max = int(max(180, np.ceil(mu_work * 6.5 + 12.0 * np.sqrt(mu_work + mu_work ** 2 / r_work))))
        ys = np.arange(y_max, dtype=np.float64)
        e_vec = e_robust(ys, np.full(y_max, mu_work), np.full(y_max, band[0]),
                         np.full(y_max, band[1]), np.ones(y_max), np.full(y_max, r_work))
        pmf_work_hi = nb_pmf(ys, band[1] * mu_work, r_work)
        idx20 = np.where(e_vec >= 20.0)[0]
        y_thr20 = int(idx20[0]) if len(idx20) > 0 else y_max - 1
        p_wk_tail20 = max(float(pmf_work_hi[y_thr20:].sum()), 1e-12)

        for sig_lbl, sig_val in sigma_specs:
            frailty_sh = (1.0 / (sig_val ** 2)) if sig_val > 1e-9 else None
            for d_bias in delta_biases:
                mu0_eff_true = d_bias * mu0_ref
                e_means = np.empty(n_draws, dtype=np.float64)
                tail_rats = np.empty(n_draws, dtype=np.float64)
                for j in range(n_draws):
                    y_h = y_hists[j]
                    rd = r_true + y_h
                    md = rd * (mu0_eff_true * p_inc) / (r_true + mu0_eff_true * pprev)
                    rd[0], md[0] = r_true, mu0_eff_true * p_inc[0]
                    pmf_ex = exact_conv_pmf(md, rd, y_max, frailty_shape=frailty_sh, n_quad=32)
                    reliable = np.where(pmf_ex > 1e-13, pmf_ex, 0.0)
                    e_means[j] = float(reliable @ e_vec)
                    tail_rats[j] = float(reliable[y_thr20:].sum()) / p_wk_tail20
                k_viol = int(np.sum(e_means > 1.0))
                ci_lo, ci_hi = _clopper_pearson_95(k_viol, n_draws)
                rows.append({
                    "r_true": float(r_true),
                    "sigma_regime": sig_lbl,
                    "sigma_val": float(sig_val),
                    "delta_bias": float(d_bias),
                    "n_draws": n_draws,
                    "k_viol": k_viol,
                    "viol_rate": float(k_viol / n_draws),
                    "ci95_lo": ci_lo,
                    "ci95_hi": ci_hi,
                    "median_E_e": float(np.median(e_means)),
                    "mean_E_e": float(np.mean(e_means)),
                    "q95_E_e": float(np.quantile(e_means, 0.95)),
                    "median_tail_ratio_e20": float(np.median(tail_rats)),
                    "q95_tail_ratio_e20": float(np.quantile(tail_rats, 0.95)),
                })
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()

    sig = measure_wavefree_baseline_error(reps=args.reps)
    print("=== Wave-free 35-day causal baseline relative error ===")
    for r_k, d in sig.items():
        print(f"r={r_k:>2s}: med={d['delta_median']:.3f}, sigma_est={d['sigma_est']:.3f} (var={d['sigma_est_var']:.4f}) <= Rem4.1 {d['remark_4_1_limit']:.4f} ({d['remark_4_1_satisfied']}); C11 stress/measured={d['c11_stress_to_measured_ratio']:.2f}x")

    rows = two_param_h1_audit(sig, n_draws=args.draws)
    print("\n=== 500-draw two-parameter (sigma_est, delta_bias) conditional (H1) audit (band [0.650, 1.037]) ===")
    for row in rows:
        if row["delta_bias"] in (0.63, 1.00, 1.15, 1.30) and row["sigma_regime"] in ("measured_35d", "stress_inv_sqrt_r"):
            print(f"r={int(row['r_true']):2d} {row['sigma_regime']:17s} bias={row['delta_bias']:.2f}: viol={row['k_viol']:3d}/{row['n_draws']} ({row['viol_rate']*100:5.1f}%, 95%CI [{row['ci95_lo']*100:4.1f},{row['ci95_hi']*100:4.1f}]), med_E[e]={row['median_E_e']:.3f}, q95_tail20={row['q95_tail_ratio_e20']:.3f}")

    # Also summarize real-data bias from existing stored files without re-running held-out pipelines.
    # The band block is keyed by method name, so the summary statistics live under
    # band[<method>]["u_mean"/"u_var"]; an earlier version read band["mean"] and produced nulls.
    import json
    real_bias = {}
    method_key = "SB-DEVA-R v2"
    for nm, fname in [("RKI_COVID19", "empirical_rki_v2.json"), ("SurvStat_Influenza", "empirical_influenza_v2.json")]:
        p = RESULTS_DIR / fname
        if not p.exists():
            real_bias[nm] = {"source_file": None, "note": "missing"}
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        bd = obj.get("band", {}).get(method_key, {})
        u_mean = bd.get("u_mean")
        u_var = bd.get("u_var")
        glob = bd.get("global", {})
        real_bias[nm] = {
            "source_file": fname,
            "source_key": f"band['{method_key}']",
            "dev_mean_log_ratio": u_mean,
            "dev_var_log_ratio": u_var,
            "implied_delta_bias": float(np.exp(u_mean)) if u_mean is not None else None,
            "band_used": [glob.get("phi_lo"), glob.get("phi_hi")],
        }

    payload = {
        "meta": provenance(f"python experiment/code/run_baseline_error_h1.py --reps {args.reps} --draws {args.draws}"),
        "wavefree_baseline_error": sig,
        "real_data_dev_bias": real_bias,
        "band_used": [0.650, 1.037],
        "h1_audit_grid": rows,
        "seconds": time.perf_counter() - t0,
    }
    out = args.out or results_path("baseline_error_h1_v2.json")
    dump_json(payload, out)
    print(f"\nSaved {out} in {payload['seconds']:.1f}s")
    return 0
