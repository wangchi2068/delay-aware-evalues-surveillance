> Archive (first submission, 77d7f28): first-submission theory record, kept unchanged as the record of the first version (SB-DEVA-R v1). Its numbers come from the archived result files and are superseded by the revision (`experiment/analysis/results_summary.md`, `paper/`).

# Theoretical properties of conditionally boosted sequential delay-aware e-values (`SB-DEVA`)

This record states and proves the six results (Lemma 4.1 and Propositions 4.2--4.6)
underlying `SB-DEVA-R` / `SB-DEVA-P` and `MS-DEVA-R`. Every result is verified numerically
by `experiment/code/theory_checks.py` (`experiment/results/theory_checks.json`, 9/9 PASS).

## 1. Working thinning closure (Lemma 4.1)

For jurisdiction $i$, reporting time $s$, and arrival sum $\Delta X_i(s)=\sum_{d=0}^{d_{\max}}\Delta Y_{i,s-d}(s)$:
under a shared reporting-time frailty $\Lambda_i(s)\sim\mathrm{Gamma}(r_i(s), 1/r_i(s))$ and
conditionally independent thinned arrivals $\Delta Y_{i,s-d}(s)\mid\Lambda_i(s)\sim\mathrm{Poisson}(\Lambda_i(s)p_{i,s,d}\mu_{0,i,s-d})$,
$\Delta X_i(s)\sim\mathrm{NB}(\mu_{\Delta X,i}(s), r_i(s))$ where $\mu_{\Delta X,i}(s)=\sum_{d=0}^{d_{\max}}p_{i,s,d}\mu_{0,i,s-d}$.
The same derivation holds for any single-time window sum $S_{i,w}(s)$ as a scale-specific working marginal model.
Check C1 confirms TV = 0.0065 against $2\times 10^5$ Monte Carlo draws; Check C2 reports TV $\in[0.094, 0.234]$ against matched beta-binomials over $\mathbb{Z}_{\ge 0}$.

## 2. State-level validity of conditionally boosted sequential e-BH (Proposition 4.2)

For each state $i\in\{1,\dots,K\}$ and discounted Shiryaev--Roberts recursion
$E_i^{(\lambda)}(s)=e_i^{\mathrm{rob}}(s)((1-\lambda)+\lambda(E_i^{(\lambda)}(s-1)\wedge C_{\max}))$,
the mixture factors as $E_i(s)=A_i(s-1)e_i^{\mathrm{rob}}(s)$ where $A_i(s-1)$ is $\mathcal{F}_{s-1}$-measurable
and $\mathbb{E}_{P_0}[A_i(s-1)]\le 1$. Choosing $\mathcal{F}_{s-1}$-measurable $b_i(s)\ge 1$ such that
$\sup_{\phi\in[\phi_L,\phi_U]}\mathbb{E}_{P_\phi}[T_{K,\alpha}(b_i(s)A_i(s-1)e_i^{\mathrm{rob}}(s))\mid\mathcal{F}_{s-1}]\le A_i(s-1)$,
the tower property gives $\mathbb{E}_{P_0}[T_{K,\alpha}(b_i(s)E_i(s))]\le 1$. Applying e-BH across the $m=K$
jurisdictions therefore controls marginal state-level FDR at $\alpha$ at every fixed reporting time $s$
under arbitrary cross-jurisdiction dependence (Wang & Ramdas 2022, Proposition 2).
Checks C3--C4 confirm 0 violations across 108 model evaluations ($A_{\mathrm{prev}}\in\{1,5,25\}$) and empirical FDR $0.00025$ (independent global null), $0.00119$ (shared-frailty partial-alternative dependence with matched marginal $r=12$), $0.00794$ (borderline $\phi=\phi_U$ 10\% weak-alternative shared frailty), and $0.00117$ (max marginal $\mathrm{FDR}_s$ across 500 sequential `SB-DEVA-R` panels).

## 3. Misspecification inflation (Proposition 4.3)

For arbitrary conditional arrival-rate ratio $\phi^*_i>0$:
1. The unboosted series $\gamma_i(\phi^*_i)=\mathbb{E}_{P_*}[e_i^{\mathrm{rob}}]$ is finite iff
   $q(\phi^*_i\mu_{\Delta X,i})q(\rho_{\max}\mu_{\Delta X,i}) < q(\phi_U\mu_{\Delta X,i})$ where $q(m)=m/(m+r_i)$,
   and controls conditional FDR at $\gamma_{\max}\alpha$ when finite.
2. Because $T_{K,\alpha}\le K/\alpha$ is bounded, $\gamma^{\mathrm{boost}}_{\max}$ is always finite for every $\phi^*_i>0$,
   and boosted e-BH controls marginal state-level FDR at $\gamma^{\mathrm{boost}}_{\max}\alpha$.
Check C5 verifies exact summation against mixture importance-sampled Monte Carlo within 0.55\%, and C6 confirms out-of-band FDR stays strictly below $\gamma\alpha$ ($0.0120 \le 0.0609$ at $1.20\times$; $0.0290 \le 0.1070$ at $1.30\times$).

## 4. Delay dominance (Proposition 4.4)

$I(\pi)=\mathrm{KL}(\mathrm{NB}(\pi\mu_1,r)\,\|\,\mathrm{NB}(\pi\mu_0,r))$ is strictly increasing in $\pi\in(0,1]$
with closed-form derivative $I'(\pi)=\mu_1(\log R+1/R-1)>0$ (Check C7: $\min I'(\pi)=0.3678>0$).

## 5. Truncated sequential delay bound and consistency (Propositions 4.5--4.6)

For capped sequential increments $\tilde{e}_j=e_j\wedge e_{\max}$ ($B=\log e_{\max}$) with $\mathbb{E}_{P_0}[\tilde{e}_j\mid\mathcal{F}_{j-1}]\le 1$
and $I_B=\mathbb{E}_{P_1}[\log\tilde{e}_1]>0$, applying Wald's identity to the bounded stopping time $\tau\wedge n$ and letting $n\to\infty$
via monotone convergence proves $\mathbb{E}_{P_1}[\tau]<\infty$ and $\mathbb{E}_{P_1}[\tau]\le(\log(1/\alpha)+B)/I_B$, while $\Pr_0(\tau<\infty)\le\alpha$
(Check C8: null stop prob $0.0132 \le 0.05$, mean $\tau=3.66\le 9.27$). For fixed $I_B>0$, $\lim_{h\to\infty}\Pr_1(\tau\le h)=1$ (Check C9: 0.999 at $h=20$),
and for fixed panel size $K$, panel e-BH rejection probability tends to 1 under a union bound when $\Pr_1(E_i(s)\ge K/(\alpha K_s))\to 1$.
