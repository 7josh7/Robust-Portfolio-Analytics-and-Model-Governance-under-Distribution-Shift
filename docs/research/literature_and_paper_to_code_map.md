# Literature Synthesis & Paper-to-Code Map

**Ticket:** GitHub Issue #2 — *Map cited optimizer papers to code and synthesize online empirical literature*  
**Mandate Context (Provisional):** ~10% USD compound annual total return after trading costs, implemented in liquid long-only USD ETFs plus cash / short Treasury-bill proxy, with **no leverage and no shorting**, evaluated primarily on **maximum drawdown** (illustrative 10%, 15%, 20% ceilings), annualized volatility, cash-excess Sharpe, and 95% expected shortfall.

---

## 1. Paper-to-Code Map: Six Project-Cited References

All six `\bibitem` entries in [`revised_robust_portfolio_paper.tex`](../../revised_robust_portfolio_paper.tex#L317-L347) are mapped below to the repository's optimizer, target, selection, and regime modules.

### Summary Mapping Table

| Cited Paper | Theoretical Formulation / Key Reference | Repository Module & Symbol(s) | Fidelity & Key Approximations |
| --- | --- | --- | --- |
| **Markowitz (1952)** | Classical mean–variance utility & minimum-variance frontier (*J. Finance* 7(1), pp. 77–91) | [`src/baselines.py`](../../src/baselines.py#L61-L143) (`solve_min_variance`, `solve_mean_variance`) | Daily simple-return plug-in moments; L1 turnover penalty; box caps `[0, 0.25]` (`0.35` & `risk_aversion=4.0` for `sample_mean_variance` in `scripts/run_backtest.py:56-59`); no risk-free asset. |
| **Mohajerin Esfahani & Kuhn (2018)** | Wasserstein DRO finite convex reformulation via dual norm (Theorems 4.2 & 6.1, *Math. Program.* 171, pp. 115–166) | [`src/robust.py`](../../src/robust.py#L181-L360) (`solve_wasserstein_proxy_min_var`), [`src/robust.py`](../../src/robust.py#L573-L707) (`tune_wasserstein_proxy_radius`) | **Proxy, not literal dual reformulation:** dual-norm penalty $-\varepsilon\|w\|_2$ applied only to expected-return constraint; $\Sigma$ unrobustified; adds soft-feasibility slack $s \ge 0$ (`slack_penalty=10.0`). |
| **Blanchet, Chen & Zhou (2022)** | Wasserstein DRMV via RWPI; $\sqrt{\delta}\|w\|_p$ regularizer & $O(n^{-1/2})$ radius scaling (*Mgmt. Sci.* 68(9), pp. 6382–6410) | [`src/robust.py`](../../src/robust.py#L380-L526) (`solve_drmv_regularized_min_variance`), [`src/targets.py`](../../src/targets.py#L43-L130) (`build_alpha_bar`, `build_alpha_bar_paper_reference`, `build_delta_grid_paper_reference`), [`src/selection.py`](../../src/selection.py#L210-L521) (`tune_drmv_regularized_min_variance`) | Uses square-root risk $\|L w\|_2$ instead of variance $w^\top\Sigma w$; $\delta$ chosen by rolling validation composite score rather than pure RWPI quantile; `paper_reference` uses heuristic $\phi_t^{\mathrm{proxy}}$ norm. |
| **Costa & Kwon (2020)** | Markov regime-switching linear factor model feeding probability-weighted $(\mu,\Sigma)$ to single-period MVO (*J. Risk* 22(4), pp. 31–59) | [`src/regime.py`](../../src/regime.py#L83-L490) (`fit_two_state_hmm`, `estimate_mixture_regime_probabilities`, `_combine_regime_state_inputs`, `estimate_regime_conditioned_inputs_hmm/mixture`), [`src/selection.py`](../../src/selection.py#L34-L99), [`src/targets.py`](../../src/targets.py#L133-L167) | Single equal-weight `market_factor` instead of multi-factor linear model; 50/50 blend of weighted sample cov + subset `ledoit_wolf`/`ewma`; uses current filtered/smoothed $\pi_t$ rather than $P^\top \pi_t$; heuristic stress scaling of $\rho_t,\delta_t$. |
| **Li (2023)** | Wasserstein–Kelly in log-return space (Eq. 2.5) & exact convex reformulation (Prop. 2.2, arXiv:2302.13979) | [`src/robust.py`](../../src/robust.py#L777-L870) (`solve_wasserstein_kelly_exact_p2`), [`src/robust.py`](../../src/robust.py#L709-L774) (`solve_log_return_growth_proxy`) | `exact_p2` implements exact $p=2$ reformulation (`rel_entr` + `quad_over_lin`) with `weight_floor >= 1e-8` & `lambda >= 1e-8` for solver stability; `growth_proxy` linearizes log-wealth; kept in appendix branch only. |
| **Hsieh (2024)** | Robust log-optimal portfolio under polyhedral ambiguity via supporting hyperplane LP (*EJOR* 313(3), pp. 1129–1139; cited as "in press, 2023") | **Not implemented** (cited in [`revised_robust_portfolio_paper.tex`](../../revised_robust_portfolio_paper.tex#L62) only) | Conceptual reference alongside Li (2023) for the log-optimal appendix branch; no hyperplane LP solver exists in `src/`. |

---

### Detailed Paper-to-Code Breakdown

#### 1. Markowitz (1952) — Static Mean–Variance & Minimum-Variance Baselines
- **Citation:** H. Markowitz (1952), "Portfolio Selection," *The Journal of Finance*, 7(1), 77–91.
- **Paper Equations / Framework:** Single-period expected return–variance trade-off ($\max_w \mu^\top w - \lambda w^\top \Sigma w$ or $\min_w w^\top \Sigma w$ s.t. $\mu^\top w \ge \rho$, $\mathbf{1}^\top w = 1$, $w \ge 0$).
- **Code Implementation:**
  - `solve_min_variance` ([`src/baselines.py#L61-L102`](../../src/baselines.py#L61-L102); paper Eqs. at [`revised_robust_portfolio_paper.tex#L122-L127`](../../revised_robust_portfolio_paper.tex#L122-L127)): minimizes `cp.quad_form(w, ensure_psd(covariance))` subject to simplex, box bounds `(0.0, 0.25)`, and optional `mu @ w >= target_return`.
  - `solve_mean_variance` ([`src/baselines.py#L105-L143`](../../src/baselines.py#L105-L143); paper Eqs. at [`revised_robust_portfolio_paper.tex#L117-L121`](../../revised_robust_portfolio_paper.tex#L117-L121)): maximizes `mu @ w - risk_aversion * cp.quad_form(w, ensure_psd(covariance))`.
- **Documented Approximations:**
  1. Uses trailing 756-day sample mean (`estimate_expected_returns`, `src/baselines.py:44-45`) and sample or Ledoit–Wolf covariance (`estimate_covariance`, `src/baselines.py:16-41`) without Bayesian or shrinkage mean adjustments.
  2. Adds an L1 turnover penalty `turnover_penalty * ||w - w_prev||_1` inside the CVXPY objective (`src/baselines.py:78-79, 122-123`).
  3. **Inconsistency in saved CLI run:** `scripts/run_backtest.py:56-59` runs `sample_mean_variance` with `bounds=(0.0, 0.35)` and `risk_aversion=4.0`, whereas all other strategies use `bounds=(0.0, 0.25)`. No risk-free/T-bill asset is included (`sum(w) == 1.0`).

#### 2. Mohajerin Esfahani & Kuhn (2018) — Wasserstein DRO Conceptual Template & Proxy Allocator
- **Citation:** P. Mohajerin Esfahani and D. Kuhn (2018), "Data-driven distributionally robust optimization using the Wasserstein metric: performance guarantees and tractable reformulations," *Mathematical Programming*, 171, 115–166 (online 2017).
- **Paper Equations / Framework:** Defines the type-1 Wasserstein ball $\mathbb{B}_\varepsilon(\widehat{P}_N)$ around the empirical distribution $\widehat{P}_N$. **Theorem 4.2** (and **Theorem 6.1** for separable loss functions) establishes that $\sup_{Q \in \mathbb{B}_\varepsilon(\widehat{P}_N)} \mathbb{E}_Q[f(\xi)]$ reduces via optimal-transport duality and convex conjugacy to a finite-dimensional convex program governed by the dual norm $\|\cdot\|_*$ of the ground metric.
- **Code Implementation:**
  - `solve_wasserstein_proxy_min_var` ([`src/robust.py#L181-L360`](../../src/robust.py#L181-L360); paper Eqs. at [`revised_robust_portfolio_paper.tex#L129-L140`](../../revised_robust_portfolio_paper.tex#L129-L140)):
    $$\min_{w, s, r} \; \|L_t w\|_2^2 + \lambda_s s + \lambda_\tau \|w - w_{t-1}\|_1 \quad \text{s.t.} \quad \mathbf{1}^\top w = 1,\; 0 \le w \le 0.25,\; \|w\|_2 \le r,\; \widehat{\mu}_t^\top w - \varepsilon_t r + s \ge \rho_t,\; s \ge 0.$$
  - `tune_wasserstein_proxy_radius` ([`src/robust.py#L573-L707`](../../src/robust.py#L573-L707)): selects $\varepsilon_t$ over a grid on the 252-day validation window.
- **Documented Approximations:**
  1. **Not a literal full dual reformulation:** As `src/robust.py:206-207` and `revised_robust_portfolio_paper.tex:56` explicitly note, the dual-norm penalty $-\varepsilon \|w\|_2$ is applied *only* to the expected-return constraint ($\hat{\mu}^\top w - \varepsilon \|w\|_2$), leaving the covariance matrix $\widehat{\Sigma}_t = L_t^\top L_t$ unrobustified.
  2. **Soft-feasibility slack:** Adds $s \ge 0$ with `slack_penalty=10.0` (`allow_slack=True` by default) to prevent infeasibility when $\varepsilon_t \|w\|_2$ exceeds $\hat{\mu}_t^\top w - \rho_t$. Only when $\varepsilon = 0$ and `allow_slack=False` does it reduce exactly to `solve_min_variance` (`src/robust.py:224-249`).

#### 3. Blanchet, Chen & Zhou (2022) — Regularized DRMV & Ambiguity Calibration
- **Citation:** J. Blanchet, L. Chen, and X. Y. Zhou (2022), "Distributionally Robust Mean-Variance Portfolio Selection with Wasserstein Distances," *Management Science*, 68(9), 6382–6410 (online 2021).
- **Paper Equations / Framework:** Applies Robust Wasserstein Profile Inference (RWPI) to mean–variance selection over a Wasserstein ball of radius $\delta$. Proves that the worst-case MV problem reduces to an empirical risk minimization with an explicit norm regularizer $\sqrt{\delta}\|w\|_p$ and a robustified return floor, with data-driven radius scaling at $O(n^{-1/2})$ (or $\delta \propto n^{-1}$ in squared-distance convention).
- **Code Implementation:**
  - `solve_drmv_regularized_min_variance` ([`src/robust.py#L380-L526`](../../src/robust.py#L380-L526); paper Eqs. `\eqref{eq:drmv_obj}`–`\eqref{eq:drmv_con}` at [`revised_robust_portfolio_paper.tex#L141-L154`](../../revised_robust_portfolio_paper.tex#L141-L154)):
    $$\min_w \; \|L_t w\|_2 + \sqrt{\delta_t}\|w\|_p + \lambda_\tau \|w - w_{t-1}\|_1 \quad \text{s.t.} \quad \mathbf{1}^\top w = 1,\; 0 \le w \le 0.25,\; \widehat{\mu}_t^\top w \ge \bar{\alpha}_t + \sqrt{\delta_t}\|w\|_p.$$
  - `build_alpha_bar` ([`src/targets.py#L43-L69`](../../src/targets.py#L43-L69); [`tex#L157`](../../revised_robust_portfolio_paper.tex#L157)): practical mode sets $\bar{\alpha}_t = \rho_t - c_\alpha \sqrt{\delta_t}$.
  - `build_alpha_bar_paper_reference` ([`src/targets.py#L72-L93`](../../src/targets.py#L72-L93); [`tex#L161`](../../revised_robust_portfolio_paper.tex#L161)): paper-reference mode sets $\bar{\alpha}_t = \rho_t - c_\alpha \sqrt{\delta_t}\|\phi_t^{\mathrm{proxy}}\|_p$, where $\phi_t^{\mathrm{proxy}}$ is `previous_weights` or `inverse_volatility_weight` (`src/selection.py:287-292`).
  - `build_delta_grid_paper_reference` ([`src/targets.py#L96-L130`](../../src/targets.py#L96-L130); [`tex#L163`](../../revised_robust_portfolio_paper.tex#L163)): augments the base grid with $(m \cdot \text{scale} / \sqrt{N_{\text{train}}})^2$ for $m \in \{0.05, 0.10, 0.25, 0.50, 1.0\}$.
  - `tune_drmv_regularized_min_variance` ([`src/selection.py#L210-L521`](../../src/selection.py#L210-L521)): jointly tunes $\delta$, $c_\alpha$, and covariance method on the validation window using `_resolve_objective_penalty_weights` (`src/selection.py:102-142`).
- **Documented Approximations:**
  1. Minimizes square-root portfolio volatility $\|L_t w\|_2$ rather than variance $w^\top \widehat{\Sigma}_t w$ so that volatility and $\sqrt{\delta_t}\|w\|_p$ share the same return-scale units.
  2. $\delta_t$ is chosen via rolling validation composite score (Sharpe minus penalties for turnover, risk gap, drawdown, concentration, perturbation sensitivity, data corruption, and stressed-period loss) rather than solving the paper's asymptotic RWPI quantile equation directly.
  3. $\phi_t^{\mathrm{proxy}}$ in `paper_reference` mode is a heuristic reference portfolio (`previous_weights` or `inverse_volatility_weight`) rather than the paper's exact unconstrained/constrained oracle weight vector.

#### 4. Costa & Kwon (2020) — Regime-Switching Factor Model & Input Conditioning
- **Citation:** G. Costa and R. H. Kwon (2020), "A regime-switching factor model for mean–variance optimization," *Journal of Risk*, 22(4), 31–59, DOI `10.21314/JOR.2020.432`.
- **Paper Equations / Framework:** Integrates a Markov regime-switching process into a linear factor model ($R_t = \alpha_{s_t} + B_{s_t} f_t + \epsilon_t$) to compute regime-dependent, probability-weighted expected returns and covariance matrices, keeping the downstream single-period MVO convex and tractable.
- **Code Implementation:**
  - **HMM Engine:** `fit_two_state_hmm` ([`src/regime.py#L152-L190`](../../src/regime.py#L152-L190); [`tex#L170-L176`](../../revised_robust_portfolio_paper.tex#L170-L176)) fits `statsmodels` `MarkovRegression(k_regimes=2, trend="c", switching_variance=True)` on `market_factor`; `infer_filtered_regime_probs` (`L192-L203`) and `infer_smoothed_regime_probs` (`L205-L216`) extract marginal state probabilities; `estimate_regime_conditioned_inputs_hmm` (`L384-L490`) uses smoothed probabilities for historical state moment estimation and filtered probabilities for current state mixing (with automatic fallback to mixture on convergence failure).
  - **Mixture Engine:** `estimate_mixture_regime_probabilities` ([`src/regime.py#L83-L128`](../../src/regime.py#L83-L128)) fits a 2-component `GaussianMixture` on `[market_factor, |market_factor|]`; `estimate_regime_conditioned_inputs_mixture` (`L302-L382`) builds mixture moments.
  - **Moment Aggregation:** `_combine_regime_state_inputs` ([`src/regime.py#L282-L299`](../../src/regime.py#L282-L299)) computes the exact law of total covariance: $\bar{\mu} = \sum_k \pi_k \mu_k$ and $\Sigma_{\text{mix}} = \sum_k \pi_k \bigl(\Sigma_k + (\mu_k - \bar{\mu})(\mu_k - \bar{\mu})^\top\bigr)$.
  - **DRMV Bridge:** `prepare_regime_conditioned_inputs` ([`src/selection.py#L34-L77`](../../src/selection.py#L34-L77)), `build_regime_search_overrides` ([`src/selection.py#L79-L99`](../../src/selection.py#L79-L99)), and `build_regime_conditioned_target_params` ([`src/targets.py#L133-L167`](../../src/targets.py#L133-L167); [`tex#L179-L182`](../../revised_robust_portfolio_paper.tex#L179-L182)).
- **Documented Approximations:**
  1. **No multi-factor linear structure:** Fits the 2-state Markov regression / GMM solely on an equal-weight `market_factor` (`train_returns.mean(axis=1)`), then estimates asset moments directly by probability-weighted averages rather than through factor loadings $B_{s_t} \Sigma_{f,s_t} B_{s_t}^\top + D_{s_t}$.
  2. **Blended state covariances:** `estimate_regime_conditioned_covariance` (`src/regime.py:240-279`) blends 50% probability-weighted sample covariance with 50% `ledoit_wolf` (calm) or `ewma` (stressed) computed on the top-40% probability-weight subset.
  3. **Current vs. predicted probabilities:** Mixes state moments using current filtered/smoothed $\pi_t$ rather than one-step-ahead transition-predicted probabilities $P^\top \pi_t$, and adds heuristic `probability_temperature` sharpening and `stress_activation` scaling of $\rho_t, \delta_t$.

#### 5. Li (2023) — Wasserstein–Kelly Growth Optimization (Appendix Branch)
- **Citation:** J. Y.-M. Li (2023), "Wasserstein-Kelly Portfolios: A Robust Data-Driven Solution to Optimize Portfolio Growth," arXiv:2302.13979.
- **Paper Equations / Framework:** Formulates growth-optimal allocation in asset **log-return** space $r_j \in \mathbb{R}^n$:
  $$\text{Eq. (2.5):} \quad \max_{w \in \mathcal{W}} \inf_{F_r \in W_p(\widehat{F}_N, \varepsilon)} \mathbb{E}_{F_r}\bigl[\log(w^\top e^{r})\bigr].$$
  **Proposition 2.2** derives an exact finite-dimensional convex reformulation via optimal-transport duality and convex conjugates.
- **Code Implementation:**
  - `solve_wasserstein_kelly_exact_p2` ([`src/robust.py#L777-L870`](../../src/robust.py#L777-L870); [`tex#L185-L191`](../../revised_robust_portfolio_paper.tex#L185-L191)): implements the exact $p=2$ Euclidean Wasserstein–Kelly convex program using auxiliary variables $v^{(j)} \ge 0$, dual $\lambda \ge 0$, relative entropy `-cp.sum(cp.rel_entr(v[j, :], w))`, and quadratic transport penalty `0.25 * cp.quad_over_lin(v[j, :], lambda_var)`.
  - `solve_log_return_growth_proxy` ([`src/robust.py#L709-L774`](../../src/robust.py#L709-L774)): simplified proxy maximizing $\hat{\mu}_{\log}^\top w - \varepsilon \|w\|_2 - \gamma w^\top \Sigma_{\log} w$.
- **Documented Approximations:**
  1. `solve_wasserstein_kelly_exact_p2` imposes `weight_floor = max(lower_bound, 1e-8)` (`L808`) and `lambda_var >= 1e-8` (`L826`) to avoid `rel_entr` / `quad_over_lin` singularities, and falls back to `solve_log_return_growth_proxy` if SCS fails (`L832-L848`).
  2. `solve_log_return_growth_proxy` linearizes $\log(w^\top e^r) \approx r^\top w$ and adds an ad-hoc variance penalty $\gamma w^\top \Sigma_{\log} w$.
  3. Neither function is wired into `scripts/run_backtest.py` (`tex:62, 191`).

#### 6. Hsieh (2024) — Robust Log-Optimal Portfolio via Supporting Hyperplanes
- **Citation:** C.-H. Hsieh (2024), "On solving robust log-optimal portfolio: A supporting hyperplane approximation approach," *European Journal of Operational Research*, 313(3), 1129–1139, DOI `10.1016/j.ejor.2023.09.040` (cited as "in press, 2023" in `tex:342-345`).
- **Paper Equations / Framework:** Replaces the nonlinear log-growth objective under polyhedral distributional ambiguity sets with piecewise-linear supporting hyperplanes, reducing the robust log-optimal problem to a tractable robust linear program (LP) with explicit approximation error bounds.
- **Code Implementation:** **Not implemented** anywhere in `src/`. Cited solely in [`revised_robust_portfolio_paper.tex#L62`](../../revised_robust_portfolio_paper.tex#L62) as related literature for the log-optimal appendix branch.

---

## 2. Synthesis of Online Empirical & Methodological Literature

### Summary Comparison Table

| Reference | Instruments | Method | Sample | Costs Modeled | Main Result | Transferability to Long-Only USD ETFs |
| --- | --- | --- | --- | --- | --- | --- |
| **DeMiguel, Garlappi & Uppal (2009)** (*RFS* 22(5)) | 7 empirical datasets (FF size/BM, industry sectors, country indices, etc.) | 14 portfolio models vs. $1/N$ over $M=60, 120$-mo rolling windows | ~1963–2004 (varies by dataset) | Turnover reported; break-even cost analysis | No optimized model consistently beats $1/N$ OOS on Sharpe, CER, or turnover | **High:** Essential benchmark control; $N=12$ ETFs still suffers mean-estimation error |
| **Ledoit & Wolf (2004)** (*JMVA* 88(2)) | Simulated & empirical equity covariance matrices ($p$ large vs. $n$) | Linear shrinkage $\hat{\Sigma} = \delta mI + (1-\delta)S$ minimizing Frobenius risk | Asymptotic $p/n \to c$; empirical equity tests | N/A (estimator paper) | Closed-form, well-conditioned PSD covariance even when $p > n$ | **High:** Already in `src/covariance.py`; low-cost variance-stabilizing baseline |
| **Moskowitz, Ooi & Pedersen (2012)** (*JFE* 104(2)) | 58 liquid futures/forwards (24 commodities, 12 FX, 9 equity indices, 13 bonds) | 12-mo excess-return sign $\times$ inverse-vol sizing, monthly rebalance | 1985–2009 | Futures bid-ask/roll costs discussed; net alpha positive | Positive TSMOM in all 58 contracts; strong crisis alpha, low factor beta | **Moderate–High (Test):** Directionally transfers, but long-only ETFs lose short side & leverage |
| **Moreira & Muir (2017)** (*JF* 72(4)) | US market & equity factors (Mkt, SMB, HML, Mom, etc.) | Scale exposure $c / \hat{\sigma}_{t-1}^2$ using prior-month realized variance | 1926–2015 (US equity); shorter for factors | Break-even / turnover checks | Large in-sample spanning alphas & higher Sharpe for vol-managed factors | **Low:** Requires leverage ($>100\%$ in calm regimes) & in-sample scaling constant $c$ |
| **Cederburg et al. (2020)** (*JFE* 138(1)) | US market + 103 equity anomalies | Out-of-sample recursive volatility scaling vs. unmanaged buy-and-hold | 1926–2017 / anomaly-specific | Direct OOS comparison + CER | OOS real-time vol scaling fails to beat unmanaged portfolios due to parameter instability | **High (Cautionary):** Warns against ad-hoc vol targeting in long-only ETFs |
| **Koijen, Moskowitz, Pedersen & Vrugt (2018)** (*JFE* 127(2)) | Global equities, bonds, FX, commodities, US Treasuries, credit, equity index options | Long high-carry / short low-carry, vol-weighted across 7 asset classes | ~1971–2013/2016 (varies by class) | Futures/FX transaction costs | Individual class Sharpe 0.6–0.9; diversified multi-asset carry Sharpe ~1.5 | **Low:** Relies on shorting, leverage, and derivative/FX carry signals unavailable in 12 long-only ETFs |
| **Bailey & López de Prado (2014)** (*JPM* 40(5)) | Statistical / simulation framework for backtest trials | Deflated Sharpe Ratio (DSR): PSR with skewness/kurtosis & $N$-trial $\text{SR}^*$ hurdle | N/A (methodological) | Net Sharpe input | Corrects Sharpe inflation from multiple testing ($N$ trials) & non-normality | **High:** Already in `src/evaluation.py`; mandatory overfitting guard |
| **Arnott, Harvey & Markowitz (2019)** (*JFDS* 1(1)) | Methodological protocol for ML/quant backtesting | 7-step research protocol (ex-ante theory, trial log, PIT data, costs, multiple-testing) | N/A (methodological) | Emphasizes realistic spreads, impact, financing | Prevents data mining by freezing rules & logging all trials before testing | **High:** Directly governs Phase 2–3 experiment design & trial logging |

---

### Detailed Literature Summaries

1. **DeMiguel, Garlappi & Uppal (2009)** — *"Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio Strategy?"*, *Review of Financial Studies* 22(5), 1915–1953.
   - **Instruments & Sample:** Seven empirical datasets (primarily Ken French's U.S. equity size/book-to-market, industry, and international country portfolios) evaluated over rolling windows of $M = 60$ and $M = 120$ months.
   - **Method & Costs:** Compares 14 allocators (sample MV, constrained MV, Bayes–Stein, Jagannathan–Ma, Kan–Zhou three-fund, Garlappi–Uppal–Wang multi-prior, etc.) against naive $1/N$, tracking out-of-sample Sharpe, certainty-equivalent return (CER), and turnover.
   - **Main Result:** None of the 14 optimized models consistently outperforms $1/N$ out-of-sample because mean-return estimation error overwhelms theoretical efficiency gains (requiring thousands of months of data for sample MV to beat $1/N$).
   - **Transferability:** Directly supports keeping `equal_weight` and `inverse_vol` as primary controls in our 12-ETF universe, where 756-day (~3-year) rolling windows are far too short for unconstrained sample $\hat{\mu}$ estimation.

2. **Ledoit & Wolf (2004)** — *"A well-conditioned estimator for large-dimensional covariance matrices"*, *Journal of Multivariate Analysis* 88(2), 365–411.
   - **Instruments & Sample:** Asymptotic ($p/n \to c$) and finite-sample covariance estimation for multi-asset return panels.
   - **Method & Costs:** Derives an analytically optimal linear shrinkage estimator $\widehat{\Sigma}_{\text{LW}} = \delta m I + (1 - \delta) S$ toward a scaled identity target $m I$ under Frobenius loss, requiring zero tuning parameters.
   - **Main Result:** Guarantees a positive-definite, well-conditioned covariance matrix even when $p > n$, reducing extreme eigenvalue dispersion.
   - **Transferability:** Already implemented via `sklearn.covariance.LedoitWolf` in `src/covariance.py:15-20`. Note that with $N=12$ ETFs and $T=756$ daily observations ($p/n \approx 0.016$), the sample covariance is already well-conditioned—explaining why `sample_min_var` (5.12%) and `shrinkage_min_var` (5.11%) were virtually identical in `outputs/cli_run/summary.csv`.

3. **Moskowitz, Ooi & Pedersen (2012)** — *"Time series momentum"*, *Journal of Financial Economics* 104(2), 228–250.
   - **Instruments & Sample:** 58 liquid futures and forward contracts across 4 asset classes (equity indices, sovereign bonds, currencies, commodities) from 1985 to 2009.
   - **Method & Costs:** Long/short each instrument based on the sign of its trailing 12-month excess return, sized inversely to ex-ante volatility ($\propto 1/\hat{\sigma}_t$), rebalanced monthly. Evaluates net of futures transaction costs.
   - **Main Result:** Positive time-series momentum in every one of the 58 contracts; diversified TSMOM delivers strong positive alpha with low exposure to standard asset-pricing factors and positive convexity ("crisis alpha") during equity drawdowns.
   - **Transferability:** **High conceptual fit, partial structural transfer.** A long-only USD ETF adaptation replaces short positions with **cash / short T-bills** when trailing 12-month total return is negative. Losing the short leg removes direct crisis-short gains, making empirical testing of the long-only ETF adaptation (the 2×2 design) essential.

4. **Moreira & Muir (2017)** — *"Volatility-Managed Portfolios"*, *Journal of Finance* 72(4), 1611–1644.
   - **Instruments & Sample:** U.S. equity market and major equity factors (Mkt, SMB, HML, Mom, ROE, IA) from 1926–2015.
   - **Method & Costs:** Scales portfolio exposure inversely to prior-month realized variance ($w_t = c / \hat{\sigma}_{t-1}^2$), where $c$ is calibrated to match unconditional volatility.
   - **Main Result:** Generates large positive spanning-regression alphas and higher Sharpe ratios because volatility spikes do not coincide with proportional increases in expected returns.
   - **Transferability:** **Low.** The strategy relies on substantial leverage ($>100\%$ weight) during low-volatility regimes, which is prohibited under Jean's no-leverage mandate.

5. **Cederburg, O'Doherty, Wang & Yan (2020)** — *"On the performance of volatility-managed portfolios"*, *Journal of Financial Economics* 138(1), 95–117.
   - **Instruments & Sample:** U.S. market factor plus 103 equity anomalies (1926–2017 / anomaly samples).
   - **Method & Costs:** Tests strictly out-of-sample, real-time recursive volatility scaling against unmanaged portfolios on Sharpe ratio and CER.
   - **Main Result:** Confirms Moreira & Muir's in-sample spanning alphas, but finds that **out-of-sample volatility-managed portfolios do not systematically outperform unmanaged portfolios** due to structural instability in the scaling parameter $c$ and real-time estimation error.
   - **Transferability:** **High cautionary value.** Directly argues against adding dynamic volatility targeting to a no-leverage ETF portfolio.

6. **Koijen, Moskowitz, Pedersen & Vrugt (2018)** — *"Carry"*, *Journal of Financial Economics* 127(2), 197–225.
   - **Instruments & Sample:** 7 asset classes (global equities, global bonds, FX, commodities, U.S. Treasuries, credit, equity index options) spanning ~1971–2013/2016.
   - **Method & Costs:** Zero-cost long–short portfolios (long high-carry, short low-carry) volatility-weighted across asset classes.
   - **Main Result:** Individual asset-class carry Sharpe ratios of 0.6–0.9; diversified multi-asset carry Sharpe of ~1.5.
   - **Transferability:** **Low.** Requires shorting, leverage, and asset-specific carry observables (FX forward points, futures roll yield, option implied-realized variance) that cannot be cleanly implemented in a 12-ETF long-only USD mandate.

7. **Bailey & López de Prado (2014)** — *"The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality"*, *Journal of Portfolio Management* 40(5), 94–107.
   - **Method & Equations:** Extends the Probabilistic Sharpe Ratio (PSR) by replacing the zero benchmark with the expected maximum Sharpe $\text{SR}^*$ across $N$ independent trials, and adjusting the Sharpe standard error for sample skewness ($\gamma_3$) and kurtosis ($\gamma_4$):
     $$\text{DSR} = Z\left(\frac{(\widehat{\text{SR}} - \text{SR}^*)\sqrt{T - 1}}{\sqrt{1 - \gamma_3 \widehat{\text{SR}} + \frac{\gamma_4 - 1}{4}\widehat{\text{SR}}^2}}\right).$$
   - **Transferability:** **High.** Already implemented in [`src/evaluation.py#L126-L163`](../../src/evaluation.py#L126-L163) (`probabilistic_sharpe_ratio`, `expected_max_sharpe`, `deflated_sharpe_ratio`) and essential for evaluating multi-variant ETF experiments.

8. **Arnott, Harvey & Markowitz (2019)** — *"A Backtesting Protocol in the Era of Machine Learning"*, *The Journal of Financial Data Science* 1(1), 64–74.
   - **Method:** Prescribes a 7-step backtesting discipline: (1) ex-ante economic rationale, (2) pre-specified rules and complete trial logging, (3) clean point-in-time data without survivorship/look-ahead bias, (4) realistic transaction/financing costs, (5) structural constraints against overfitting given scarce financial observations, (6) multiple-testing correction (e.g., DSR), and (7) pre-committed acceptance criteria.
   - **Transferability:** **High.** Directly underpins freezing the 2×2 experiment specification, enforcing a 1-day execution lag, and logging all trials in Phase 3.

---

## 3. Recommendations for the Next Experiment Phase (Under Jean's Mandate)

| Candidate Signal / Allocator | Recommendation | Rationale Under Long-Only USD ETF Mandate |
| --- | --- | --- |
| **12-Month Time-Series Momentum (Trend)** | **TEST (Primary Signal)** | Strongest cross-asset empirical evidence (Moskowitz et al. 2012) and natural drawdown control via moving ineligible assets to short T-bills. Requires zero leverage or shorting, though losing the short side must be tested empirically in the frozen 2×2 design. |
| **Covariance Shrinkage (Ledoit–Wolf 2004)** | **INCLUDE (Baseline / Covariance Engine)** | Parameter-free, well-conditioned, and already implemented in `src/covariance.py`. Serves as a clean low-variance control alongside equal-weight and inverse-volatility, even though $p/n$ is small ($12/756$). |
| **Volatility Targeting / Scaling** | **DEFER (Exclude from Core 2×2)** | Moreira & Muir (2017) requires leverage ($>100\%$) in calm regimes, and Cederburg et al. (2020) shows real-time OOS scaling suffers parameter instability. In a long-only unlevered mandate, scaling only de-risks into cash, overlapping with trend filtering while dragging CAGR below 10%. |
| **Cross-Asset Carry** | **EXCLUDE / DEFER** | Koijen et al. (2018) depends on long–short futures/FX/options and asset-class carry observables that do not transfer cleanly to a 12-ETF long-only USD basket. |
| **Kelly / Log-Optimal Growth (Li 2023; Hsieh 2024)** | **EXCLUDE from Main Ranking (Appendix Only)** | Maximizing expected log-growth without a tight drawdown/volatility constraint produces unacceptably high concentration and drawdowns for a drawdown-constrained mandate. Keep `solve_wasserstein_kelly_exact_p2` in the appendix unless Jean explicitly prioritizes growth over drawdown. |

---

## 4. Source Access Gaps & Limitations

1. **Full-text paywalls on online journal articles:** Markowitz (1952), Mohajerin Esfahani & Kuhn (2018), Blanchet, Chen & Zhou (2022), Costa & Kwon (2020), Hsieh (2024), DeMiguel et al. (2009), Moskowitz et al. (2012), Moreira & Muir (2017), Cederburg et al. (2020), Koijen et al. (2018), and Arnott et al. (2019) were synthesized from `research-plan.md`, `revised_robust_portfolio_paper.tex`, and online bibliographic/abstract/technical summaries rather than full-text PDFs in the workspace. Exact sub-section/page citations inside paywalled PDFs beyond journal pagination and verified theorem numbers are not claimed.
2. **Local Google Drive reading shortlist (`G:\My Drive\books to read\quant 全家桶`):** Out of scope for Issue #2 (handled separately under Issue #3) and not accessed here.
