# Cited Research Note: Feasibility Evaluation of Jean's 10% Net Return Mandate under Distribution Shift

**Decision Question:** *Is there an implementable, long-only, unlevered U.S. ETF + cash strategy with credible evidence of earning roughly 10% annualized USD net return after trading costs at an acceptable maximum drawdown (10%, 15%, or 20% illustrative ceilings)?*  
**Primary Verdict:** **NO-GO for the joint 10% net USD CAGR + ≤20% maximum drawdown mandate under long-only, unlevered ETFs + cash.** Zero strategies across the frozen 2×2 experiment, all 4 external benchmarks, the vol-matched passive `30/20/50` control, the audited Phase 1 baseline suite, and all 168 Phase 3 sensitivity/control runs (`258` total logged trials) clear both thresholds on either `2016–2025` or `2007–2015`.  
**Executive Decision Memo:** [jean_feasibility_memo.md](jean_feasibility_memo.md)

---

## 1. Synthesis of Upstream Research Deliverables

This master research note synthesizes and updates all four gated upstream artifacts required by `research-plan.md`:

| Deliverable | Tracked Path | Key Verified Takeaway |
| :--- | :--- | :--- |
| **Phase 1 Baseline Audit & Equal-Footing Reproduction** | [phase1_baseline_audit.md](phase1_baseline_audit.md) | Reproduced `outputs/cli_run/summary.csv` to machine/solver precision (`<= 2.55e-8` across all 10 non-HMM strategies). Proved that `sample_mean_variance`'s headline **13.48% CAGR** (`-30.02%` MDD) was a joint bug: a hardcoded **35% cap** (vs. 25%) plus a **99.17% trade-skip freeze** into `35% SPY / 35% QQQ / 15% VNQ / 15% TLT` (`0.99999994` correlation with a static 35/35/15/15 portfolio, `0.71 bps/yr` TE). Under equal 25% caps, drifted holdings, 1-day execution lag, bands off, and dated T-bill cash-excess Sharpe, `sample_mean_variance` falls to **11.24% CAGR / -28.79% MDD** (`0.670` SR), while all strategies inside `-20%` MDD deliver only **5.72%–7.46% CAGR**. |
| **Phase 2A Paper-to-Code Map & Online Literature Synthesis** | [phase2a_literature_and_code_map.md](phase2a_literature_and_code_map.md) | Mapped all six references cited in `revised_robust_portfolio_paper.tex` (`Markowitz 1952`, `Mohajerin Esfahani & Kuhn 2018`, `Blanchet, Chen & Zhou 2022`, `Costa & Kwon 2020`, `Li 2023`, `Hsieh 2024`) directly to `src/baselines.py`, `src/robust.py`, `src/selection.py`, `src/targets.py`, and `src/regime.py`, flagging heuristic approximations (`solve_wasserstein_proxy_min_var` is mean-only; `DRMV` uses rolling validation grid search rather than Theorem 2 RWPI calibration; `Hsieh 2024` is not implemented). Triaged candidates: **GO** for 12-month long-only ETF trend (Moskowitz, Ooi & Pedersen 2012) and Ledoit-Wolf / DRMV covariance control (Ledoit & Wolf 2004; DeMiguel et al. 2009); **NO-GO** for volatility targeting (Cederburg et al. 2020), cross-asset carry (Koijen et al. 2018), and Wasserstein-Kelly growth (Li 2023) under an unlevered drawdown-constrained ETF mandate. |
| **Phase 2B Local Drive Library Reading Log** | [phase2b_local_drive_reading_log.md](phase2b_local_drive_reading_log.md) | Audited all six shortlisted works on `G:\My Drive\books to read\quant 全家桶`: Carver (*Systematic Trading*, 2015, Ch. 14 pp. 228–230: unlevered diversified equity/bond ETFs cap achievable vol near ~`7.5%`), Chan (*Quantitative Trading*, 1e 2009 & 2e 2021, Ch. 3 pp. 60–67: MinTRL `681–2,739` days, Example 3.6 truncation invariance test), GF Securities (2017, ellipsoidal uncertainty sets on 6 indices), Huatai Securities (2019, CSCV PBO showing `57%–83%` overfitting on swept MA rules), Grinold & Kahn (*Active Portfolio Management*, 2e, Ch. 14 Table 14-1: long-only + caps compress IC by ~`72%`; Ch. 17 p. 651: $\text{SE}(\text{IR}) \approx 1/\sqrt{Y}$), and Bohai Securities (2016, futures short-side crisis alpha does not transfer directly to long-only ETFs). |
| **Frozen Experiment Specification & Data Lock** | [frozen_experiment_spec.md](frozen_experiment_spec.md) | Pre-registered the exact 2×2 matrix (`always_eligible` vs. `trend_12m` × `capped_iv` vs. `drmv`), 4 external benchmarks (`cash_tbill`, `equal_weight`, `shrinkage_min_var`, `static_60_40`), total-portfolio 25% cap with T-bill cash residual, disabled `no_trade_band_l1`, 1-day lag, 5 bps one-way cost, point-in-time `504d` universe rule, locked `2003–2025` dataset (`data/frozen_2007_2025/`), 19-column `trial_log` schema, and $H_1 / H_2 / H_3$ go/no-go rules *before* touching `2007–2015`. |

---

## 2. Benchmark-Relative Results Across Regimes (Frozen 2×2 Experiment)

All eight strategies ran under identical realistic mechanics (`configs/frozen_2x2_2016_2025.yaml` and `configs/frozen_2x2_2007_2015.yaml`: drifted daily holdings, 1-day execution lag, `no_trade_band_l1 = full_rebalance_band_l1 = 0.0`, 5 bps one-way linear cost, 25% total-portfolio cap on all 2×2 candidates and `shrinkage_min_var`, dated 3-month T-bill cash sleeve, and point-in-time `min_asset_history_days = 504`). **Chan (2021) Example 3.6 truncation invariance** passed with **`0.0` maximum absolute difference** across both daily returns and weights (`results/phase3_2x2/run_metadata.json`).

### 2.1 Development Window: `2016–2025` (Already Inspected — `2,510` OOS Days, `120` Rebalances, 12 Active ETFs)

Source: `results/phase3_2x2/summary_2016_2025.csv` (`2016-01-08` to `2025-12-31`).

| Strategy | Net CAGR | Max DD (Recov. Days) | Ann. Vol | Cash-Excess SR | 1d / 21d 95% CVaR | Avg Cash | Avg Equity / FI | SPY / IEF $\beta$ | NW Alpha ($p$) | Avg TO (Ann.) | Roll. 3y CAGR $\ge 10\%$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_eligible_capped_iv` | **7.40%** | -19.96% (432d) | 8.54% | 0.620 | -1.24% / -5.73% | 0.0% | 28.2% / 39.4% | 0.41 / 0.61 | +0.15% (0.90) | 3.4% (0.40×) | 13.8% |
| `always_eligible_drmv` | **7.10%** | -19.92% (457d) | 7.98% | 0.623 | -1.17% / -5.33% | 0.0% | 23.4% / 41.1% | 0.35 / 0.69 | +0.75% (0.51) | 1.8% (0.22×) | 14.1% |
| `trend_12m_capped_iv` | **5.36%** | -12.94% (95d) | 5.97% | 0.535 | -0.91% / -3.59% | 32.4% | 22.4% / 21.2% | 0.25 / 0.27 | +0.02% (0.99) | 14.6% (1.75×) | 0.2% |
| `trend_12m_drmv` | **4.85%** | **-10.75% (74d)** | **4.78%** | 0.554 | **-0.73% / -2.82%** | 32.4% | 10.8% / 27.1% | 0.17 / 0.29 | +0.61% (0.60) | 15.9% (1.90×) | 0.0% |
| `cash_tbill` *(Benchmark)* | 2.23% | -0.00% (8d) | 0.16% | 0.000 | 0.00% / 0.00% | 100.0% | 0.0% / 0.0% | 0.00 / 0.00 | 0.00% (1.00) | 0.0% (0.00×) | 0.0% |
| `equal_weight` *(Benchmark)* | 8.84% | -22.14% (84d) | 10.73% | 0.637 | -1.59% / -7.03% | 0.0% | 41.7% / 25.0% | 0.56 / 0.49 | -0.36% (0.78) | 3.2% (0.39×) | 21.5% |
| `shrinkage_min_var` *(Benchmark)* | 5.68% | -17.30% (434d) | 7.06% | 0.504 | -1.06% / -4.81% | 0.0% | 16.9% / 49.3% | 0.32 / 0.60 | -0.29% (0.77) | 1.2% (0.15×) | 1.8% |
| `static_60_40` *(Benchmark)* | **9.78%** | -21.12% (339d) | 10.58% | **0.727** | -1.61% / -6.50% | 0.0% | 60.0% / 40.0% | 0.59 / 0.40 | -0.05% (0.51) | 2.4% (0.29×) | 37.3% |

### 2.2 Out-of-Regime Historical Stress Check: `Apr 2007–Dec 2015` (`2,200` OOS Days, `105` Rebalances, 10→11→12 Point-in-Time ETFs)

Source: `results/phase3_2x2/summary_2007_2015.csv` (`2007-04-10` to `2015-12-31`; **explicitly an out-of-regime bear-market & ZIRP stress check, NOT a blind holdout**).

| Strategy | Net CAGR | Max DD (Recov. Days) | Ann. Vol | Cash-Excess SR | 1d / 21d 95% CVaR | Avg Cash | Avg Equity / FI | SPY / IEF $\beta$ | NW Alpha ($p$) | Avg TO (Ann.) | Roll. 3y CAGR $\ge 10\%$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_eligible_capped_iv` | 5.34% | -23.76% (149d) | 9.17% | 0.551 | -1.35% / -5.96% | 0.0% | 28.0% / 47.0% | 0.44 / 0.55 | -1.32% (0.23) | 3.8% (0.46×) | 30.0% |
| `always_eligible_drmv` | 5.48% | -19.25% (266d) | 7.42% | 0.679 | -1.08% / -5.32% | 0.0% | 21.3% / 51.9% | 0.32 / 0.68 | -1.14% (0.30) | 1.9% (0.23×) | 30.1% |
| `trend_12m_capped_iv` | 4.44% | -6.05% (82d) | 5.51% | 0.714 | -0.85% / -3.06% | 27.7% | 20.2% / 35.9% | 0.16 / 0.33 | +0.91% (0.53) | 11.9% (1.43×) | 0.0% |
| `trend_12m_drmv` | **4.71%** | **-5.60% (84d)** | **4.54%** | **0.913** | **-0.68% / -2.31%** | 27.7% | 13.0% / 42.4% | 0.10 / 0.43 | +1.04% (0.35) | 13.1% (1.57×) | 0.0% |
| `cash_tbill` *(Benchmark)* | 0.57% | 0.00% (0d) | 0.09% | 0.000 | 0.00% / 0.00% | 100.0% | 0.0% / 0.0% | 0.00 / 0.00 | 0.00% (1.00) | 0.0% (0.00×) | 0.0% |
| `equal_weight` *(Benchmark)* | 4.71% | -38.11% (382d) | 14.49% | 0.351 | -2.22% / -8.88% | 0.0% | 43.0% / 25.8% | 0.67 / 0.35 | -2.05% (0.20) | 3.4% (0.41×) | 30.5% |
| `shrinkage_min_var` *(Benchmark)* | 6.39% | -15.95% (215d) | 7.12% | 0.827 | -1.03% / -4.22% | 0.0% | 20.9% / 59.1% | 0.25 / 0.73 | -0.01% (1.00) | 0.7% (0.08×) | 30.7% |
| `static_60_40` *(Benchmark)* | **6.72%** | -31.99% (391d) | 11.76% | 0.564 | -1.77% / -7.15% | 0.0% | 60.0% / 40.0% | 0.59 / 0.40 | -0.09% (0.47) | 2.3% (0.28×) | 68.7% |

*Supplementary Balanced 12-ETF Subwindow (`2011-05-09` to `2015-12-31`, `1,171` OOS days, all 12 ETFs with complete `1,008d` history; `results/phase3_2x2/summary_2011_2015_balanced12.csv`):* `static_60_40` led on CAGR (`9.00%`, `-8.34%` MDD, `1.070` SR), whereas `trend_12m_drmv` posted `3.91%` CAGR, `-5.60%` MDD, `4.05%` vol, and `0.955` SR (vs. `always_eligible_drmv` `4.24%` / `-7.30%` / `0.741` SR and `equal_weight` `3.66%` / `-10.21%` / `0.421` SR). Full Jan 2007–Dec 2015 (`summary_2007_2015_full.csv`, `2,263` days) matches the canonical April 2007 cut closely (`trend_12m_drmv` `4.68%` CAGR, `-5.60%` MDD, `0.903` SR).

### 2.3 Comparable Ex-Ante Risk Passive Control (`passive_30_20_50`: 30% SPY / 20% IEF / 50% T-Bill)

Because `static_60_40` runs ~`2×` the volatility (`10.6%–11.8%`) of the cash-timing trend strategies (`4.5%–6.0%`), `results/phase3_sensitivity/risk_matched_passive_benchmark.csv` adds a **vol-matched passive control** `passive_30_20_50` (`30% SPY / 20% IEF / 50% T-bill`, monthly rebalanced under identical drifted holdings, 1-day lag, 5 bps cost, and 0% no-trade band; logged in `trial_log.csv`):

| Window | Strategy | Net CAGR | Ann. Vol | Cash-Excess SR | Max DD (Recov.) | 1d / 21d 95% CVaR | Avg Cash | Avg TO (Ann.) | Key Crisis Return / MDD |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2016–2025` | **`passive_30_20_50`** *(Vol-Matched Passive)* | **6.05%** | **5.25%** | **0.724** | **-10.44%** (281d) | -0.79% / -3.19% | 50.0% | 1.4% (0.16×) | COVID `-9.53% / -9.66%`; 2022 `-10.17% / -10.16%` |
| `2016–2025` | `trend_12m_drmv` | 4.85% | 4.78% | 0.554 | -10.75% (**74d**) | **-0.73% / -2.82%** | 32.4% | 15.9% (1.90×) | COVID `-8.16% / -10.75%`; 2022 **`-2.01% / -4.51%`** |
| `2016–2025` | `trend_12m_capped_iv` | 5.36% | 5.97% | 0.535 | -12.94% (95d) | -0.91% / -3.59% | 32.4% | 14.6% (1.75×) | COVID `-11.31% / -12.94%`; 2022 `-4.30% / -5.24%` |
| `2007–2015` | **`passive_30_20_50`** *(Vol-Matched Passive)* | 3.75% | 5.82% | 0.564 | -16.45% (262d) | -0.88% / -3.56% | 50.0% | 1.3% (0.15×) | GFC `-16.00% / -16.45%` |
| `2007–2015` | `trend_12m_drmv` | **4.71%** | **4.54%** | **0.913** | **-5.60%** (**84d**) | **-0.68% / -2.31%** | 27.7% | 13.1% (1.57×) | GFC **`+0.19% / -5.04%`** |
| `2007–2015` | `trend_12m_capped_iv` | 4.44% | 5.51% | 0.714 | -6.05% (82d) | -0.85% / -3.06% | 27.7% | 11.9% (1.43×) | GFC `-2.22% / -5.85%` |

**Crucial Risk-Matched Takeaway:** Holding volatility constant near `~5%`, static **`passive_30_20_50` outperformed both `trend_12m_drmv` and `trend_12m_capped_iv` on net CAGR, MDD, and Sharpe in `2016–2025`** (`6.05% / -10.44% / 0.724` vs. `4.85% / -10.75% / 0.554`) at less than one-tenth the turnover. Active 12-month trend rotation earned its keep specifically during **protracted bear/rate-shock crises** — cutting 2022 drawdown by more than half (`-4.51%` vs. `-10.16%`), cutting GFC drawdown by over two-thirds (`-5.04%` vs. `-16.45%`), and slashing recovery time (`74d–84d` vs. `262d–281d`) — though none of the paired differences vs. `passive_30_20_50` are statistically significant at 5% (Section 3.1).

### 2.4 Empirical Return/Drawdown Frontier & Benchmark-Relative Paths

![Empirical Net Return vs. Maximum Drawdown Frontier](figures/return_drawdown_frontier.png)

![Benchmark-Relative Net Wealth Growth and Underwater Drawdowns](figures/benchmark_relative_wealth_and_drawdowns.png)

**Core Economic Finding (Why the Target Box is Empty):**
1. **Unlevered Volatility Ceiling & Cash Drag (Carver Ch. 14 pp. 229–230):** Diversifying across 12 cross-asset ETFs under a 25% cap holds always-invested volatility to `7.1%–9.2%`, and adding the 12-month trend cash sleeve (`27.7%–32.4%` average T-bill weight) compresses volatility further to **`4.54%–5.97%`**. Reaching 10% nominal CAGR at `4.8%` vol above a `0.6%–2.2%` risk-free rate would require a sustained net Sharpe ratio of **`1.6–2.0`** — far beyond empirical multi-asset ETF Sharpe ratios (`0.50–0.91`).
2. **Equity-Beta Drawdown Floor:** The only unlevered portfolios approaching or exceeding 10% CAGR in `2016–2025` (`static_60_40` at `9.78%`, Phase 1 audited `sample_mean_variance` at `11.24%`) carry `49%–60%` U.S. equity exposure, incurring `-21.12%` to `-28.79%` drawdowns in `2016–2025` and `-31.99%` to `-38.11%` drawdowns during `2007–2015`.
3. **Zero Statistically Significant Factor Alpha:** Across all eight strategies in both windows, Newey-West HAC annualized alphas over `SPY` + `IEF` are statistically indistinguishable from zero ($p \in [0.20, 0.99]$); performance differences are driven almost entirely by time-varying beta/cash exposure and cross-asset diversification.

---

## 3. Statistical Inference: Paired Block Bootstrap, JKM, and Deflated Sharpe Ratio

### 3.1 Paired Stationary Block Bootstrap (`n_boot = 2000`, `avg_block = 21.0`, `seed = 7`) & JKM Cross-Check

Source: `results/phase3_sensitivity/paired_bootstrap_inference.csv` (candidate minus benchmark on exact matched dates; positive `ΔMDD` means **smaller** peak-to-trough drawdown for the candidate; `p_CAGR` and `p_MDD` use two-sided percentile-consistent bootstrap p-values so significance is strictly consistent with the 95% percentile CIs).

| Window | Hypothesis / Pair (Candidate vs. Benchmark) | $\Delta$CAGR (95% CI) | $p_{\text{CAGR}}$ | $\Delta$MDD (95% CI) | $p_{\text{MDD}}$ | $\Delta$SR (95% CI) | $p_{\text{SR}}$ (Boot / JKM) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2016–2025` | **$H_1$:** `trend_12m_drmv` vs. `always_eligible_drmv` | -2.25% `[-5.62%, +0.89%]` | 0.169 | **+9.17 pp** `[+2.14, +15.69]` | **0.005** | -0.069 `[-0.445, +0.299]` | 0.714 / 0.711 |
| `2016–2025` | **$H_1$:** `trend_12m_capped_iv` vs. `always_eligible_capped_iv` | -2.04% `[-5.46%, +1.11%]` | 0.202 | **+7.02 pp** `[+0.46, +14.32]` | **0.031** | -0.085 `[-0.436, +0.262]` | 0.637 / 0.644 |
| `2016–2025` | **$H_2$:** `trend_12m_drmv` vs. `trend_12m_capped_iv` | -0.50% `[-1.90%, +0.78%]` | 0.463 | +2.19 pp `[-0.05, +6.29]` | 0.052 | +0.019 `[-0.213, +0.221]` | 0.871 / 0.870 |
| `2016–2025` | **$H_2$:** `always_eligible_drmv` vs. `always_eligible_capped_iv` | -0.29% `[-1.22%, +0.73%]` | 0.546 | +0.04 pp `[-0.88, +4.59]` | 0.320 | +0.003 `[-0.106, +0.112]` | 0.959 / 0.959 |
| `2016–2025` | **$H_3$:** `trend_12m_drmv` vs. `static_60_40` | -4.93% `[-9.84%, +0.01%]` | 0.052 | **+10.37 pp** `[+3.45, +19.35]` | **0.002** | -0.173 `[-0.648, +0.273]` | 0.476 / 0.515 |
| `2016–2025` | **$H_3$:** `trend_12m_drmv` vs. `equal_weight` | -3.98% `[-9.20%, +1.11%]` | 0.119 | **+11.39 pp** `[+4.63, +23.72]` | **0.000** | -0.084 `[-0.524, +0.314]` | 0.693 / 0.704 |
| `2016–2025` | **$H_3$:** `always_eligible_drmv` vs. `static_60_40` | -2.68% `[-5.66%, +0.21%]` | 0.073 | +1.20 pp `[-2.62, +8.73]` | 0.283 | -0.103 `[-0.408, +0.172]` | 0.487 / 0.576 |
| `2016–2025` | **Vol-Match:** `trend_12m_drmv` vs. `passive_30_20_50` | -1.19% `[-3.55%, +1.15%]` | 0.317 | -0.31 pp `[-4.85, +5.16]` | 0.842 | -0.170 `[-0.648, +0.277]` | 0.481 / 0.521 |
| `2016–2025` | **Vol-Match:** `trend_12m_capped_iv` vs. `passive_30_20_50` | -0.69% `[-2.85%, +1.54%]` | 0.539 | -2.50 pp `[-8.28, +2.64]` | 0.298 | -0.189 `[-0.570, +0.189]` | 0.311 / 0.393 |
| `2007–2015` | **$H_1$:** `trend_12m_drmv` vs. `always_eligible_drmv` | -0.77% `[-4.42%, +3.08%]` | 0.659 | **+13.65 pp** `[+0.65, +21.19]` | **0.023** | +0.233 `[-0.277, +0.728]` | 0.379 / 0.388 |
| `2007–2015` | **$H_1$:** `trend_12m_capped_iv` vs. `always_eligible_capped_iv` | -0.90% `[-5.43%, +3.79%]` | 0.676 | +17.71 pp `[-0.29, +26.24]` | 0.062 | +0.162 `[-0.392, +0.671]` | 0.567 / 0.586 |
| `2007–2015` | **$H_2$:** `trend_12m_drmv` vs. `trend_12m_capped_iv` | +0.27% `[-1.23%, +1.82%]` | 0.725 | +0.45 pp `[-0.59, +6.09]` | 0.140 | +0.199 `[-0.093, +0.493]` | 0.182 / 0.247 |
| `2007–2015` | **$H_2$:** `always_eligible_drmv` vs. `always_eligible_capped_iv` | +0.14% `[-1.70%, +2.08%]` | 0.888 | +4.51 pp `[-0.16, +8.48]` | 0.064 | +0.128 `[-0.066, +0.339]` | 0.209 / 0.283 |
| `2007–2015` | **$H_3$:** `trend_12m_drmv` vs. `static_60_40` | -2.02% `[-8.49%, +4.42%]` | 0.508 | **+26.39 pp** `[+3.21, +32.84]` | **0.006** | +0.349 `[-0.355, +0.948]` | 0.288 / 0.377 |
| `2007–2015` | **$H_3$:** `trend_12m_drmv` vs. `equal_weight` | -0.01% `[-8.05%, +8.37%]` | 0.965 | **+32.51 pp** `[+6.80, +47.68]` | **0.000** | +0.561 `[-0.077, +1.164]` | 0.079 / 0.147 |
| `2007–2015` | **$H_3$:** `trend_12m_drmv` vs. `shrinkage_min_var` | -1.69% `[-4.87%, +1.55%]` | 0.288 | **+10.35 pp** `[+0.26, +13.81]` | **0.043** | +0.085 `[-0.363, +0.527]` | 0.712 / 0.726 |
| `2007–2015` | **Vol-Match:** `trend_12m_drmv` vs. `passive_30_20_50` | +0.96% `[-2.43%, +4.39%]` | 0.558 | +10.85 pp `[-2.54, +14.06]` | 0.266 | +0.349 `[-0.355, +0.954]` | 0.289 / 0.376 |
| `2007–2015` | **Vol-Match:** `trend_12m_capped_iv` vs. `passive_30_20_50` | +0.69% `[-2.38%, +3.84%]` | 0.671 | +10.40 pp `[-5.24, +12.19]` | 0.612 | +0.150 `[-0.459, +0.689]` | 0.618 / 0.654 |

**Hypothesis Verdicts:**
- **$H_1$ (Trend Downside Control): CONFIRMED ON DRMV (AND 2016–2025 CAPPED IV).** Across both `2016–2025` and `2007–2015`, adding the frozen 12-month trend filter cuts `DRMV` maximum drawdown by **`+9.17 pp`** ($p = 0.005$) and **`+13.65 pp`** ($p = 0.023$), and cuts `Capped IV` drawdown by **`+7.02 pp`** ($p = 0.031$) in `2016–2025` and `+17.71 pp` in `2007–2015` (marginal at $p = 0.062$ under percentile-consistent inference because ~3% of bootstrap draws omit the single GFC crash block), cutting 21-day 95% CVaR nearly in half without statistically significant loss in cash-excess Sharpe. Against the vol-matched passive control (`passive_30_20_50`), however, trend's drawdown and Sharpe differences are **not statistically significant** in either window ($p_{\text{MDD}} = 0.842 / 0.266$; $p_{\text{SR}} = 0.481 / 0.289$).
- **$H_2$ (Allocator Effect — DRMV vs. Capped IV): NOT ESTABLISHED AT 5%.** Every paired Sharpe, CAGR, and MDD 95% CI spans zero ($p_{\text{SR}} \in [0.182, 0.959]$ bootstrap; $p_{\text{MDD}} \in [0.052, 0.320]$). DRMV consistently delivers lower realized volatility (`-0.6` to `-1.8 pp`) and lower 21-day CVaR, with borderline drawdown reductions (`+2.19 pp`, $p = 0.052$ under trend in `2016–2025`; `+4.51 pp`, $p = 0.064$ always-eligible in `2007–2015`), at the cost of higher risky-sleeve concentration (top-3 share `51%–53%` vs. `36%–41%`).
- **$H_3$ (Joint Mandate Feasibility): REJECTED.** Zero strategies satisfy the pre-registered criteria.

### 3.2 Probabilistic & Deflated Sharpe Ratio Accounting for Complete Trial Log (`N = 258` Trials)

Source: `results/phase3_sensitivity/deflated_sharpe_summary.csv` and `results/phase3_sensitivity/full_trial_log.csv` (mirrored identically to `results/phase3_2x2/trial_log.csv`; **`258` total logged trials**: `58` Phase 1 audit + `32` Phase 3 core 2×2 + `168` Phase 3 sensitivity & vol-matched control; $N_{\text{2016–2025}} = 150$, $N_{\text{2007–2015}} = 92$). Full-pool expected maximum zero-skill annualized Sharpe hurdle is **$SR_0 = 0.653$** (`0.519` on the 2016–2025 pool; `0.650` on the 2007–2015 pool).

| Strategy | 2016–2025 SR | Skew / Kurt | PSR (>0) | **DSR ($N=258$)** | DSR ($N_{\text{win}}=150$) | 2007–2015 SR | Skew / Kurt | PSR (>0) | **DSR ($N=258$)** | DSR ($N_{\text{win}}=92$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `trend_12m_drmv` | 0.554 | -0.55 / 12.38 | 0.958 | **0.379** | 0.543 | **0.913** | -0.40 / 5.56 | 0.996 | **0.775** | 0.778 |
| `trend_12m_capped_iv` | 0.535 | -0.53 / 15.42 | 0.953 | **0.357** | 0.520 | 0.714 | -0.42 / 7.45 | 0.981 | **0.571** | 0.574 |
| `always_eligible_drmv` | 0.623 | -0.39 / 11.80 | 0.974 | **0.463** | 0.627 | 0.679 | +0.01 / 10.35 | 0.977 | **0.531** | 0.535 |
| `always_eligible_capped_iv` | 0.620 | -0.60 / 15.30 | 0.973 | **0.459** | 0.623 | 0.551 | +0.22 / 12.44 | 0.949 | **0.382** | 0.385 |
| `static_60_40` | **0.727** | -0.32 / 14.32 | 0.988 | **0.591** | 0.741 | 0.564 | +0.29 / 16.45 | 0.953 | **0.396** | 0.400 |
| `equal_weight` | 0.637 | -0.80 / 16.90 | 0.976 | **0.481** | 0.643 | 0.351 | +0.12 / 11.92 | 0.850 | **0.186** | 0.189 |
| `shrinkage_min_var` | 0.504 | -0.33 / 14.01 | 0.943 | **0.320** | 0.481 | 0.827 | -0.12 / 9.93 | 0.992 | **0.695** | 0.699 |

**Addendum (2026-12-02, issue #12):** The B0 feasibility bound added 16 monthly rows (its four budgeted combinations in two windows, each also run at zero haircut as a cost sensitivity) to the unified trial log, which now holds **274** trials ($N_{\text{2016–2025}} = 158$, $N_{\text{2007–2015}} = 100$). `deflated_sharpe_summary.csv` was recomputed with the enlarged $N$: the full-pool hurdle rises to $SR_0 = 0.657$ and the highest DSR is now `0.586` (2016–2025) and `0.772` (2007–2015). The figures in this section are as of the original `N = 258` run; the conclusion that no strategy reaches DSR ≥ 0.90 is unchanged. B0's monthly rows have no daily Sharpe ratio, so they raise N without entering the cross-trial Sharpe variance. See [b0_feasibility_note.md](b0_feasibility_note.md).

**Statistical Power & Regime-Dependence Caveat:** Even though PSR vs. 0 exceeds `0.94` for nearly every diversified strategy over 9–10 years, **not a single strategy reaches the pre-registered $\text{DSR} \ge 0.90$ multiple-testing threshold** once all 258 trials are accounted for (`max DSR = 0.591` in `2016–2025`, `0.775` in `2007–2015`). Moreover, per Grinold & Kahn (Ch. 17 p. 651, $\text{SE}(\text{SR}) \approx 1/\sqrt{Y} \approx 0.32$ over 10 years) and Chan (2e p. 61, MinTRL `2,739` days for $\text{SR}=1.5$ vs. `1.0`), a 9–10 year sample lacks statistical power to distinguish Sharpe gaps smaller than `0.30–0.40`, and stationary block resampling assumes weak stationarity across regimes that plainly differ (`2007–2015` ZIRP/GFC/bond bull vs. `2016–2025` U.S. mega-cap bull + 2022 inflation shock).

---

## 4. Historical Stress-Window Breakdown

Source: `results/phase3_sensitivity/stress_windows_summary.csv` (matching every pre-registered date range in `frozen_experiment_spec.md` Section 5.2 verbatim). Table reports **Cumulative Net Return / Max Drawdown** (with average cash weight in brackets for trend strategies).

| Stress Regime (Pre-Registered Dates, Days) | `trend_12m_drmv` | `trend_12m_capped_iv` | `always_elig_drmv` | `always_elig_capped_iv` | `shrinkage_min_var` | `static_60_40` | `equal_weight` | `cash_tbill` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2008 GFC** (`2007-10-09..2009-03-09`, 356d) | **+0.19% / -5.04%** `[51% cash]` | -2.22% / -5.85% `[51%]` | -14.92% / -19.25% | -22.20% / -23.76% | -5.67% / -15.95% | -31.68% / -31.99% | -36.76% / -38.11% | +2.22% / 0.00% |
| **2011 Eurozone** (`2011-05-02..2011-10-03`, 108d) | **+3.06% / -2.64%** `[2% cash]` | -3.12% / -5.32% `[2%]` | +3.36% / -2.81% | -1.98% / -4.42% | +4.88% / -3.85% | -6.47% / -8.34% | -9.90% / -10.21% | +0.01% / 0.00% |
| **2015–16 China/Oil** (`2015-05-21..2016-02-11`, 180d\*) | **-0.61% / -2.73%** `[51% cash]` | -1.55% / -3.41% `[51%]` | -4.65% / -6.46% | -7.08% / -8.14% | -2.25% / -4.22% | -2.82% / -6.63% | -9.36% / -10.46% | +0.06% / 0.00% |
| **2018 Q4** (`2018-09-21..2018-12-24`, 65d) | **-4.85% / -5.26%** `[58% cash]` | -6.20% / -6.30% `[58%]` | -6.31% / -6.55% | -7.16% / -7.15% | -5.30% / -5.95% | -10.70% / -10.67% | -9.90% / -9.83% | +0.60% / 0.00% |
| **2020 COVID** (`2020-02-19..2020-03-23`, 24d) | **-8.16% / -10.75%** `[33% cash]` | -11.31% / -12.94% `[33%]` | -12.73% / -15.52% | -16.40% / -17.98% | -13.00% / -15.14% | -18.64% / -18.87% | -21.51% / -22.14% | +0.07% / -0.00% |
| **2020 COVID Full** (`2020-02-19..2020-04-30`, 51d) | **-1.31% / -10.75%** `[46% cash]` | -4.03% / -12.94% `[46%]` | -3.16% / -15.52% | -5.38% / -17.98% | -3.48% / -15.14% | -4.80% / -18.87% | -9.05% / -22.14% | +0.08% / -0.00% |
| **2022 Rate Shock** (`2022-01-03..2022-10-12`, 196d) | **-2.01% / -4.51%** `[75% cash]` | -4.30% / -5.24% `[75%]` | -18.00% / -18.15% | -18.47% / -18.52% | -16.17% / -16.60% | -20.62% / -20.61% | -20.44% / -20.36% | +1.10% / 0.00% |

*\*Note: `2015_2016_china_oil` concatenates the `2007–2015` (`2015-05-21..2015-12-31`, 156d) and `2016–2025` (`2016-01-08..2016-02-11`, 24d) OOS return streams across the 4-trading-day `2016-01-04..2016-01-07` window handoff; on the 2015 leg alone, `trend_12m_drmv` posted `-0.44% / -2.73%` (`42%` cash) vs. `equal_weight` `-7.12% / -9.18%`, and on the 2016 leg `-0.17% / -0.46%` (`92%` cash) vs. `equal_weight` `-2.41% / -2.71%`.*

**Key Stress-Window Insight:** `trend_12m_drmv` shines brightest in **protracted multi-quarter crises** — especially the **2008 GFC** (`+0.19%` return, `-5.04%` MDD vs. `-31.99%` for `static_60_40` and `-16.45%` for `passive_30_20_50`) and the **2022 simultaneous stock–bond selloff** (`-2.01%` return, `-4.51%` MDD at `75%` average cash vs. `-18.1%` to `-20.6%` MDD across every fully-invested strategy and `-10.16%` for `passive_30_20_50`, proving that cash rotation protects when bond diversification fails). Its weakest regime is a **sub-month exogenous V-shock** (`2020 COVID crash`), where the monthly 12m trend signal cannot exit before the initial 24-day crash (`-10.75%` MDD, still nearly half of `60/40`'s `-18.87%` and slightly deeper than `passive_30_20_50`'s `-9.66%`).

---

## 5. Sensitivity Suite: Costs, `BIL` Cash-Leg Friction, Execution Bands, Lag & Parameters

![Robustness Battery: Costs, Execution Bands, Lag & Parameter Neighborhoods](figures/sensitivity_costs_and_perturbations.png)

### 5.1 Transaction Cost & Drifted `BIL` Cash-Leg Slippage Stress (`results/phase3_sensitivity/cost_slippage_sensitivity.csv`)
- **Risky ETF cost sweep (`0` → `50 bps` one-way):** Because annualized turnover is `1.57×–1.90×` for `trend_12m_drmv` vs. `0.22×–0.29×` for `always_eligible_drmv` and `static_60_40`, costs hit trend strategies ~7× harder — yet remain well inside Carver's `0.08–0.13 SR/yr` cost speed limit at realistic ETF spreads:
  - At **5 bps (base)** → **15 bps (3× stress)** → **50 bps (10× stress)**: `trend_12m_drmv` net CAGR moves from **`4.85%` → `4.65%` → `3.95%`** in `2016–2025` (cost drag `10.0 → 30.1 → 100.0 bps/yr`; Sharpe `0.554 → 0.513 → 0.371`), and **`4.71%` → `4.54%` → `3.97%`** in `2007–2015` (cost drag `8.2 → 24.7 → 82.1 bps/yr`; Sharpe `0.913 → 0.878 → 0.755`).
  - Even at **0 bps zero friction**, `static_60_40` reaches `9.80%` (`2016–2025`) / `6.74%` (`2007–2015`), and `trend_12m_drmv` reaches `4.96%` / `4.79%` — confirming the feasibility gap is structural, not a cost artifact.
- **Explicit `BIL` T-bill ETF leg trading cost (`5 / 10 / 15 bps` on drifted $|w_{\text{cash,post}} - w_{\text{cash,pre-drifted}}|$ on top of 5 bps risky cost):** Monthly average drifted cash-leg turnover is **`9.85%`** (`2016–2025`) and **`7.61%`** (`2007–2015`) for `trend_12m_drmv`. Charging `5 / 10 / 15 bps` on the `BIL` leg adds only **`+6.2 / +12.4 / +18.7 bps/yr`** drag in `2016–2025` (`trend_12m_drmv` net CAGR `4.85% → 4.79% → 4.73% → 4.67%`, Sharpe `0.554 → 0.541 → 0.529 → 0.516`) and **`+4.8 / +9.6 / +14.4 bps/yr`** in `2007–2015` (`4.71% → 4.66% → 4.61% → 4.56%`, Sharpe `0.913 → 0.902 → 0.892 → 0.882`). Strategy rankings and verdicts are completely unchanged.

### 5.2 Re-Enabling `no_trade_band_l1` as an Execution Overlay (`results/phase3_sensitivity/execution_overlay_no_trade_band.csv`)
Re-enabling `no_trade_band_l1` on drifted holdings validates our decision to disable it in the core test, while separating **post-trade rebalance cap breaches** (`max_post_trade_weight > 25%`) from natural **intra-month market drift** (`max_daily_drifted_weight`):
- **Core baseline `(0.00, 0.00)`:** Strictly enforces `max_post_trade_weight <= 25.00%` on every rebalance across both windows, with natural intra-month market drift reaching `25.59%` (`2016–2025`) and `26.11%` (`2007–2015`) on `trend_12m_drmv` (`26.07%` on `always_eligible_drmv` in `2007–2015`).
- **Tight band `(0.02, 0.02)`:** Skips `18%–30%` of trend rebalances (`66%–76%` of always-eligible DRMV rebalances), saves `< 0.2 bps/yr` on `trend_12m_drmv`, delays `14%–16%` of cash-raising trend exits (tiny `0.2–0.4 pp` cash shortfall), allows minor post-trade cap drift (`25.23%–25.29%`, daily drifted `25.64%–26.11%`), and leaves CAGR/MDD virtually unchanged (`4.85% / -10.77%` in `2016–2025`; `4.75% / -5.60%` in `2007–2015`).
- **Legacy band `(0.05, 0.20)`:** Cuts `trend_12m_drmv` annualized turnover from `1.90× → 1.64×` (`2016–2025`) and `1.57× → 1.21×` (`2007–2015`) — saving only `1.4–1.9 bps/yr` — **at the cost of delaying `37/120 (30.8%)` trend exits in `2016–2025` and `38/105 (36.2%)` exits in `2007–2015`** (average `3.1–3.7 pp` cash shortfall), permitting post-trade rebalance cap breaches (`25.23%–25.29%` on `trend_12m_drmv` and **`27.01%`** on `always_eligible_drmv` in `2007–2015`), and compounding multi-month daily drifted weights up to **`29.63%`** on `trend_12m_drmv` (`2016–2025`, vs. `25.59%` baseline) and **`28.46%`** on `always_eligible_drmv` (`2007–2015`, vs. `26.07%` baseline). On `trend_12m_capped_iv` in `2007–2015`, legacy band delays widen MDD from `-6.05%` to `-6.93%` and triple drawdown recovery from `82d` to `294d`. **Governance recommendation:** If an execution band is ever used operationally, pair a tight `<= 0.02` band with a hard override whenever trend eligibility changes or any asset drifts above `25%`.

### 5.3 Signal Lag & Nearby Parameter Perturbations (`results/phase3_sensitivity/parameter_and_lag_sensitivity.csv`)
- **Execution lag (`1d` vs. `2d` vs. `5d`):** Smooth and robust. Moving from `1d → 2d → 5d` shifts `trend_12m_drmv` CAGR from `4.85% → 4.90% → 4.93%` (MDD `-10.75% → -11.68% → -11.98%`) in `2016–2025` and `4.71% → 4.86% → 5.07%` (MDD `-5.60% → -5.32% → -5.72%`, Sharpe `0.913 → 0.942 → 0.955`) in `2007–2015`. Zero fragile next-day alpha dependence.
- **Trend lookback & skip-month (`189d`, `252d`, `273d`, `12m-skip-1m`):** Stable parameter plateau across all four variants. For `trend_12m_drmv`, net CAGR stays in `4.18%–5.40%` (`2016–2025`) and `4.67%–5.13%` (`2007–2015`). Skipping the most recent month (`252d skip 21d`) modestly boosts `2016–2025` CAGR (`5.40%` vs. `4.85%`) by avoiding short-term reversal, but widens MDD (`-13.40%` vs. `-10.75%`) because crash exits lag by one month.
- **Rebalance cadence (`21d` monthly vs. `63d` quarterly):** Quarterly rebalancing harms crisis de-risking on trend strategies — widening `trend_12m_drmv` MDD from `-10.75% → -14.12%` (`2016–2025`) and `-5.60% → -6.85%` (`2007–2015`, while dropping CAGR `4.71% → 4.11%` and Sharpe `0.913 → 0.783`). Monthly cadence is strictly preferable for trend overlays.
- **Reference risk-budget rule (`equal_weight` vs. `capped_iv`):** Switching the trend cash budget reference to `capped_iv` raises `trend_12m_drmv` CAGR slightly (`4.85% → 5.10%` in `2016–2025`, `4.71% → 4.72%` in `2007–2015`) while widening MDD by `~1.1–1.2 pp` (`-10.75% → -11.96%` and `-5.60% → -6.70%`), confirming conclusions do not hinge on the reference budget rule.
- **DRMV `target_scale` (`0.35`, `0.50`, `0.65`):** Nearly invariant — `always_eligible_drmv` is identical to two decimal places across all three scales (`7.10% / -19.92%` in `2016–2025`; `5.48% / -19.25%` in `2007–2015`), and `trend_12m_drmv` moves by `<= 17 bps` CAGR (`4.85%–5.02%`) with identical `-10.75% / -5.60%` MDD, confirming DRMV's delta-adjusted robust constraint behaves cleanly without brittle hyperparameter sensitivity.

---

## 6. Reproducibility, Provenance & Complete Trial Audit

- **Locked Dataset Snapshot (`data/frozen_2007_2025/manifest.json`):**
  - `data/frozen_2007_2025/etf_prices_2003_2025.parquet` (`5,787 × 14`, `2003-01-02..2025-12-31`): SHA-256 `7fc741fba0dc887b3694e844df926e7824c62df37af386d563e68bbfd60d7fbd`
  - `data/frozen_2007_2025/tbill_daily_2003_2025.parquet` (`5,787 × 3`, `2003-01-02..2025-12-31`, `^IRX` bank-discount yield converted via 1-day lagged 91d/360 convention, cross-checked within `11.7 bps/yr` of `BIL` over 2007–2025): SHA-256 `987ae28b224680976e72d732f8a54ab5e3655d1bed7c7921a46faff0843420c2`
- **Locked Configs & Hashes:** `configs/frozen_2x2_2016_2025.yaml` (`4c4348d0cb1167b5`), `configs/frozen_2x2_2007_2015.yaml` (`01550f4343607af5`).
- **Complete Synchronized Trial Log (`results/phase3_sensitivity/full_trial_log.csv` & `results/phase3_2x2/trial_log.csv`):** **`258` total audited trials** (`58` Phase 1 audit + `32` Phase 3 core 2×2 + `168` Phase 3 sensitivity & vol-matched control; zero unlogged tuning).
- **Exact Reproduction Commands:**
  ```powershell
  $env:LOKY_MAX_CPU_COUNT="4"
  python scripts/run_frozen_2x2.py
  python scripts/run_phase3_sensitivity_and_inference.py --workers 4
  python scripts/generate_phase3_figures.py
  python -m pytest -q
  ```
