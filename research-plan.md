# Research plan for Jean’s 10% return mandate

**Decision to make.** Is there an implementable strategy with credible evidence of earning roughly 10% annualized after costs at a drawdown Jean can accept? If the evidence falls short, show the return available at the agreed risk limit and the risk taken by strategies that approached 10%.

**Working assumptions for the preview.** Treat 10% as USD compound annual total return after trading costs, over a multiyear horizon. Start with liquid long-only ETFs, allow cash or a short Treasury-bill proxy, and assume no leverage or shorting. Use maximum drawdown as the primary risk measure, with annualized volatility and expected shortfall as secondary measures. If Jean has no drawdown limit yet, show illustrative 10%, 15%, and 20% drawdown levels. Confirm the return definition, time horizon, risk limit, instruments, capital size, and trading constraints before freezing the tests.

## 1. Audit and reproduce the existing result

Reproduce the published figures before changing the comparison. Record the data snapshot, dates, configuration, and any result that cannot be reproduced. [Project paper](revised_robust_portfolio_paper.tex) · [Configuration](configs/base.yaml) · [Backtest code](src/backtest.py) · [CLI strategy definitions](scripts/run_backtest.py) · [Saved results](outputs/cli_run/summary.csv) · [Evaluation notebook](<Rigorous Backtest Evaluation.ipynb>)

- The saved robust mean–variance run reported 7.07% annualized return and a 19.75% drawdown. The sample mean–variance run reported 13.48% and a 30.02% drawdown. Its strategy definition permits 35% per asset, versus the usual 25%, and its recorded SPY and QQQ weights total roughly 70%. Compare the methods under identical caps and benchmark the high-return run against a static portfolio with similar exposures. [Saved weights](outputs/cli_run/weights_sample_mean_variance.csv)
- Audit signal timestamps, next tradable execution (explicitly enforcing at least a 1-day execution lag: signal computed at close $t$, executed at close $t+1$ or next open), adjusted prices and distributions, ETF inception dates, missing data, and universe selection. The existing return calculation applies the same target weights to each day of a holding interval, charges trading costs on the first day, and passes undrifted target weights as `previous_weights` into the no-trade band—causing several strategies to skip ~99% of rebalances. Rebuild the main comparison with holdings that drift between fills, turnover calculated against pre-trade drifted weights, and consistent cost and execution assumptions across every strategy.
- Recalculate Sharpe from a common, dated cash return series. The repo summary divides compounded annualized return by volatility. Check the evaluation module’s definitions independently before reusing its inference. [Sharpe’s original exposition](https://web.stanford.edu/~wfsharpe/art/sr/sr.htm)

## 2. Read the evidence and translate it into tests

For each source, record the instruments, method, sample, costs, main result, relevant equation or page, and how far the evidence transfers to this mandate. Map each optimizer paper to the implemented term or algorithm and identify what the repository approximates. Use original papers, author manuscripts, official data documentation, and the local reports for the methods they actually study. [Optimizer implementation](src/robust.py)

### Six references cited by the project

| Reference | Verified citation and use in the plan | Primary source |
| --- | --- | --- |
| Markowitz | Harry Markowitz (1952), “Portfolio Selection,” *The Journal of Finance* 7(1), 77–91. Use the mean–variance framework as the static allocation baseline. | [Wiley](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1952.tb01525.x) |
| Mohajerin Esfahani and Kuhn | Peyman Mohajerin Esfahani and Daniel Kuhn (2018), “Data-driven distributionally robust optimization using the Wasserstein metric: performance guarantees and tractable reformulations,” *Mathematical Programming* 171, 115–166. The paper appeared online in 2017 and in the 2018 volume. Use it to check ambiguity-set assumptions and finite convex reformulations. | [Springer](https://link.springer.com/article/10.1007/s10107-017-1172-1) |
| Blanchet, Chen, and Zhou | Jose Blanchet, Lin Chen, and Xun Yu Zhou (2022), “Distributionally Robust Mean-Variance Portfolio Selection with Wasserstein Distances,” *Management Science* 68(9), 6382–6410. The paper appeared online in 2021 and in the 2022 issue. Check the paper’s data-driven ambiguity-radius and robust target-return calibration against the repo’s practical and paper-reference DRMV variants. | [INFORMS](https://pubsonline.informs.org/doi/10.1287/mnsc.2021.4155) |
| Costa and Kwon | Giorgio Costa and Roy H. Kwon (2020), “A regime-switching factor model for mean–variance optimization,” *Journal of Risk* 22(4), 31–59, DOI `10.21314/JOR.2020.432`. The Markov factor model motivates probability-weighted, regime-dependent moment estimates. Benchmark the repo’s mixture and HMM-style variants against the same allocator using unconditional moments. | [Journal article](https://doi.org/10.21314/JOR.2020.432) |
| Li | Jonathan Yu-Meng Li (2023), “Wasserstein-Kelly Portfolios: A Robust Data-Driven Solution to Optimize Portfolio Growth,” arXiv:2302.13979. The verified reference is the 2023 preprint. Its Wasserstein ambiguity set is over asset log returns, and equation 2.5 uses the log of the weighted sum of gross asset returns. Use it to assess the repo’s growth-oriented candidate and check its formulation. | [arXiv record](https://arxiv.org/abs/2302.13979), [full text](https://arxiv.org/html/2302.13979v1) |
| Hsieh | Final publication of the draft’s “in press, 2023” citation. Chung-Han Hsieh (2024), “On solving robust log-optimal portfolio: A supporting hyperplane approximation approach,” *European Journal of Operational Research* 313(3), 1129–1139, DOI `10.1016/j.ejor.2023.09.040`. The supporting hyperplanes address polyhedral distributional ambiguity and provide a related approach to robust growth optimization. | [Elsevier](https://www.sciencedirect.com/science/article/abs/pii/S0377221723007579) |

### Local reading shortlist

The files below were identified by filename under `G:\My Drive\books to read\quant 全家桶`. Use the local copies to verify editions, page numbers, and methods when the research begins.

| Priority | Folder and title | What to extract |
|---|---|---|
| 1 | `1.Quant数学基础\7.统计学必学（英文60本）` · Robert Carver, *Systematic Trading* | Position sizing and risk budgets for the simple trading baseline. [Publisher](https://www.harriman-house.com/authors/robert-carver/systematic-trading/9780857195005) |
| 1 | `5.Quant交易策略\1.量化策略（44本）` · Ernest Chan, *Quantitative Trading* | Backtest design and practical execution checks. [Publisher](https://onlinelibrary.wiley.com/doi/book/10.1002/9781119203377) |
| 1 | `5.Quant交易策略\2.精选研报（121份）\4.资产量化（16份）` · `大类资产配置体系：基于预期不确定性优化.pdf` | How the report formulates uncertainty in expected returns, and which assumptions transfer to U.S. ETFs. |
| 1 | `5.Quant交易策略\2.精选研报（121份）\3.AI量化（41份）` · `20190617-人工智能系列之二十二：基于CSCV框架的回测过拟合概率.pdf` | Compare the report’s method with the original probability-of-backtest-overfitting paper. [Bailey et al.](https://escholarship.org/uc/item/4w1110bb) |
| 2 | `0.Quant行业入门\3.经典入门（20本）` · *主动投资组合管理* (2nd ed.) | Forecast-to-weights workflow, benchmark-relative risk, and attribution. |
| 2 | `5.Quant交易策略\2.精选研报（121份）\2.期货量化（37份）` · `初识量化趋势交易体系+金融工程cta策略专题报告之一.pdf` | Additional trend design ideas and a check on which futures conventions carry over to ETF trading. |

### Additional online reading

- **Simple portfolio benchmarks.** Use equal weight and shrinkage minimum variance as controls when judging whether the optimizer adds value. [DeMiguel, Garlappi, and Uppal](https://doi.org/10.1093/rfs/hhm075) · [Ledoit and Wolf](https://www.ledoit.net/Well-conditioned2004.pdf)
- **Other sources of return and risk control.** Read the original volatility-management and cross-asset carry papers. Identify instrument, leverage, and data requirements before moving them into the test set. [Moreira and Muir](https://doi.org/10.1111/jofi.12513) · [Cederburg et al. on real-time volatility scaling](https://www.lehigh.edu/~xuy219/research/COWY.pdf) · [Koijen et al.](https://doi.org/10.1016/j.jfineco.2017.11.002)
- **Backtest design.** Use the empirical finance research protocol to check how hypotheses, data splits, and the number of tried specifications will be recorded. Use a multiple-testing diagnostic if the experiment expands. [Deflated Sharpe Ratio](https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf) · [Arnott, Harvey, and Markowitz](https://people.duke.edu/~charvey/Research/Published_Papers/G138_A_backtesting_protocol.pdf)

## 3. Test one trading signal before adding complexity

**First candidate.** Test a monthly, long-only ETF adaptation of 12-month time-series momentum. Each eligible ETF whose trailing total return is positive can receive an allocation. Size the eligible risk budget using a common reference allocation, and move the ineligible share to short Treasury bills. Apply that cash budget to both filtered versions. Freeze the signal, execution lag, exposure caps, and cash rule before evaluation. The original momentum evidence uses futures, so the ETF adaptation is a separate empirical test. [Moskowitz, Ooi, and Pedersen](https://doi.org/10.1016/j.jfineco.2011.11.003)

Freeze three implementation rules before running the 2×2 comparison:

- **Total-portfolio position cap:** Apply the per-asset cap (e.g., 25%) to *total* portfolio capital rather than to the eligible sleeve alone. When only a few ETFs pass the trend filter, any unallocated residual remains in short Treasury bills rather than forcing over-concentration.
- **No-trade bands disabled in the core test:** Turn off `no_trade_band_l1` and partial-rebalance bands for the main 2×2 comparison so execution bands do not delay trend exits or distort attribution. Test execution bands separately as a sensitivity overlay.
- **Explicit 1-day execution lag:** Compute signals using close data through day $t$ and execute at the next tradable price (close $t+1$ or next open) so no strategy earns same-close returns.

Use a two-by-two comparison across **always eligible vs. trend-filtered** and **simple weights vs. robust mean–variance weights**. A simple inverse-volatility allocation is a proposed starting point. Give all four versions the same universe, risk and concentration limits, execution conventions, and cash policy. Keep an equal-weight portfolio, Treasury bills, and an investable static stock–bond allocation as external benchmarks. Use a passive benchmark with comparable ex ante risk where practical and report how much of the result tracks equity or duration exposure. Use the common-date, same-cap comparison to measure the incremental effect of the signal and the allocator.

Survey covariance shrinkage, volatility targeting, and cross-asset carry as relevant alternatives in the reading phase. Use shrinkage as a simple covariance baseline. Consider additional signals or regime models only when the first experiment identifies a specific weakness they can address and when the mandate and data support them. Keep the Kelly branch in the literature review unless Jean’s objective explicitly puts growth ahead of drawdown.

## 4. Freeze the evaluation protocol

1. **Separate development from confirmation.** Treat 2016–2025 as already inspected. Record the configuration, primary metric, benchmarks, costs, failed variants, and decision criteria before opening any genuinely untouched sample. Use chronological walk-forward development and reserve a final holdout if data and prior research exposure permit. In addition, run a prespecified **2007–2015 historical bear-market and low-rate validation** (all 12 default ETFs existed by April 2007, covering the 2008 global financial crisis and 2011 European debt crisis—periods untouched by the repository’s 2012–2025 configuration). Treat 2007–2015 as an out-of-regime stress check rather than a blind holdout, and treat short post-freeze or paper-trading records as implementation evidence with limited power to establish a multiyear CAGR.
2. **Measure net, investable performance.** Use a dated, investable return series with realistic fills, cash returns, and point-in-time instrument availability. Verify the return convention for the cash proxy. FRED’s TB3MS, for example, is quoted as a discount yield. Use explicit spread and slippage assumptions, including a higher-cost scenario. Add financing and borrowing costs for strategies that incur them. Report portfolio turnover and exposure through time. [FRED series metadata](https://fred.stlouisfed.org/series/TB3MS) · [Perold on implementation shortfall](https://www.degruyterbrill.com/de/document/doi/10.1515/9781400829408-014/html)
3. **Measure downside and uncertainty.** Report net CAGR, maximum drawdown and recovery time, annualized volatility, cash-excess Sharpe, 95% expected shortfall with a stated horizon, concentration, equity and rate exposures, turnover, and rolling three-year returns where the sample permits. Run prespecified stress windows and test sensitivity to costs, signal lag, and nearby parameters. Compare benchmark differences on matched dates with paired block resampling, disclose the number of trials, and describe the limitations of inference across changing regimes. [Politis and Romano, *The Stationary Bootstrap*](https://doi.org/10.1080/01621459.1994.10476870)
4. **Make the decision explicit.** Show the net return and historical downside frontier with the 10% target and Jean’s risk limit or the illustrative levels marked. Recommend a candidate for paper trading only if the evidence supports both goals, trading is realistic, and the result survives reasonable execution and parameter changes. Label the evidence insufficient if the holdout is short, if results depend on one regime, or if uncertainty is too wide. Report the strongest result under the stated limits and the binding constraint.

## Deliverables for the research phase

- A one-page memo for Jean with the feasibility verdict, the principal risk/return trade-off, the strongest benchmark, and the decision to advance a candidate or revise the mandate.
- A cited research note with a paper-to-code map, a local reading log, the experiment specification, and a table and chart of benchmark-relative results.
- Reproducible configuration, commands, and net return series for any authorized backtests, with data provenance and a record of all trials.

## Copy-ready research prompts (phased)

Split execution into three gated phases so literature synthesis, backtest engineering, and final empirical evaluation each get full depth without crowding a single session.

### Phase 1: Audit and fair baseline reproduction

> Audit and reproduce the baseline results in the `Robust Portfolio Analytics and Model Governance under Distribution Shift` repository before introducing any new strategy.
>
> Confirm Jean’s provisional mandate assumptions (10% USD net CAGR, liquid long-only ETFs plus cash, no leverage or shorting, and illustrative 10%, 15%, and 20% drawdown limits if his ceiling is not yet set). Also note the fallback question if 10% net CAGR is infeasible within his drawdown limit: would he prefer a lower return target or modest leverage / expanded instruments?
>
> Reproduce the published 2016–2025 results (`outputs/cli_run/summary.csv`) and record the exact data snapshot, dates, and configuration. Then audit and fix the backtest engine on equal footing:
> 1. Enforce identical position caps across all strategies (fixing `sample_mean_variance`’s 35% cap vs. 25%).
> 2. Replace fixed daily holding weights with drifted holdings between rebalances, compute turnover against pre-trade drifted weights, and audit how `no_trade_band_l1` caused ~99% trade-skip rates in the saved run.
> 3. Enforce an explicit 1-day execution lag (signal at close $t$, fill at close $t+1$ or next open), verify adjusted prices, ETF inception dates, and missing-data handling.
> 4. Recalculate cash-excess Sharpe using a verified dated short Treasury-bill return series (checking return conventions such as FRED TB3MS discount yields) and verify the existing evaluation module’s metric definitions.
>
> Deliver: (a) a concise audit report showing old vs. corrected 2016–2025 baseline numbers and what drove the 13.48% sample MV result, (b) reproducible backtest code/config changes, and (c) open questions for Jean before freezing Phase 2.

### Phase 2: Literature review, paper-to-code map, and frozen experiment spec

*(If context depth is tight, split into **Phase 2A** for the six cited papers + core online benchmarks/signals and **Phase 2B** for the local Drive reading shortlist.)*

> Using the audited repository from Phase 1, review the research evidence and freeze the experiment specification before running new backtests.
>
> Cover all six references in `revised_robust_portfolio_paper.tex`, the additional online sources (DeMiguel et al., Ledoit & Wolf, Moskowitz et al., Moreira & Muir, Cederburg et al., Koijen et al., Bailey & López de Prado, Arnott et al.), and the shortlisted files in `G:\My Drive\books to read\quant 全家桶`. Cite exact page or section numbers for material you actually read, clearly flag any source access gaps, and verify titles, editions, and links.
>
> For each source, record instruments, method, sample, costs, main result, and transferability to a long-only USD ETF mandate. Build a paper-to-code map linking the six cited papers to `src/robust.py`, `src/selection.py`, and `src/regime.py`, explicitly identifying approximations. Give a brief case for or against testing trend, covariance shrinkage, volatility targeting, and carry under this mandate.
>
> Freeze the full specification for the Phase 3 experiment before running it:
> - A 2×2 comparison of **always-eligible vs. 12-month ETF trend-filtered** and **simple inverse-volatility vs. robust mean–variance weights**, plus cash, equal weight, and a static stock–bond benchmark.
> - Per-asset caps applied to *total* portfolio capital (with residual unallocated capital going to short T-bills), `no_trade_band_l1` disabled in the core test (kept as a separate execution-overlay sensitivity test), and a 1-day execution lag.
> - Explicit rules for the 2016–2025 development window, the **2007–2015 historical bear-market and low-rate validation** (using the 12 default ETFs available from April 2007), cost/slippage scenarios, sensitivity checks, paired block bootstrap, and trial-logging format.
>
> Deliver: a cited research note with the paper-to-code map, local reading log, and frozen Phase 3 experiment specification.

### Phase 3: Execute frozen 2×2 experiment, stress tests, and decision memo

> Execute the frozen Phase 2 experiment specification using the audited Phase 1 backtest engine, with zero unlogged tuning.
>
> Run the 2×2 comparison (always-eligible vs. 12-month ETF trend × simple inverse-volatility vs. robust MV) alongside cash, equal weight, and a static stock–bond benchmark on:
> 1. The 2016–2025 development period (matched dates, identical caps, drifted weights, 1-day execution lag, `no_trade_band_l1` off for the core run).
> 2. The **2007–2015 historical cross-regime validation** (including the 2008 global financial crisis and 2011 European debt crisis), clearly labeled as an out-of-regime historical stress check rather than a blind holdout.
> 3. Prespecified sensitivity tests: higher transaction costs/slippage, adding back `no_trade_band_l1` as an execution overlay, signal lag/nearby parameter perturbations, and paired stationary block bootstrap against benchmarks.
>
> Report net CAGR, maximum drawdown and recovery time, annualized volatility, cash-excess Sharpe, 95% expected shortfall (with horizon), concentration, equity/duration exposures, turnover, rolling 3-year returns, and a complete log of all trials.
>
> Deliver:
> - A **one-page memo for Jean** with the return/drawdown frontier (marking 10% CAGR and the 10%, 15%, and 20% drawdown scenarios or Jean’s confirmed limit), what drives any high-return result, the feasibility verdict, what would justify paper trading, and whether the mandate should be revised.
> - Updated benchmark-relative tables/charts in the research note and fully reproducible commands, configs, and net return series.
