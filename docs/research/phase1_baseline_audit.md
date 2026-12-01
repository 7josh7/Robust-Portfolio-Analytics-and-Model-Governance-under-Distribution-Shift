# Phase 1 Baseline Audit & Reproduction (2016–2025)

**Scope:** Reproduce the repository's published 2016–2025 baseline (`outputs/cli_run/summary.csv`), audit execution and constraint asymmetries, re-run all 12 strategies on equal footing (`execution_mode="realistic"`), quantify the ~99% trade-skip and 35%-vs-25% cap effects, benchmark the 13.48% `sample_mean_variance` run against static SPY/QQQ exposures, and record open mandate questions for Jean before Phase 2.

---

## 1. Data Snapshot, Dates, and Configuration

- **Universe (12 liquid ETFs):** `SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, HYG, GLD, DBC, VNQ`.
- **Price snapshot (`data/raw_prices.parquet`):** 3,519 trading days from `2012-01-03` to `2025-12-30` (3,518 return observations from `2012-01-04` to `2025-12-30`). All 12 ETFs have valid data from `2012-01-03`, with **0 missing values** after `clean_price_panel`.
- **Cash series (`data/cash_returns.parquet`, `fred_dtb3`):** FRED 3-month Treasury bill bank-discount yield (`DTB3`) converted to daily effective returns via `src/data.py:discount_yield_to_daily_return` and aligned to the trading calendar.
  - Full-sample (`2012-01-04` to `2025-12-30`) annualized cash return: **1.61%**.
  - Evaluation-window (`2016-01-07` to `2025-12-30`) annualized cash return: **2.24%** (`0.022424`).
- **Rolling backtest configuration (`configs/base.yaml`):**
  - `train_window = 756` (3 years), `val_window = 252` (1 year), `rebalance_freq = 21` (~monthly).
  - **Evaluation window:** `2016-01-07` to `2025-12-30` (**2,510 trading days**, **120 rebalances**).
  - `transaction_cost_bps = 5.0`, `turnover_penalty = 0.001`, `bounds = [0.0, 0.25]`.
  - `no_trade_band_l1 = 0.05`, `full_rebalance_band_l1 = 0.20`.

---

## 2. Legacy 2016–2025 Reproduction & Engine Audit

Running `scripts/audit_baselines.py` with `execution_mode="legacy"` (constant intra-month weights, `execution_lag_days=0`, no cash sleeve, and `sample_mean_variance` at its legacy `0.35` cap) reproduces the saved `outputs/cli_run/summary.csv` across all 12 strategies (exact match on deterministic baselines; max absolute difference across all 12 strategies of `6.7e-5` on `annualized_return` due to CVXPY/HMM numerical solver tolerance).

### Four Structural Issues Identified in the Legacy Baseline

1. **Asymmetric position cap:** `sample_mean_variance_strategy` in `scripts/run_backtest.py` hardcoded an upper bound of `0.35` instead of `config["bounds"][1]` (`0.25`). Fixed in `scripts/run_backtest.py` and verified by `tests/test_run_backtest.py`.
2. **Undrifted holdings & ~99% trade-skip rate:** Legacy mode held target weights constant each day inside a holding window (`hold_slice @ weights`) and passed undrifted target weights as `previous_weights` into `apply_execution_controls`. Because target weights barely changed month-to-month, `sample_mean_variance`, `equal_weight`, `sample_min_var`, and `shrinkage_min_var` skipped **99.17%** (119 of 120) of rebalances.
3. **Zero execution lag:** Legacy mode applied weights computed through close $t-1$ starting on day $t$ (`execution_lag_days=0`). Realistic mode enforces a **1-day execution lag** (`execution_lag_days=1`, signal at close $t$, fill at close $t+1$).
4. **Raw Sharpe without cash subtraction:** Legacy `sharpe_ratio` divided geometric `annualized_return` by `annualized_volatility` without subtracting a dated T-bill return series (`fred_dtb3`, 2.24% annualized over 2016–2025).

---

## 3. Legacy vs. Corrected 2016–2025 Baseline Comparison

All corrected runs use `execution_mode="realistic"` (drifted holdings, 1-day execution lag, identical `[0.0, 0.25]` caps, 5 bps transaction costs, and `fred_dtb3` cash-excess Sharpe).

| Strategy | Legacy CAGR | Legacy MaxDD | Legacy Raw Sharpe | Legacy Skip % | Realistic (Band 0.05) CAGR | Realistic (Band 0.05) MaxDD | Realistic (Band 0.05) Cash-Excess Sharpe | Realistic (Band 0.05) Skip % | Realistic (No Band) CAGR | Realistic (No Band) MaxDD | Realistic (No Band) Cash-Excess Sharpe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sample_mean_variance` | 13.48% | -30.02% | 0.841 | 99.2% | 11.37% | -29.61% | 0.672 | 39.2% | 11.24% | -28.79% | 0.670 |
| `equal_weight` | 8.99% | -22.11% | 0.828 | 99.2% | 9.05% | -21.85% | 0.655 | 25.8% | 8.91% | -22.14% | 0.643 |
| `wasserstein_proxy_min_var` | 6.88% | -22.88% | 0.839 | 90.0% | 8.81% | -25.09% | 0.675 | 85.0% | 8.53% | -25.01% | 0.664 |
| `drmv_regime_conditioned_min_var_hmm` | 7.90% | -20.63% | 0.851 | 79.2% | 7.93% | -20.73% | 0.634 | 63.3% | 8.11% | -21.57% | 0.621 |
| `drmv_regime_covariance_min_var_hmm` | 7.78% | -20.47% | 0.862 | 76.7% | 7.92% | -20.77% | 0.635 | 62.5% | 8.12% | -21.54% | 0.622 |
| `drmv_regime_covariance_min_var_mixture` | 7.30% | -19.56% | 0.872 | 77.5% | 7.64% | -19.82% | 0.643 | 62.5% | 7.55% | -20.86% | 0.614 |
| `drmv_paper_reference_min_var` | 7.17% | -20.07% | 0.872 | 56.7% | 7.51% | -19.76% | 0.645 | 39.2% | 7.16% | -20.07% | 0.627 |
| `drmv_regularized_min_var` | 7.07% | -19.75% | 0.878 | 77.5% | 7.51% | -19.83% | 0.647 | 39.2% | 7.17% | -19.92% | 0.630 |
| `inverse_vol` | 7.47% | -19.83% | 0.855 | 50.0% | 7.49% | -19.70% | 0.631 | 26.7% | 7.46% | -19.96% | 0.626 |
| `drmv_regime_conditioned_min_var` | 6.41% | -19.26% | 0.819 | 65.8% | 7.40% | -19.79% | 0.633 | 70.8% | 7.17% | -20.66% | 0.609 |
| `sample_min_var` | 5.12% | -17.24% | 0.755 | 99.2% | 5.77% | -16.91% | 0.510 | 99.2% | 5.72% | -17.30% | 0.509 |
| `shrinkage_min_var` | 5.11% | -17.24% | 0.754 | 99.2% | 5.77% | -16.91% | 0.509 | 99.2% | 5.73% | -17.30% | 0.511 |

### Impact of `no_trade_band_l1` (~99% Trade-Skip Rate) and 35% vs. 25% Cap

- **Drifted holdings cure most artificial trade skipping:** Under `no_trade_band_l1=0.05`, switching from undrifted legacy weights to drifted realistic weights drops `trade_skip_fraction` from **99.2% to 25.8%** (`equal_weight`), **99.2% to 39.2%** (`sample_mean_variance`), **77.5% to 39.2%** (`drmv_regularized_min_var`), and **50.0% to 26.7%** (`inverse_vol`). Only minimum-variance strategies (`sample_min_var`, `shrinkage_min_var`) remain at 99.2% skip under a 5% L1 band because low-volatility bond holdings drift slowly (`average_proposed_turnover = 0.0213`).
- **Disabling `no_trade_band_l1` (`0.05` -> `0.0`):** Increases average monthly turnover modestly (e.g., `equal_weight`: `0.0147` -> `0.0323`; `drmv_regularized_min_var`: `0.0133` -> `0.0184`; `inverse_vol`: `0.0165` -> `0.0337`) and reduces net CAGR slightly by **3–35 bps/year** across strategies due to higher trading costs (`annualized_return_cost_drag` rises from ~`0.5–1.1 bps` to ~`0.8–2.2 bps`) and losing the accidental momentum-drift tilt.
- **35% cap vs. 25% cap decomposition on `sample_mean_variance`:**
  - Legacy (35% cap, 0-day lag, undrifted, 99.2% skip): **13.48% CAGR**, **-30.02% MaxDD**.
  - Realistic (35% cap, 1-day lag, drifted, no band): **13.05% CAGR**, **-30.21% MaxDD**, **0.741 cash-excess Sharpe**.
  - Realistic (25% cap, 1-day lag, drifted, no band): **11.24% CAGR**, **-28.79% MaxDD**, **0.670 cash-excess Sharpe**.
  - Relaxing the single-asset cap from 25% to 35% contributed **+1.81% annualized return**, while zero-lag/undrifted legacy execution added **+0.43% annualized return**.

---

## 4. Static Exposure Benchmark for the 13.48% Run

In `outputs/cli_run/weights_sample_mean_variance.csv`, the initial `2016-01-07` rebalance allocated **35.0% SPY, 35.0% QQQ, 15.0% TLT, 15.0% VNQ** (70% US large-cap/tech equity) and then skipped all 119 subsequent rebalances. Under `execution_mode="realistic"` (1-day lag, drifted weights, 5 bps cost, no-trade band off):

| Portfolio / Benchmark | Net CAGR | Ann. Vol | Raw Sharpe | Cash-Excess Sharpe | Max Drawdown | Avg. Turnover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sample_mean_variance` (Legacy 35% cap) | 13.48% | 16.03% | 0.841 | — | -30.02% | 0.0083 |
| `static_35spy_35qqq_15tlt_15vnq` (Realistic) | 13.46% | 15.88% | 0.848 | 0.735 | -30.30% | 0.0266 |
| `sample_mv_35cap_noband` (Realistic 35% cap) | 13.05% | 15.11% | 0.863 | 0.741 | -30.21% | 0.0163 |
| `sample_mv_25cap_noband` (Realistic 25% cap) | 11.24% | 14.07% | 0.799 | 0.670 | -28.79% | 0.0184 |
| `static_25spy_25qqq_25tlt_25vnq` (Realistic 25% cap) | 10.42% | 13.91% | 0.749 | 0.623 | -30.69% | 0.0303 |
| `static_25spy_25qqq_15tlt_15vnq_20cash` (Realistic 25% cap + 20% T-bill) | 10.38% | 12.00% | 0.866 | 0.699 | -24.71% | 0.0238 |
| `cash_tbill_only` (`fred_dtb3`) | 2.24% | 0.12% | — | 0.000 | 0.00% | 0.0000 |

**Takeaway:** The 13.48% `sample_mean_variance` figure was **not** dynamic optimization alpha; a static `35% SPY / 35% QQQ / 15% TLT / 15% VNQ` portfolio earns **13.46% net CAGR** with virtually identical volatility (**15.88%**) and drawdown (**-30.30%**). Under a uniform 25% cap, no unlevered baseline strategy in the 2016–2025 audit achieved **~10% net CAGR** with **<=20% max drawdown**: strategies with <=20% drawdown (`drmv_regularized_min_var`, `inverse_vol`, `shrinkage_min_var`) earned **5.7%–7.5% net CAGR**, while strategies exceeding 10% net CAGR suffered **-24.7% to -30.7% drawdowns**.

---

## 5. Open Mandate Questions for Jean (Before Freezing Phase 2)

1. **Drawdown ceiling:** Confirm whether Jean's maximum acceptable drawdown is **10%**, **15%**, **20%**, or another threshold.
2. **Return definition & horizon:** Confirm that **10%** means USD compound annual total return (CAGR) net of trading costs over a multiyear horizon (e.g., 5–10 years).
3. **Fallback preference if 10% net CAGR is infeasible within his drawdown limit:** Given that 25%-capped unlevered ETF baselines with <=20% drawdown earned 5.7%–7.5% net CAGR in 2016–2025, would Jean prefer:
   - **(a)** Accepting a **lower return target** (e.g., 6%–8% net CAGR) at his agreed drawdown limit, **or**
   - **(b)** Permitting **modest leverage or expanded instruments** (e.g., managed futures / trend-following, credit/carry, or levered exposures) to pursue 10% net CAGR?
4. **Trading & universe constraints:** Confirm the 12-ETF long-only USD universe + T-bill cash sleeve, capital size, and whether monthly rebalancing with 1-day execution lag and 5 bps cost assumptions match his execution setup.
