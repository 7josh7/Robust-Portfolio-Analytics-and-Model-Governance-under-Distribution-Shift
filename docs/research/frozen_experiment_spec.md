# Frozen 2×2 Experiment Specification (Phase 3 Pre-Registration)

**Status:** FROZEN (Pre-registered prior to any Phase 3 strategy evaluation)  
**Config file:** [`configs/frozen_2x2.yaml`](../../configs/frozen_2x2.yaml)  
**Dataset manifest:** [`docs/research/dataset_2007_2025_manifest.md`](dataset_2007_2025_manifest.md)  
**Synthesizes:** [`phase1_baseline_audit.md`](phase1_baseline_audit.md), [`literature_and_paper_to_code_map.md`](literature_and_paper_to_code_map.md), [`local_library_review.md`](local_library_review.md)

---

## 1. Mandate, Primary Hypotheses, and Decision Criteria

### 1.1 Provisional Mandate Assumptions (`research-plan.md`)
- **Return target:** ~10% USD compound annual total return (net CAGR) after trading costs over a multiyear horizon.
- **Investable universe & constraints:** 12 liquid long-only USD ETFs (`SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, HYG, GLD, DBC, VNQ`) plus a short Treasury-bill cash sleeve (`fred_dtb3`), with **no leverage** and **no shorting**.
- **Risk measures:** Maximum drawdown (primary), annualized volatility, cash-excess Sharpe ratio, and 95% expected shortfall / CVaR (secondary). Illustrative drawdown scenarios: **10%**, **15%**, and **20%**.

### 1.2 Pre-Registered Hypotheses
- **$H_1$ (Trend drawdown control):** Adding a 12-month long-only ETF time-series momentum filter (moving ineligible assets' risk budget to short T-bills) reduces maximum drawdown and 95% expected shortfall relative to the corresponding always-eligible allocator, without requiring leverage or shorting.
- **$H_2$ (Allocator incremental value):** Under identical `[0.0, 0.25]` total-portfolio caps, 1-day execution lag, drifted weights, and `no_trade_band_l1=0.0`, `drmv_regularized_min_var` improves risk-adjusted return (cash-excess Sharpe) or drawdown over capped `inverse_vol` and naive benchmarks (`equal_weight`, `shrinkage_min_var`).
- **$H_3$ (10% CAGR feasibility under drawdown limits):** Neither always-eligible nor 12-month trend-filtered long-only unlevered allocations achieve both $\ge 10\%$ net USD CAGR and $\le 20\%$ maximum drawdown consistently across both 2016–2025 and 2007–2015 without concentrating beyond 25% per asset or adding leverage.

### 1.3 Explicit Decision Criteria
- **Recommend for paper trading** only if a candidate achieves:
  1. Net CAGR $\approx 10\%$ (or the highest net CAGR within Jean's agreed drawdown limit of 10%/15%/20%),
  2. Consistent behavior across both 2016–2025 and the 2011–2015 / 2008–2015 out-of-regime stress check,
  3. Survival under `15–25 bps` cost stress, `2-day` execution lag, and nearby lookback perturbations (`189 / 252 / 315` days), and
  4. Positive Deflated Sharpe Ratio (DSR) / paired block bootstrap evidence against `equal_weight` and `static_60_40_spy_ief`.
- **Label evidence insufficient / mandate infeasible as stated** if 10% net CAGR cannot be reached within the 10%/15%/20% drawdown limits without leverage, or if performance depends on a single regime. Report the strongest achievable net CAGR at each drawdown tier (10%, 15%, 20%) and the binding constraint.

---

## 2. Frozen 2×2 Strategy Matrix & External Benchmarks

### 2.1 Core 2×2 Design

| | **Simple Weights (`inverse_vol`)** | **Robust Mean–Variance (`drmv_regularized_min_var`)** |
| :--- | :--- | :--- |
| **Always Eligible** | `always_eligible_inverse_vol` | `always_eligible_drmv_regularized` |
| **12-Month Trend Filtered** | `trend_12m_inverse_vol` | `trend_12m_drmv_regularized` |

- **Literature exclusions (frozen for Phase 3):** Volatility targeting (Moreira & Muir 2017; Cederburg et al. 2020), cross-asset carry (Koijen et al. 2018), and Wasserstein–Kelly (Li 2023; Hsieh 2024) are excluded from the core 2×2 experiment per [`literature_and_paper_to_code_map.md`](literature_and_paper_to_code_map.md#L163-L172).

### 2.2 External Benchmarks (Matched Dates, Drifted Weights, 1-Day Lag, Realistic Costs)
1. **`cash_tbill_only`:** 100% allocated to `fred_dtb3` daily effective T-bill returns (0 turnover, 0% drawdown).
2. **`equal_weight`:** $1/12$ per ETF, rebalanced every 21 trading days.
3. **`shrinkage_min_var`:** Ledoit–Wolf (2004) minimum-variance portfolio with `[0.0, 0.25]` bounds.
4. **`static_60_40_spy_ief`:** Static 60% `SPY` / 40% `IEF` investable stock–bond benchmark, rebalanced every 21 trading days (note: exempt from the 25% single-asset cap because it is an explicit 2-asset external benchmark).

---

## 3. Frozen Signal, Risk-Budget, Cash, and Execution Rules

1. **12-Month Trend Signal (`trend_lookback_days=252`, `trend_skip_days=0`, `trend_threshold=0.0`):**
   - On rebalance signal date $t$ (using adjusted close prices through close $t$), asset $i$ is **eligible** ($i \in E_t$) iff its trailing 252-trading-day total return is strictly positive:
     $$R_{i,t}^{(252)} = \frac{P_{i,t}}{P_{i,t-252}} - 1 > 0.0.$$
   - Single canonical rule frozen to avoid lookback-selection overfitting (Huatai CSCV Case 3; Chan Ch. 3).
2. **Eligible Risk-Budget Rule & Short T-Bill Cash Policy (`allow_cash=true`, `cash_source="fred_dtb3"`):**
   - Compute the common full-universe reference allocation $w_t^{\mathrm{ref}}$ on all 12 ETFs using capped inverse-volatility (`bounds=[0.0, 0.25]`, `vol_lookback=252` or `train_window`, normalized to sum to 1.0).
   - Define the **eligible risk budget** as $B_t = \sum_{i \in E_t} w_{i,t}^{\mathrm{ref}} \in [0, 1]$.
   - For `trend_12m_inverse_vol`: set $w_{i,t} = w_{i,t}^{\mathrm{ref}}$ for $i \in E_t$ and $w_{i,t} = 0$ for $i \notin E_t$.
   - For `trend_12m_drmv_regularized`: solve `tune_drmv_regularized_min_variance` on the eligible subset $E_t$ subject to total-portfolio per-asset bounds $0 \le w_{i,t} \le 0.25$ and total risky budget $\sum_{i \in E_t} w_{i,t} = \min(B_t, 0.25 \cdot |E_t|)$ (with $w_{i,t} = 0$ for $i \notin E_t$).
   - **Cash residual:** Any unallocated capital $w_{\mathrm{cash}, t} = 1 - \sum_{i=1}^{12} w_{i,t} \ge 0$ is invested in the dated `fred_dtb3` T-bill return series (`src/data.py:discount_yield_to_daily_return`). If $|E_t| = 0$, $w_{\mathrm{cash},t} = 1.0$.
3. **Total-Portfolio 25% Cap:** `bounds: [0.0, 0.25]` applies to total portfolio capital, never re-normalized to 100% inside a small eligible sleeve.
4. **No-Trade Band Disabled in Core Test:** `no_trade_band_l1 = 0.0`, `full_rebalance_band_l1 = 0.0` so execution bands do not delay trend exits or distort attribution.
5. **Execution Engine:** `execution_mode = "realistic"`, `drift_weights = true`, `execution_lag_days = 1` (signal at close $t$, fill at close $t+1$), `rebalance_freq = 21` trading days, `transaction_cost_bps = 5.0` one-way on executed L1 turnover against pre-trade drifted weights.

---

## 4. Evaluation Windows, Sensitivity Grid, and Statistical Inference

### 4.1 Sample Splits (Strict Anti-Leakage Discipline)
- **Development window (already inspected in Phase 1):** `2016-01-07` to `2025-12-30` (2,510 trading days, 120 rebalances).
- **Out-of-regime historical stress check (NOT a blind holdout):**
  - `2011-04-14` to `2015-12-31` for all strategies requiring the full `756d train + 252d val` warmup (`2007-04-11` to `2011-04-13`).
  - `2008-04-11` to `2015-12-31` additionally for 252-day-warmup strategies (`always_eligible_inverse_vol`, `trend_12m_inverse_vol`, `equal_weight`, `static_60_40_spy_ief`, `cash_tbill_only`) to cover the 2008–2009 GFC.
  - **Zero strategy evaluations** on 2007–2015 are permitted in Ticket #5; all evaluations occur in Ticket #6 under this frozen spec.

### 4.2 Prespecified Sensitivity & Stress Tests
- **Transaction costs / slippage:** `0.0, 5.0 (base), 15.0, 25.0 bps` one-way.
- **Execution-overlay band sensitivity:** `(no_trade_band_l1, full_rebalance_band_l1) ∈ {(0.0, 0.0), (0.05, 0.20), (0.10, 0.25)}`.
- **Execution lag sensitivity:** `execution_lag_days ∈ {1, 2}`.
- **Nearby trend lookback perturbations:** `trend_lookback_days ∈ {189, 252, 315}`.
- **Stress subwindows:** GFC (`2008-05-01`–`2009-03-31`), European debt crisis (`2011-05-02`–`2011-10-03`), COVID (`2020-02-19`–`2020-04-30`), 2022 inflation/rate-hike (`2022-01-03`–`2022-10-14`).

### 4.3 Statistical Inference & Trial-Logging Schema
- **Paired stationary block bootstrap (`src/evaluation.py`):** `n_boot = 2000`, `avg_block_days = 21.0`, `seed = 7`, `ci = 0.95` on matched dates against `equal_weight` and `static_60_40_spy_ief`.
- **Deflated Sharpe Ratio (DSR):** Compute DSR using `core_trials = 8` (4 core 2×2 strategies + 4 benchmarks) AND using the **total count of all evaluated variants** (including all cost/band/lag/lookback sensitivity runs).
- **Required trial-log schema (`outputs/frozen_2x2/trial_log.csv`):**
  `trial_id, timestamp_utc, window_name, start_date, end_date, strategy_name, is_core_2x2, is_benchmark, trend_lookback_days, execution_lag_days, transaction_cost_bps, no_trade_band_l1, full_rebalance_band_l1, net_cagr, ann_vol, cash_excess_sharpe, max_drawdown, recovery_days, cvar_95_daily, avg_turnover, avg_cash_weight, equity_beta_spy, duration_beta_tlt, dsr_core_8, dsr_all_trials, notes`
