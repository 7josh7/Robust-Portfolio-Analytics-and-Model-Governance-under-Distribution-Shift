# Frozen Phase 3 Experiment Specification (Pre-Registered Protocol)

**Status:** **FROZEN / PRE-REGISTERED** (locked in Ticket `#5` prior to executing *any* Phase 3 strategy evaluations or touching the 2007–2015 historical stress window)  
**Locked Configurations:** `configs/frozen_2x2_2016_2025.yaml`, `configs/frozen_2x2_2007_2015.yaml`  
**Locked Dataset Snapshot:** `data/frozen_2007_2025/` (`manifest.json` SHA-256 verified)  
**Upstream Evidence Synthesized:**
- Phase 1 Baseline Audit: `docs/research/phase1_baseline_audit.md`
- Phase 2A Paper-to-Code Map & Online Empirical Synthesis: `docs/research/phase2a_literature_and_code_map.md`
- Phase 2B Local Drive Library Reading Log: `docs/research/phase2b_local_drive_reading_log.md`
- Master Plan: `research-plan.md` (Sections 1–4)

> **Governance Guardrail (Arnott, Harvey & Markowitz 2019):** Zero strategy backtests or return evaluations have been executed on the 2007–2015 historical stress window at the time of this freeze. Every rule, signal definition, risk budget, position cap, benchmark, stress window, sensitivity grid, statistical test, and trial-logging column below is fixed *ex ante*. Any post-freeze modification in Phase 3 (`Ticket #6`) must be logged as a separate exploratory trial in `trial_log` and cannot alter the pre-registered primary verdict.

---

## 1. Mandate Context, Synthesis of Prior Phases, and Primary Hypotheses

### 1.1 Jean's Provisional Mandate
- **Return objective:** Approximately **10% USD nominal compound annual total return (net CAGR)** after trading costs and ETF expense ratios, over a multiyear horizon.
- **Investable instrument constraint:** Liquid, U.S.-listed, **long-only, unlevered ETFs** (`DEFAULT_UNIVERSE`, 12 cross-asset ETFs) plus a **short U.S. Treasury-bill cash sleeve** (dated 3-month T-bill proxy, cross-verified against `BIL`). **No leverage, no shorting, no futures/options.**
- **Primary risk metric:** **Maximum drawdown (MDD)**, evaluated against three illustrative drawdown ceilings until Jean confirms his hard limit: **10%**, **15%**, and **20%** (`-0.10`, `-0.15`, `-0.20`).
- **Secondary risk metrics:** Annualized volatility, cash-excess Sharpe ratio (Sharpe 1994), 95% expected shortfall (CVaR) at daily and 21-day horizons, drawdown recovery duration, portfolio concentration (HHI & top-3 share), turnover, and rolling 3-year CAGR.

### 1.2 Why This Exact 2×2 Experiment (Synthesis of Phases 1, 2A, and 2B)
1. **Phase 1 equal-footing audit (`2016–2025`):** Reproducing `outputs/cli_run/summary.csv` proved that `sample_mean_variance`'s headline 13.48% CAGR was a joint bug (35% cap + 99.17% trade-skip freeze into `35% SPY / 35% QQQ / 15% VNQ / 15% TLT`). Under equal 25% caps, drifted holdings, 1-day execution lag, disabled no-trade bands, and dated T-bill cash-excess Sharpe, **zero existing repository strategies clear 10% net CAGR inside 10%, 15%, or 20% max drawdown** (`drmv_regularized_min_var`: `7.17%` CAGR, `-19.92%` MDD, `0.631` SR; `inverse_vol`: `7.46%`, `-19.96%`, `0.627` SR; `equal_weight`: `8.91%`, `-22.14%`, `0.644` SR; `sample_mean_variance`: `11.24%`, `-28.79%`, `0.670` SR; `static_60_40`: `9.85%`, `-21.12%`, `0.732` SR).
2. **Phase 2A & 2B candidate triage:**
   - **GO — 12-month long-only ETF trend:** Cleanest zero-free-parameter ex ante economic signal (Moskowitz, Ooi & Pedersen 2012), adapted strictly as a **long-only drawdown-control / T-bill cash-rotation overlay** (avoiding futures short-side crisis-alpha assumptions flagged in Bohai 2016 and parameter-swept MA overfitting with `57%–83%` PBO flagged in Huatai 2019 Case 3).
   - **GO — Ledoit-Wolf shrinkage & Blanchet-Chen-Zhou DRMV:** Closed-form covariance shrinkage (Ledoit & Wolf 2004) provides a hyperparameter-free minimum-variance control and covariance stabilizer inside DRMV (`src/robust.py`, `src/selection.py`), tested directly against capped inverse-volatility and `1/N` (DeMiguel, Garlappi & Uppal 2009).
   - **NO-GO (Excluded from core 2×2):**
     - *Time-series volatility targeting* (Moreira & Muir 2017): fails both real-time OOS validation across 103 strategies (Cederburg et al. 2020) and Jean's unlevered cap (scaling down into cash lowers CAGR further below 10%).
     - *Cross-asset carry* (Koijen et al. 2018): requires futures roll/FX forward/option data unavailable in spot ETF prices and suffers synchronized crisis drawdowns.
     - *Wasserstein-Kelly / polyhedral log-optimal growth* (Li 2023; Hsieh 2024): maximizes asymptotic log-wealth with zero drawdown control; kept in literature/appendix only.
3. **Structural reality checks from Phase 2B:** Carver (*Systematic Trading*, Ch. 14 pp. 229–230) shows an unlevered diversified equity/bond ETF portfolio caps achievable volatility near ~`7.5%` unless bonds are dropped or leverage is added; Grinold & Kahn (Ch. 14 Table 14-1) show long-only + position caps compress effective IC by ~`72%`; Chan (2e pp. 60–61) and Grinold & Kahn (Ch. 17 p. 651) establish tight finite-sample power bounds (`681–2,739` days for MinTRL; `16` years for $t=2$ at $\text{IR}=0.5$).

### 1.3 Pre-Registered Primary Hypotheses & Go/No-Go Decision Rule
- **$H_1$ (Trend Signal Effect — Downside Control):** Applying the frozen 12-month long-only ETF trend filter with T-bill cash rotation reduces **maximum drawdown** (by at least `3.0` percentage points in magnitude) and improves **daily and 21-day 95% Expected Shortfall (CVaR)** relative to the matched always-eligible allocator (`trend_12m_capped_iv` vs. `always_eligible_capped_iv`, and `trend_12m_drmv` vs. `always_eligible_drmv`) across both `2016–2025` and the `2007–2015` GFC/Eurozone stress window, without collapsing cash-excess Sharpe below the matched always-eligible baseline.
- **$H_2$ (Allocator Effect — DRMV vs. Capped Inverse-Volatility):** Under identical eligibility sets, common risk budget $\bar{B}_t$, and total-portfolio 25% caps, regularized Wasserstein DRMV improves **cash-excess Sharpe** (statistically distinguishable via paired stationary block bootstrap at $\alpha = 0.05$) OR materially reduces **maximum drawdown / concentration (HHI & top-3 share)** relative to capped inverse-volatility (`always_eligible_drmv` vs. `always_eligible_capped_iv`, and `trend_12m_drmv` vs. `trend_12m_capped_iv`). If paired bootstrap 95% CIs span zero on both windows and drawdown/concentration gains are negligible, we reject $H_2$ and favor the simpler allocator by parsimony (DeMiguel et al. 2009; Arnott et al. 2019).
- **$H_3$ (Joint Mandate Feasibility & Paper-Trading Go/No-Go Decision Rule):** A candidate strategy is recommended for **live paper trading** *if and only if* ALL five criteria hold simultaneously:
  1. **Return & Drawdown Feasibility:** Achieves net CAGR $\ge 9.0\%$ (credible proximity to Jean's 10% target) while remaining within Jean's confirmed drawdown ceiling (or explicitly mapped against the illustrative **10% / 15% / 20%** thresholds) across **both** the `2016–2025` development window and the `2007–2015` out-of-regime stress window (no single-regime dependence).
  2. **Benchmark Superiority:** Outperforms or matches `static_60_40` and `equal_weight` on risk-adjusted net performance (cash-excess Sharpe or drawdown-adjusted Calmar/MDD within the ceiling), with transparent attribution separating passive equity/duration beta from timing/allocator alpha.
  3. **Execution & Cost Robustness:** Remains feasible and preserves its sign/ordering at **`15 bps` one-way transaction costs** (3× baseline), under **`2-day` execution lag**, and across nearby trend lookbacks (`189d–273d`) and DRMV target scales (`0.35–0.65`).
  4. **Statistical & Multiple-Testing Credibility:** Achieves Deflated Sharpe Ratio ($\text{DSR} \ge 0.90$ using the full logged trial count $N$) or positive paired block-bootstrap dominance against the closest passive control on drawdown/risk at the agreed ceiling, with Chan (2021) Example 3.6 truncation invariance verified.
  5. **Operational Realism:** Monthly turnover remains well inside Carver's cost speed limit ($\le 0.08$–$0.13$ SR/yr in trading costs) and all weights respect $0 \le w_{t,i} \le 0.25$ and $\sum_i w_{t,i} + w_{t,\text{cash}} = 1$.
  - **Otherwise (Fallback Verdict):** Label the evidence **INSUFFICIENT for 10% net CAGR within the stated drawdown ceiling**, report the exact empirical return/drawdown frontier, identify the **binding constraint** (e.g., unlevered volatility ceiling / cash drag / equity-beta drawdown), name the **strongest investable benchmark/candidate inside each drawdown ceiling (10%, 15%, 20%)**, and recommend explicit mandate revision options (lower CAGR target, higher drawdown ceiling, or expanded instruments / modest leverage).

---

## 2. Frozen 2×2 Strategy Matrix & Mathematical Specification

All four core strategies share the exact same 12-ETF `DEFAULT_UNIVERSE` (`SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, HYG, GLD, DBC, VNQ`), point-in-time active universe $U_t$ ($N_t = |U_t|$), 21-trading-day monthly rebalance schedule, 1-day execution lag, drifted daily holdings, 5 bps one-way transaction cost, disabled no-trade bands (`no_trade_band_l1 = full_rebalance_band_l1 = 0.0`), dated 3-month T-bill cash sleeve, and **25% total-portfolio per-asset cap**.

| Strategy ID | Signal Axis | Allocator Axis | Cash Sleeve Active? |
| :--- | :--- | :--- | :--- |
| `always_eligible_capped_iv` | Always-Eligible ($E_t = U_t$) | Capped Inverse-Volatility (exact water-filling, `cap_inverse_vol=True`) | Only if $0.25 N_t < 1$ (0% when $N_t \ge 4$) |
| `always_eligible_drmv` | Always-Eligible ($E_t = U_t$) | Regularized Wasserstein DRMV (`tune_drmv_regularized_min_variance`) | Only if $0.25 N_t < 1$ (0% when $N_t \ge 4$) |
| `trend_12m_capped_iv` | 12-Month Long-Only ETF Trend ($R^{(252)}_{t,i} > 0$) | Capped Inverse-Volatility on $E_t$ scaled to $\bar{B}_t$ | Yes ($w_{t,\text{cash}} = 1 - \bar{B}_t$) |
| `trend_12m_drmv` | 12-Month Long-Only ETF Trend ($R^{(252)}_{t,i} > 0$) | Regularized Wasserstein DRMV on $E_t$ scaled to $\bar{B}_t$ | Yes ($w_{t,\text{cash}} = 1 - \bar{B}_t$) |

### 2.1 Frozen 12-Month Long-Only ETF Trend Signal
At each rebalance signal close $t$ (corresponding to `signal_idx = rebalance_idx - 1`, the final trading day of the 252-day validation window `strat_val`), compute for every point-in-time active ETF $i \in U_t$ the exact compounded trailing **252-trading-day total return**:
$$R^{(252)}_{t,i} = \prod_{s = t - 251}^{t} (1 + R_{s,i}) - 1.$$
An active ETF $i \in U_t$ is **trend-eligible** if and only if its trailing 12-month total return is strictly positive:
$$E_t = \left\{ i \in U_t \;\middle|\; R^{(252)}_{t,i} > 0 \right\}.$$
Because `strat_val` ends strictly at close $t$ and fills execute at close $t+1$ (`execution_lag_days = 1`), the signal uses zero look-ahead information.

### 2.2 Common Eligible Risk Budget, Total-Portfolio 25% Cap, and Cash Policy
To isolate the allocator effect ($H_2$) cleanly from cash-timing differences, **both** trend-filtered strategies (`trend_12m_capped_iv` and `trend_12m_drmv`) receive the **identical** eligible risky capital budget $\bar{B}_t$ and identical cash weight $w_{t,\text{cash}} = 1 - \bar{B}_t$:
1. **Equal-weight reference allocation:** Assign each point-in-time active ETF $i \in U_t$ reference weight $w^{\text{ref}}_{t,i} = 1 / N_t$.
2. **Gross eligible risk budget:** Sum reference weights over trend-eligible assets:
   $$B_t = \sum_{i \in E_t} w^{\text{ref}}_{t,i} = \frac{|E_t|}{N_t} \in [0, 1].$$
   The ineligible share $1 - B_t$ moves immediately into the dated short Treasury-bill cash sleeve.
3. **Total-portfolio per-asset cap ($u_{\max} = 0.25$):** Every individual ETF weight must satisfy $0 \le w_{t,i} \le 0.25$ of **total portfolio capital** (risky sleeve + cash sleeve), *never* 25% of the eligible sleeve alone. Therefore, the maximum feasible risky capital deployable across $|E_t|$ assets is $0.25\,|E_t|$, yielding the **effective risky budget**:
   $$\bar{B}_t = \min\!\left(B_t,\; 0.25\,|E_t|\right), \qquad w_{t,\text{cash}} = 1 - \bar{B}_t.$$
   *(Note: for $N_t \ge 4$, $B_t = |E_t|/N_t \le 0.25\,|E_t|$ automatically so $\bar{B}_t = B_t$; the $\min(\cdot, 0.25\,|E_t|)$ safeguard enforces the cap strictly even for smaller active universes or alternative reference budgets such as the capped-IV reference-budget sensitivity test.)*
4. **Exact edge-case allocation rules:**
   - **Case $|E_t| = 0$ (no ETF passes trend):** $\bar{B}_t = 0$, $w_{t,i} = 0\;\forall i \in U_t$, $w_{t,\text{cash}} = 1.0$ (100% T-bills). No optimizer is called.
   - **Case $|E_t| = 1$ (single eligible ETF $i^*$):** Assign $w_{t,i^*} = \bar{B}_t$ directly, $w_{t,j} = 0\;\forall j \ne i^*$, and $w_{t,\text{cash}} = 1 - \bar{B}_t$. No QP/SOCP call is required.
   - **Case $|E_t| \ge 2$:** Compute the normalized unit-simplex upper bound on the eligible sleeve:
     $$\tilde{u}_t = \min\!\left(1.0,\; \frac{0.25}{\bar{B}_t}\right).$$
     Solve the unit-simplex allocator ($\sum_{i \in E_t} \tilde{w}_{t,i} = 1$, $0 \le \tilde{w}_{t,i} \le \tilde{u}_t$) restricted to columns $E_t$, then scale back to total-portfolio weights:
     $$w_{t,i} = \begin{cases} \bar{B}_t \cdot \tilde{w}_{t,i}, & i \in E_t, \\ 0, & i \notin E_t, \end{cases} \qquad w_{t,\text{cash}} = 1 - \sum_{i \in U_t} w_{t,i} = 1 - \bar{B}_t.$$
     By construction, $\tilde{w}_{t,i} \le \tilde{u}_t \le 0.25 / \bar{B}_t \implies w_{t,i} = \bar{B}_t \tilde{w}_{t,i} \le 0.25$ and $\sum_{i \in U_t} w_{t,i} = \bar{B}_t$ identically.

### 2.3 Allocator Implementation Details (Both Axes)
- **Capped Inverse-Volatility (`*_capped_iv`):** Uses exact iterative water-filling (`src.baselines.capped_inverse_volatility_weight`) on the training slice `strat_train[E_t]` (756-day window, matching the moment-estimation window of DRMV) with `upper_bound = 0.25` and `total_budget = \bar{B}_t` (equivalently `upper_bound = \tilde{u}_t, total_budget = 1.0` scaled by $\bar{B}_t$).
- **Regularized Wasserstein DRMV (`*_drmv`):** Uses `src.selection.tune_drmv_regularized_min_variance` on `(strat_train[E_t], strat_val[E_t])` with `bounds = (0.0, \tilde{u}_t)`, `drmv_target_method = "benchmark_fraction"`, `drmv_target_scale = 0.50`, `drmv_alpha_bar_rule = "delta_adjusted"`, `drmv_p_norm = 2`, `drmv_calibration_mode = "practical"`, `drmv_objective_mode = "production"`, and the exact grids locked in `configs/base.yaml`:
  - `drmv_delta_grid = [1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2e-2]`
  - `drmv_alpha_bar_scale_grid = [0.25, 0.5, 0.75, 1.0]`
  - `drmv_covariance_methods = ["ledoit_wolf", "oas", "ewma"]`
  - `turnover_penalty = 0.001` (for `trend_12m_drmv`, when passing `previous_weights` into the unit-simplex subproblem on $E_t$, restrict `previous_weights` to $E_t$; if their sum $> 0$, rescale to unit simplex on $E_t$, else pass `None`, so the turnover regularizer operates consistently inside the eligible simplex).

---

## 3. External Benchmarks (4 Controls)

All four external benchmarks execute on the **exact same trading calendar, OOS dates, drifted-holding simulator, 1-day execution lag, disabled no-trade bands, and 5 bps one-way transaction cost** (except `cash_tbill`, which incurs zero turnover/cost):

| Benchmark ID | Exact Definition | Purpose in Evaluation |
| :--- | :--- | :--- |
| `cash_tbill` | 100% dated 3-month U.S. Treasury bill (`tbill_daily_2003_2025.parquet`, `cash_return`) | Zero-risk opportunity-cost baseline (`cash_excess_sharpe = 0.0`) and cash-sleeve return reference |
| `equal_weight` | $w_{t,i} = 1 / N_t$ across all $N_t$ point-in-time active ETFs, monthly rebalanced | Canonical DeMiguel, Garlappi & Uppal (2009) $1/N$ control |
| `shrinkage_min_var` | Ledoit-Wolf minimum-variance QP (`src.baselines.fit_shrinkage_min_variance`), `bounds = (0.0, 0.25)` | Hyperparameter-free covariance-shrinkage risk-minimization control (Ledoit & Wolf 2004) |
| `static_60_40` | Fixed target `60% SPY / 40% IEF` (`0%` all other ETFs), monthly rebalanced with drifted holdings, 1-day lag, 5 bps cost | Investable passive balanced stock–bond benchmark (`SPY` and `IEF` are live across the entire `2003–2025` sample) |

---

## 4. Frozen Execution, Cost, and Window Protocol

### 4.1 Locked Configuration Parameters
Both `configs/frozen_2x2_2016_2025.yaml` and `configs/frozen_2x2_2007_2015.yaml` are bit-for-bit identical on every parameter except `start_date` and `end_date`:

| Parameter | Locked Value | Rationale |
| :--- | :--- | :--- |
| `raw_data_path` | `data/frozen_2007_2025/etf_prices_2003_2025.parquet` | Checksummed, dividend/split-adjusted total-return prices |
| `cash_data_path` | `data/frozen_2007_2025/tbill_daily_2003_2025.parquet` | Verified dated 3M T-bill daily returns (`BIL`-cross-checked) |
| `train_window` / `val_window` | `756` / `252` trading days | Preserves exact repository 3-yr train + 1-yr validation split |
| `rebalance_freq` | `21` trading days (~monthly) | Consistent monthly signal & rebalance cadence |
| `execution_mode` | `"realistic"` | Enforces drifted daily holdings, 1-day lag, and cash sleeve |
| `drift_weights` | `true` | Eliminates Phase 1 legacy free daily rebalancing artifact |
| `execution_lag_days` | `1` | Signal at close $t$, fill at close $t+1$, return from $t+2$ (`first_return_date`) |
| `no_trade_band_l1` / `full_rebalance_band_l1` | `0.0` / `0.0` | Bands disabled in core 2×2 so trend exits are never delayed; tested separately as sensitivity overlay |
| `bounds` / `sample_mv_upper_bound` | `[0.0, 0.25]` / `0.25` | Unified 25% total-portfolio per-asset cap |
| `cap_inverse_vol` | `true` | Exact water-filling 25% cap on inverse-volatility weights |
| `allow_cash_sleeve` | `true` | Unallocated capital earns dated T-bill daily return |
| `transaction_cost_bps` | `5.0` (one-way on executed L1 turnover) | Realistic liquid US ETF spread + slippage baseline (Chan 2e p. 73) |
| `point_in_time_universe` | `true` | Strictly excludes assets lacking `min_asset_history_days` clean returns before rebalance |
| `min_asset_history_days` | `504` (2 trading years) | Guarantees $\ge 252$ clean validation days + $\ge 252$ clean training days per active ETF |
| `seed` | `7` | Fixed RNG seed for reproducibility |

In Phase 3 (`Ticket #6`), the implementation must also pass **Chan (2021) Example 3.6 truncation invariance**: truncating the final $N = 60$ trading days must produce identical target weights and daily returns on the prefix, guaranteeing zero look-ahead leakage.

### 4.2 Evaluation Windows & Point-in-Time Universe Availability

| Window Role | Config File | Config Date Span | OOS Return Span & Rebalances | Point-in-Time Active Universe Schedule (`min_asset_history_days = 504`) | Governance Label |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Development Window (`2016–2025`)** | `configs/frozen_2x2_2016_2025.yaml` | `2012-01-01` to `2025-12-31` | `2016-01-08` to `2025-12-31` (`2,510` OOS days, `120` rebalances; first fill `2016-01-07`) | All **12 ETFs** active from first rebalance (`2016-01-07`) through `2025-12-31` | **Already Inspected (Development)** — cannot be cited as untouched OOS (Arnott et al. 2019) |
| **Historical Cross-Regime Stress Validation (`2007–2015`)** | `configs/frozen_2x2_2007_2015.yaml` | `2003-01-01` to `2015-12-31` | Full run: `2007-01-08` to `2015-12-31` (`2,263` OOS days, `108` rebalances; first fill `2007-01-05`). **Canonical April 2007 cut:** from first April 2007 rebalance (`2007-04-09` fill; OOS `2007-04-10` to `2015-12-31`), right alongside `HYG`'s `2007-04-11` inception. | Strictly point-in-time, zero look-ahead:<br>• **10 ETFs** from `2007-01-05` (`SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, VNQ`)<br>• **11 ETFs** from `2008-03-07` (`+ DBC`, 504th return `2008-02-07`)<br>• **12 ETFs** from `2009-05-07` (`+ HYG`, 504th return `2009-04-09`) | **Out-of-Regime Historical Bear-Market & Low-Rate Stress Check** — explicitly **NOT a blind holdout** (covers 2008 GFC, 2011 Eurozone crisis, and near-zero ZIRP rates) |
| **Balanced 12-ETF Subwindow (`2011–2015`)** | Subset of `frozen_2x2_2007_2015.yaml` | — | `2011-05-09` to `2015-12-31` (from rebalance `2011-05-06`, when `HYG` reaches full `756 + 252 = 1,008`d history) | All **12 ETFs** active with complete 1,008-day train+val history | Supplementary balanced-universe check isolating post-2011 Eurozone crisis & low-rate regime |

---

## 5. Required Metrics, Stress Windows, Sensitivity Grid, and Statistical Inference

### 5.1 Mandatory Performance, Risk, Exposure, and Concentration Metrics
Every strategy and benchmark on each window (`2016–2025`, `2007–2015` canonical April 2007–Dec 2015 & full Jan 2007–Dec 2015, and balanced `2011–2015`) must report:
1. **Net CAGR** (`annualized_return`, geometric compounded net return, `252` trading days/yr).
2. **Maximum Drawdown & Recovery Time** (`max_drawdown_recovery_info`: MDD, peak date, trough date, recovery date, peak-to-trough days, trough-to-recovery days, peak-to-recovery days, `recovered` boolean).
3. **Annualized Volatility** (`std(r_t, ddof=1) * sqrt(252)`).
4. **Cash-Excess Sharpe Ratio (Sharpe 1994)** (`cash_excess_sharpe`: $\sqrt{252}\,\bar D / s_D$ where $D_t = r_t - r_{f,t}$, plus daily excess Sharpe $\bar D / s_D$).
5. **95% Expected Shortfall (CVaR) — Two Stated Horizons:**
   - **Daily 95% ES (`cvar_5pct_1d`):** mean of daily net returns in the bottom 5% tail (`cvar(r, alpha=0.05)`).
   - **21-Day (Monthly) 95% ES (`cvar_5pct_21d`):** mean of rolling/non-overlapping 21-trading-day compounded net returns in the bottom 5% tail (capturing multi-week crisis persistence).
6. **Concentration Metrics:** Mean & max **Herfindahl-Hirschman Index (HHI)** ($\sum_i w_{t,i}^2$ over risky ETFs, and including cash), mean & max **Top-3 ETF Weight Share**, and **Max Single-Asset Weight** (verifying $\le 0.25$ at every rebalance).
7. **Cash & Asset-Class Exposures + Factor Attribution (Grinold & Kahn Ch. 17):**
   - Average, median, and max **cash weight** ($w_{t,\text{cash}}$).
   - Average **equity sleeve weight** (`SPY + QQQ + IWM + EFA + EEM`) and **duration / fixed-income sleeve weight** (`TLT + IEF + LQD`).
   - Excess-return multivariate & univariate OLS betas to **`SPY`** and **`IEF`**, $R^2$, and **Newey-West HAC annualized excess alpha** ($t$-stat and $p$-value, `lags=5`).
8. **Turnover & Cost Drag:** Mean per-rebalance L1 executed turnover (`avg_turnover`), annualized turnover (`avg_turnover * 12`), and annualized transaction-cost drag (bps/yr).
9. **Rolling 3-Year (`756`-trading-day) Net CAGR:** Min, 25th percentile, median, 75th percentile, max, and fraction of rolling 3-year windows achieving $\ge 10\%$ net CAGR.

### 5.2 Prespecified Historical Stress Windows (6 Regimes)
Evaluate compounded return, max drawdown, average cash weight, and realized volatility inside all six pre-registered market-stress windows:

| Stress Window ID | Calendar Date Range | Historical Regime | Primary Evaluation Window |
| :--- | :--- | :--- | :--- |
| `2008_gfc` | `2007-10-09` to `2009-03-09` | Global Financial Crisis (equity/credit collapse, flight to Treasuries) | `2007–2015` |
| `2011_eurozone` | `2011-05-02` to `2011-10-03` | European Sovereign Debt Crisis & U.S. AAA Downgrade | `2007–2015` & `2011–2015` |
| `2015_2016_china_oil` | `2015-05-21` to `2016-02-11` | China Devaluation, Commodity Crash & HY Credit Stress | `2007–2015` (`2015-05-21..2015-12-31`) & `2016–2025` (`2016-01-08..2016-02-11`) |
| `2018_q4` | `2018-09-21` to `2018-12-24` | Federal Reserve QT & Q4 Equity Correction | `2016–2025` |
| `2020_covid` | `2020-02-19` to `2020-03-23` | COVID-19 Liquidity Crash (sharp V-shaped shock) | `2016–2025` |
| `2022_rate_shock` | `2022-01-03` to `2022-10-12` | 2022 Inflation & Simultaneous Equity–Bond Drawdown | `2016–2025` |

### 5.3 Prespecified Sensitivity & Execution-Overlay Grid
All sensitivity perturbations are run on the core 2×2 strategies (and logged in `trial_log` with `category = "sensitivity"` so they enter the DSR trial count $N$):

| Sensitivity Axis | Prespecified Grid / Perturbations | What It Tests |
| :--- | :--- | :--- |
| **Transaction costs & slippage** | `0, 5 (base), 10, 15, 25, 50` bps one-way on risky ETF turnover, **plus** explicit **T-bill leg cost** sensitivity (`5` bps and `15` bps applied to $|\Delta w_{t,\text{cash}}|$ to model trading `BIL` ETF instead of fee-free sweep cash) | Implementation shortfall & break-even cost (Perold 1988; Chan 2e Ch. 3) |
| **Execution no-trade band overlay** | `(no_trade_band_l1, full_rebalance_band_l1) = (0.02, 0.02)` and legacy `(0.05, 0.20)` vs. `(0.0, 0.0)` core baseline | Whether turnover bands cut costs or delay defensive trend exits / breach 25% caps |
| **Execution lag** | `1d` (baseline), `2d`, `5d` (`execution_lag_days` in `{1, 2, 5}`) | Signal decay & operational fill-delay robustness |
| **Trend lookback & skip-month** | `189d` (9m), `252d` (12m baseline), `273d` (13m), and **`12m-skip-1m`** (trailing 231d ending at $t-21$, skipping the most recent month) | Smoothness of parameter neighborhood & short-term reversal sensitivity (Chan 2e Ch. 3) |
| **Rebalance frequency** | `21d` (monthly baseline) vs. `63d` (quarterly) | Turnover reduction vs. slower crisis de-risking |
| **Reference risk-budget rule** | Equal-weight `|E_t| / N_t` (baseline) vs. **capped-IV reference budget** ($B_t^{\text{IV}} = \sum_{i \in E_t} w^{\text{IV}}_{t,i}$) | Sensitivity of cash weight & risk allocation to reference budget definition |
| **DRMV target return scale** | `drmv_target_scale` in `{0.35, 0.50 (base), 0.65}` | Stability of DRMV performance across return-hurdle calibration |

### 5.4 Statistical Inference & Multiple-Testing Protocol
- **Paired Stationary Block Bootstrap (Politis & Romano 1994):** Run `src.evaluation.paired_bootstrap_comparison` on matched daily return dates with locked parameters **`n_boot=2000`**, **`avg_block=21.0`** (expected 1-month block matching rebalance horizon & monthly autocorrelation), **`seed=7`**, and 95% two-sided percentile CIs (`ci=0.95`) for:
  - Cash-excess Sharpe difference ($\Delta \text{SR}$)
  - Net CAGR difference ($\Delta \text{CAGR}$)
  - Maximum drawdown difference ($\Delta \text{MDD}$)
  - Primary pre-registered pairs:
    1. `trend_12m_capped_iv` vs. `always_eligible_capped_iv` ($H_1$)
    2. `trend_12m_drmv` vs. `always_eligible_drmv` ($H_1$)
    3. `always_eligible_drmv` vs. `always_eligible_capped_iv` ($H_2$)
    4. `trend_12m_drmv` vs. `trend_12m_capped_iv` ($H_2$)
    5. Best 2×2 candidate vs. `static_60_40`, `equal_weight`, and `shrinkage_min_var` ($H_3$)
- **Asymptotic Parametric Cross-Check:** **Jobson-Korkie-Memmel** test (`src.evaluation.jobson_korkie_memmel_test`, using the Phase 1 Memmel 2003 Eq. 1 variance correction) on dated cash-excess returns for every pair above.
- **Probabilistic & Deflated Sharpe Ratio (Bailey & López de Prado 2014):** Compute `probabilistic_sharpe_ratio` and `deflated_sharpe_ratio` (`src/evaluation.py`) on daily cash-excess returns using the **complete logged trial count $N$** across all rows in `trial_log` for that evaluation window (including core 2×2, benchmarks, and every sensitivity run — never cherry-picking $N = 4$).
- **Inference Limitations Across Regimes:** Explicitly report finite-sample uncertainty alongside point estimates. Per Grinold & Kahn (Ch. 17 p. 651, $\text{SE}(\text{IR}) \approx 1/\sqrt{Y}$) and Chan (2e p. 61, MinTRL), a 9–10 year window has low power to separate Sharpe differences smaller than ~`0.30–0.40`, and stationary block resampling assumes weak stationarity whereas `2007–2015` (ZIRP + GFC) and `2016–2025` (US mega-cap bull + 2022 inflation shock) represent distinct macro regimes.

---

## 6. Frozen Trial-Logging Schema (`trial_log.csv` / `trial_log.jsonl`)

Every single backtest execution in Phase 3 (core 2×2, external benchmarks, sensitivity perturbations, and any diagnostic/exploratory runs — including failed or inferior runs) **must** append one record per `(window, strategy_id, config)` run to `results/phase3_2x2/trial_log.csv` (and mirrored `trial_log.jsonl`) using this exact **19-column schema**:

| # | Column Name | Type | Description / Allowed Values |
| ---: | :--- | :--- | :--- |
| 1 | `trial_id` | `string` | Unique monotonic identifier (e.g., `P3-2016_2025-0001`) |
| 2 | `timestamp_utc` | `string` | ISO-8601 UTC execution timestamp (`YYYY-MM-DDTHH:MM:SSZ`) |
| 3 | `ticket` | `string` | Issue/ticket reference (e.g., `#6`) |
| 4 | `phase` | `string` | Research phase label (e.g., `phase3_2x2`) |
| 5 | `window` | `string` | Evaluation window ID (`2016_2025`, `2007_2015_apr`, `2007_2015_full`, `2011_2015_balanced`) |
| 6 | `strategy_id` | `string` | Canonical ID (`always_eligible_capped_iv`, `always_eligible_drmv`, `trend_12m_capped_iv`, `trend_12m_drmv`, `cash_tbill`, `equal_weight`, `shrinkage_min_var`, `static_60_40`, or sensitivity suffix) |
| 7 | `category` | `string` | Enum: `core_2x2`, `benchmark`, `sensitivity`, `diagnostic` |
| 8 | `config_hash` | `string` | First 16 hex chars of SHA-256 of canonical serialized config JSON |
| 9 | `cost_bps` | `float` | One-way transaction cost in basis points (e.g., `5.0`) |
| 10 | `execution_lag_days` | `int` | Execution lag in trading days (`1`, `2`, `5`) |
| 11 | `no_trade_band_l1` | `float` | L1 no-trade band threshold (`0.0` in core runs) |
| 12 | `parameter_notes` | `string` | Free-text summary of any sensitivity perturbation (e.g., `base`, `lookback=189d`, `skip_1m`, `tbill_leg_cost=5bps`) |
| 13 | `net_cagr` | `float` | Annualized geometric net CAGR (decimal, e.g., `0.0850`) |
| 14 | `ann_vol` | `float` | Annualized daily return volatility (decimal) |
| 15 | `cash_excess_sharpe` | `float` | Annualized Sharpe (1994) cash-excess Sharpe ratio |
| 16 | `daily_sharpe_excess` | `float` | Non-annualized daily cash-excess Sharpe ratio (input to PSR/DSR) |
| 17 | `max_drawdown` | `float` | Peak-to-trough maximum drawdown (negative decimal, e.g., `-0.1450`) |
| 18 | `cvar_5pct` | `float` | Daily 95% expected shortfall / CVaR (negative decimal) |
| 19 | `avg_turnover` | `float` | Mean per-rebalance L1 executed turnover (decimal) |

---

## 7. Frozen Dataset Provenance & Integrity Verification (`data/frozen_2007_2025/`)

Prepared deterministically via `scripts/prepare_frozen_dataset.py` and logged in `data/frozen_2007_2025/manifest.json` (UTC timestamp `2026-12-01T21:30:00Z` / verified zero strategy backtests executed).

### 7.1 Locked Snapshot Checksums & Source Provenance

| Artifact | Shape | Date Range | Size (Bytes) | SHA-256 Checksum | Source & Cleaning Provenance |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `data/frozen_2007_2025/etf_prices_2003_2025.parquet` | `5,787 × 14` | `2003-01-02` to `2025-12-31` | `562,816` | `7fc741fba0dc887b3694e844df926e7824c62df37af386d563e68bbfd60d7fbd` | Yahoo Finance v8 Chart JSON (`auto_adjust=True`); cleaned via `clean_price_panel(max_missing_frac=0.05, forward_fill_limit=3, preserve_pre_inception=True)` |
| `data/frozen_2007_2025/tbill_daily_2003_2025.parquet` | `5,787 × 3` | `2003-01-02` to `2025-12-31` | `98,648` | `987ae28b224680976e72d732f8a54ab5e3655d1bed7c7921a46faff0843420c2` | Columns: `discount_yield_pct`, `cash_return`, `source`. Primary FRED `DTB3` timed out after 2 attempts; fell back cleanly to Yahoo `^IRX` (13-week T-bill bank-discount yield). Converted via `convert_tbill_discount_to_daily_return(maturity_days=91, year_basis=360)` with 1-day ex-ante lag (`0` nulls; `7` negative-yield days during Mar 19–27, 2020 COVID flight-to-safety, min `-0.105%`, max `5.348%`, mean `1.649%`). |

### 7.2 Per-Ticker Inception Dates, Post-Inception Missingness, and Point-in-Time Schedule

| Ticker | Role | `first_valid_date` | `last_valid_date` | Post-Inception Obs | Post-Inception Missing | 504th Daily Return Date | Active in `2007–2015` From |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `SPY` | Default (US Large-Cap) | `2003-01-02` | `2025-12-31` | 5,787 | `0` (`0.0%`) | `2005-01-03` | `2007-01-05` |
| `QQQ` | Default (US Nasdaq-100) | `2003-01-02` | `2025-12-31` | 5,787 | `0` (`0.0%`) | `2005-01-03` | `2007-01-05` |
| `IWM` | Default (US Small-Cap) | `2003-01-02` | `2025-12-31` | 5,787 | `0` (`0.0%`) | `2005-01-03` | `2007-01-05` |
| `EFA` | Default (Intl Developed) | `2003-01-02` | `2025-12-31` | 5,787 | `0` (`0.0%`) | `2005-01-03` | `2007-01-05` |
| `EEM` | Default (Emerging Mkts) | `2003-04-14` | `2025-12-31` | 5,717 | `0` (`0.0%`) | `2005-04-14` | `2007-01-05` |
| `TLT` | Default (20+ Yr UST) | `2003-01-02` | `2025-12-31` | 5,787 | `0` (`0.0%`) | `2005-01-03` | `2007-01-05` |
| `IEF` | Default (7–10 Yr UST) | `2003-01-02` | `2025-12-31` | 5,787 | `0` (`0.0%`) | `2005-01-03` | `2007-01-05` |
| `LQD` | Default (IG Corp Credit) | `2003-01-02` | `2025-12-31` | 5,787 | `0` (`0.0%`) | `2005-01-03` | `2007-01-05` |
| `HYG` | Default (HY Credit — **Binding**) | **`2007-04-11`** | `2025-12-31` | 4,713 | `0` (`0.0%`) | `2009-04-09` | `2009-05-07` |
| `GLD` | Default (Gold) | `2004-11-18` | `2025-12-31` | 5,313 | `0` (`0.0%`) | `2006-11-17` | `2007-01-05` |
| `DBC` | Default (Commodities) | `2006-02-06` | `2025-12-31` | 5,008 | `0` (`0.0%`) | `2008-02-07` | `2008-03-07` |
| `VNQ` | Default (US REITs) | `2004-09-29` | `2025-12-31` | 5,349 | `0` (`0.0%`) | `2006-09-28` | `2007-01-05` |
| `SHY` | Cross-check (1–3 Yr UST) | `2003-01-02` | `2025-12-31` | 5,787 | `0` (`0.0%`) | — | Cross-check only |
| `BIL` | Cross-check (1–3M T-Bill ETF) | `2007-05-30` | `2025-12-31` | 4,679 | `0` (`0.0%`) | — | Cross-check only |

- **Inception confirmation:** All 12 `DEFAULT_UNIVERSE` ETFs exist on or before **`2007-04-11`** (`HYG` binding inception), with **0.00% post-inception missingness** across all 14 tickers and strict preservation of pre-inception `NaN`s (no backfilling).

### 7.3 Quality Audits: Split/Jump Check, `BIL` Cash Cross-Check, and `raw_prices.parquet` Reconciliation
1. **Split/Distribution Jump & `>4σ` Outlier Audit:**
   - `split_adjusted_jump_flags(prices, threshold=0.25)` returned **0 flagged jumps** across all 14 ETFs over 23 years (`2003–2025`).
   - Largest single-day moves are documented systemic crisis sessions: `EEM +22.77%` (`2008-10-13`, global bank bailout rally), `EEM +20.93%` (`2008-10-28`), `VNQ -19.51%` (`2008-12-01`), `VNQ -17.73%` (`2020-03-16`, COVID crash), and `LQD +9.77% / -9.11%` (`2008-09-29..30`, Lehman/TARP shock). Zero data errors detected.
2. **Dated T-Bill Return-Convention Cross-Check vs. Investable `BIL` ETF:**
   - **`2007-06-01` to `2025-12-30` (`4,676` days):** compounded `cash_return` = **`1.4224%/yr`** vs. `BIL` ETF = **`1.3057%/yr`** (spread = **`+11.67 bps/yr`**, daily TE `49.21 bps/yr`).
   - **`2016-01-07` to `2025-12-30` (`2,510` days):** compounded `cash_return` = **`2.2309%/yr`** vs. `BIL` ETF = **`2.0475%/yr`** (spread = **`+18.34 bps/yr`**, daily TE `27.22 bps/yr`).
   - **`2007-06-01` to `2015-12-31` (`2,163` days):** compounded `cash_return` = **`0.4940%/yr`** vs. `BIL` ETF = **`0.4560%/yr`** (spread = **`+3.80 bps/yr`**, daily TE `66.13 bps/yr`).
   - All windows track closely within `BIL`'s ~14 bps expense ratio plus minor short-bill duration/roll friction, confirming our bank-discount-to-daily-return formula (`convert_tbill_discount_to_daily_return`) is exact.
3. **Reconciliation Against Cached `data/raw_prices.parquet` (`2012-01-04` to `2025-12-30`, `3,518` return days × 12 ETFs):**
   - Cached reference SHA-256: `eb11c09b5f194970c08e9d439f1192c2ebc223e02a8a2da1506862a27f9c75a6`.
   - Overall maximum absolute daily return difference: **`1.96e-6`** (`0.02 bps`, on `TLT` `2016-08-16`); overall median: **`1.39e-7`**; `0` cells differ by `> 1 bp`; **`0.00 bps` CAGR difference** on every single ETF (`GLD` is bit-for-bit `0.0`).
   - Confirms complete numerical continuity between Phase 1's 2016–2025 audit and Phase 3's frozen 2003–2025 snapshot.
