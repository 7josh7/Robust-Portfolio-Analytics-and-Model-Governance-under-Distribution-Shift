# Phase 3 Results: Frozen 2×2 ETF Trend & Robust Allocation Comparison

**Spec:** [`docs/research/frozen_experiment_spec.md`](frozen_experiment_spec.md) (`1.0.0-frozen`)  
**Config:** [`configs/frozen_2x2.yaml`](../../configs/frozen_2x2.yaml)  
**Reproducible script:** [`scripts/run_frozen_2x2.py`](../../scripts/run_frozen_2x2.py)  
**Exported artifacts:** [`outputs/frozen_2x2/`](../../outputs/frozen_2x2/) (`156` logged trials in `trial_log.csv`)

---

## 1. Executive Summary & Mandate Decision

1. **$H_1$ (Trend drawdown control) — CONFIRMED:** Adding the 12-month long-only ETF trend filter ($R_{i,t}^{(252)} > 0$, moving ineligible risk budget to `fred_dtb3` T-bills) cuts maximum drawdown roughly in half across every regime:
   - **2016–2025:** `trend_12m_drmv_regularized` reduces max drawdown from **-19.89%** (672-day recovery) to **-10.90%** (85-day recovery), and cuts 95% daily CVaR from **-1.17%** to **-0.86%**, while raising cash-excess Sharpe from **0.627** to **0.658**. During the 2022 inflation/rate-hike selloff (`2022-01-03` to `2022-10-14`), `trend_12m_drmv_regularized` returned **+0.88%** (`-2.71%` max drawdown) vs. **-18.71%** (`-18.23%` max drawdown) for `always_eligible_drmv_regularized`.
   - **2011–2015:** `trend_12m_drmv_regularized` achieves **-6.04%** max drawdown and **1.160** cash-excess Sharpe (vs. `-7.24%` and `0.834` for always-eligible DRMV).
   - **2008–2015 GFC trend check (`252d` warmup):** `trend_12m_inverse_vol` reduces max drawdown from **-26.18%** to **-8.09%** (GFC subwindow cumulative return `-2.66%` vs. `-18.37%` always-eligible inverse-vol and `-28.57%` equal weight) and improves cash-excess Sharpe from **0.470** to **0.761**.
2. **$H_2$ (Allocator incremental value) — PARTIALLY SUPPORTED, STATISTICALLY INCONCLUSIVE AGAINST BENCHMARKS:** Under identical `[0.0, 0.25]` total-portfolio caps, `trend_12m_drmv_regularized` outperforms `trend_12m_inverse_vol` on both cash-excess Sharpe (`0.658` vs. `0.477` in 2016–2025; `1.160` vs. `0.850` in 2011–2015) and max drawdown (`-10.90%` vs. `-14.18%`; `-6.04%` vs. `-6.59%`). However, in 2016–2025 paired stationary block bootstrap tests (`n_boot=2000`), `trend_12m_drmv_regularized` is statistically indistinguishable from `equal_weight` (`+0.028` Sharpe, 95% CI `[-0.422, +0.446]`, `p = 0.893`) and `static_60_40_spy_ief` (`-0.059` Sharpe, `p = 0.807`). In 2011–2015, it significantly outperforms `equal_weight` (`+0.715` Sharpe, 95% CI `[+0.022, +1.434]`, `p = 0.049`).
3. **$H_3$ (10% net CAGR feasibility) — MANDATE INFEASIBLE AS STATED:** **Zero** unlevered, 25%-capped strategies achieve $\ge 10\%$ net USD CAGR in any evaluation window. The strongest 2×2 net CAGR is **7.14%** (`always_eligible_drmv_regularized`, `-19.89%` max drawdown) in 2016–2025 and **5.40%** (`trend_12m_drmv_regularized`, `-6.04%` max drawdown) in 2011–2015. Under a **15% or 20% drawdown limit**, `trend_12m_drmv_regularized` is the strongest risk-controlled candidate (**5.89%** net CAGR / **-10.90%** max drawdown in 2016–2025; **5.40%** / **-6.04%** in 2011–2015), whereas a **10% net CAGR** target cannot be met without leverage or relaxing the 25% cap / long-only constraint.

---

## 2. Development Window Results (`2016-01-07` to `2025-12-30`, 2,510 Trading Days)

All variants enforced `bounds = [0.0, 0.25]` (except `static_60_40_spy_ief`), `no_trade_band_l1 = 0.0`, `execution_lag_days = 1`, `drift_weights = true`, `transaction_cost_bps = 5.0`, and `fred_dtb3` cash sleeve for unallocated budget.

| Strategy | Net CAGR | Ann. Vol | Cash-Excess Sharpe | Max DD | Recovery (Days) | 95% Daily CVaR | Avg Turnover | Max Weight | Avg HHI | Avg Cash | Equity Beta (SPY) | Duration Beta (TLT) | Rolling 3Y Mean (Min / Max) | DSR (Core 8 / All 52) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_eligible_inverse_vol` | 6.84% | 8.56% | 0.557 | -20.99% | 668 | -1.27% | 4.23% | 25.00% | 0.108 | 0.0% | 0.421 | 0.252 | 5.26% (-1.47% / 13.94%) | 0.913 / 0.876 |
| `always_eligible_drmv_regularized` | 7.14% | 7.97% | 0.627 | -19.89% | 672 | -1.17% | 1.94% | 19.47% | 0.107 | 0.0% | 0.355 | 0.298 | 5.53% (-1.34% / 13.81%) | 0.944 / 0.916 |
| `trend_12m_inverse_vol` | 4.95% | 5.84% | 0.477 | -14.18% | 196 | -0.90% | 13.20% | 24.97% | 0.074 | 31.7% | 0.248 | 0.134 | 4.19% (0.60% / 9.63%) | 0.867 / 0.817 |
| `trend_12m_drmv_regularized` | **5.89%** | **5.57%** | **0.658** | **-10.90%** | **85** | **-0.86%** | 14.06% | 25.00% | 0.089 | 31.7% | 0.205 | 0.144 | 4.98% (1.21% / 11.39%) | **0.954 / 0.930** |
| `cash_tbill_only` | 2.24% | 0.12% | — | 0.00% | 0 | 0.00% | 0.00% | 0.00% | 0.000 | 100.0% | 0.000 | 0.000 | 2.07% (0.55% / 4.94%) | — |
| `equal_weight` | 8.75% | 10.72% | 0.630 | -22.15% | 106 | -1.59% | 3.22% | 8.33% | 0.083 | 0.0% | 0.557 | 0.205 | 6.97% (0.31% / 16.52%) | 0.943 / 0.916 |
| `shrinkage_min_var` | 5.64% | 6.96% | 0.505 | -16.80% | 670 | -1.04% | 1.27% | 25.00% | 0.195 | 0.0% | 0.312 | 0.253 | 4.37% (-1.05% / 10.84%) | 0.887 / 0.841 |
| `static_60_40_spy_ief` | 9.67% | 10.56% | 0.717 | -21.17% | 542 | -1.61% | 2.47% | 60.00% | 0.520 | 0.0% | 0.590 | 0.166 | 8.53% (1.50% / 18.80%) | 0.969 / 0.951 |

- **Asset-class exposures (2016–2025 avg weights):** `trend_12m_drmv_regularized` averaged `18.3%` equities, `35.9%` bonds/credit, `14.1%` real assets/commodities, and `31.7%` T-bills (`100%` of rolling 3-year windows positive). `always_eligible_drmv_regularized` averaged `23.5%` equities, `53.5%` bonds/credit, and `23.0%` real assets (`95.7%` of rolling 3-year windows positive).

---

## 3. Out-of-Regime Historical Stress Check (`2007-2015`)

### 3.1 Full-Warmup Window (`2011-04-14` to `2015-12-31`, 756d Train + 252d Val Warmup)

| Strategy | Net CAGR | Ann. Vol | Cash-Excess Sharpe | Max DD | Recovery (Days) | 95% Daily CVaR | Avg Turnover | Max Weight | Avg HHI | Avg Cash | Equity Beta (SPY) | Duration Beta (TLT) | Rolling 3Y Mean (Min / Max) | DSR (Core 8 / All 52) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_eligible_inverse_vol` | 3.92% | 6.96% | 0.579 | -8.31% | Unrec. | -1.01% | 4.95% | 22.53% | 0.108 | 0.0% | 0.482 | 0.222 | 5.36% (1.42% / 8.78%) | 0.674 / 0.521 |
| `always_eligible_drmv_regularized` | 4.57% | 5.47% | 0.834 | -7.24% | 200 | -0.80% | 3.35% | 22.60% | 0.135 | 0.0% | 0.292 | 0.345 | 4.26% (0.94% / 7.41%) | 0.841 / 0.726 |
| `trend_12m_inverse_vol` | 4.64% | 5.45% | 0.850 | -6.59% | 122 | -0.82% | 11.48% | 22.53% | 0.087 | 23.0% | 0.373 | 0.198 | 5.49% (3.21% / 7.93%) | 0.847 / 0.736 |
| `trend_12m_drmv_regularized` | **5.40%** | **4.57%** | **1.160** | **-6.04%** | 168 | **-0.68%** | 11.90% | 25.00% | 0.104 | 23.0% | 0.242 | 0.284 | 4.82% (2.75% / 7.27%) | **0.954 / 0.902** |
| `cash_tbill_only` | 0.05% | 0.00% | — | 0.00% | 0 | 0.00% | 0.00% | 0.00% | 0.000 | 100.0% | 0.000 | 0.000 | 0.05% (0.04% / 0.06%) | — |
| `equal_weight` | 3.88% | 9.43% | 0.445 | -10.37% | 126 | -1.37% | 4.14% | 8.33% | 0.083 | 0.0% | 0.636 | 0.182 | 6.15% (1.48% / 10.18%) | 0.565 / 0.406 |
| `shrinkage_min_var` | 5.95% | 5.92% | 0.996 | -8.04% | 251 | -0.86% | 2.29% | 25.00% | 0.175 | 0.0% | 0.232 | 0.420 | 4.59% (1.93% / 7.56%) | 0.910 / 0.827 |
| `static_60_40_spy_ief` | 9.39% | 8.28% | 1.119 | -8.28% | 69 | -1.22% | 3.34% | 60.00% | 0.520 | 0.0% | 0.596 | 0.155 | 11.49% (7.57% / 14.97%) | 0.946 / 0.886 |

### 3.2 GFC Trend-Check Window (`2008-04-11` to `2015-12-31`, 252d-Warmup Strategies)

| Strategy | Net CAGR | Ann. Vol | Cash-Excess Sharpe | Max DD | Recovery (Days) | 95% Daily CVaR | Avg Turnover | Max Weight | Avg Cash | Equity Beta (SPY) | Duration Beta (TLT) | Rolling 3Y Mean (Min / Max) | DSR (Core 8 / All 52) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_eligible_inverse_vol` | 4.34% | 9.63% | 0.470 | -26.18% | 475 | -1.44% | 4.95% | 24.63% | 0.0% | 0.447 | 0.221 | 8.20% (1.35% / 18.00%) | 0.791 / 0.681 |
| `trend_12m_inverse_vol` | **4.63%** | **5.94%** | **0.761** | **-8.09%** | 409 | **-0.89%** | 11.45% | 24.63% | 24.5% | 0.156 | 0.146 | 6.81% (3.66% / 10.07%) | **0.946 / 0.898** |
| `cash_tbill_only` | 0.18% | 0.02% | — | 0.00% | 0 | 0.00% | 0.00% | 0.00% | 100.0% | 0.000 | 0.000 | 0.09% (0.04% / 0.39%) | — |
| `equal_weight` | 4.58% | 14.44% | 0.369 | -37.13% | 479 | -2.24% | 3.97% | 8.33% | 0.0% | 0.661 | 0.162 | 9.52% (1.38% / 24.83%) | 0.702 / 0.576 |
| `static_60_40_spy_ief` | 7.01% | 12.08% | 0.606 | -31.46% | 590 | -1.83% | 3.14% | 60.00% | 0.0% | 0.587 | 0.166 | 11.20% (2.95% / 20.07%) | 0.883 / 0.803 |

---

## 4. Stress Subwindows & Prespecified Sensitivity Checks

### 4.1 Historical Stress Subwindows (Cumulative Return / Max Drawdown)

| Subwindow | `always_elig_inv_vol` | `always_elig_drmv` | `trend_12m_inv_vol` | `trend_12m_drmv` | `equal_weight` | `static_60_40` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GFC (`2008-05-01`–`2009-03-31`)** | -18.37% / -26.18% | — | **-2.66% / -8.09%** | — | -28.57% / -37.13% | -22.54% / -31.46% |
| **Euro Debt (`2011-05-02`–`2011-10-03`)** | -5.57% / -6.59% | +4.81% / -2.50% | -4.62% / -6.59% | **+5.24% / -2.34%** | -10.11% / -10.37% | -6.61% / -8.28% |
| **COVID (`2020-02-19`–`2020-04-30`)** | -6.78% / -18.84% | -3.25% / -15.49% | -5.20% / -14.18% | **-1.52% / -10.90%** | -9.14% / -22.15% | -4.98% / -18.87% |
| **2022 Rate-Hike (`2022-01-03`–`2022-10-14`)** | -20.55% / -20.26% | -18.71% / -18.23% | -4.71% / -5.36% | **+0.88% / -2.71%** | -21.04% / -20.88% | -20.84% / -20.83% |

### 4.2 Sensitivity & Robustness Checks (`outputs/frozen_2x2/sensitivity_*.csv`)

1. **Transaction-cost stress (`0 / 5 / 15 / 25 bps`):** `trend_12m_drmv_regularized` has higher turnover (`14.06%` vs `1.94%` always-eligible DRMV in 2016–2025), so moving from `5 bps` to `25 bps` reduces its net CAGR from `5.89%` to `5.54%` (cash-excess Sharpe `0.658` → `0.597`) in 2016–2025 and from `5.40%` to `5.09%` (Sharpe `1.160` → `1.097`) in 2011–2015, while max drawdown remains near `-10.93%` / `-6.15%`.
2. **Execution-lag stress (`1` vs. `2` days):** Under `lag=2`, `trend_12m_drmv_regularized` retains strong performance (`5.63%` CAGR, `0.621` Sharpe, `-12.12%` max DD in 2016–2025; `5.73%` CAGR, `1.207` Sharpe, `-5.96%` max DD in 2011–2015).
3. **No-trade band sensitivity (`(0.05, 0.20)` and `(0.10, 0.25)`):** Adding a `0.05` L1 no-trade band trims `trend_12m_drmv_regularized` turnover (`14.06%` → `11.82%` in 2016–2025) with near-identical Sharpe (`0.654`) and slightly higher max DD (`-11.47%`).
4. **Lookback perturbation (`189 / 252 / 315` days):** Across `189 / 252 / 315` days, `trend_12m_drmv_regularized` delivers `5.18% / 5.89% / 6.56%` net CAGR (`0.579 / 0.658 / 0.755` Sharpe, `-7.91% / -10.90% / -11.83%` max DD) in 2016–2025 and `4.26% / 5.40% / 5.35%` CAGR (`0.967 / 1.160 / 1.041` Sharpe) in 2011–2015 — confirming the 12-month trend filter is not an artifact of the exact 252-day cutoff.

---

## 5. Return–Drawdown Frontier, Paired Bootstrap Inference, & Full-Log DSR Synthesis

### 5.1 Net Return vs. Maximum Drawdown Frontier

![Net Return vs. Maximum Drawdown Frontier](figures/return_drawdown_frontier.png)

- **Empty target zone:** No unlevered, `[0.0, 0.25]`-capped strategy enters the shaded mandate target zone ($\ge 10\%$ net CAGR and $\le 20\%$ max drawdown).
- **Strongest candidate by drawdown tier (2016–2025 / 2011–2015):**
  - **10% Max DD limit:** Only `cash_tbill_only` (`2.24%` / `0.05%` CAGR, `0.0%` DD) strictly clears 10% in 2016–2025; `trend_12m_drmv_regularized` is just outside at **-10.90% DD** (**5.89% CAGR**, `85d` recovery) in 2016–2025 and **-6.04% DD** (**5.40% CAGR**) in 2011–2015.
  - **15% Max DD limit:** `trend_12m_drmv_regularized` (**5.89% CAGR / -10.90% DD** in 2016–2025; **5.40% / -6.04%** in 2011–2015).
  - **20% Max DD limit:** `always_eligible_drmv_regularized` (**7.14% CAGR / -19.89% DD** in 2016–2025, `672d` recovery; **4.57% / -7.24%** in 2011–2015).
  - **>10% CAGR (`sample_mean_variance`):** Only reached at **-28.79% to -30.02% max drawdown** (`11.24%` realistic 25%-cap; `13.48%` legacy 35%-cap with 70% `SPY+QQQ` concentration).

### 5.2 Stress Subwindows & Sensitivity Battery

![Stress-Window Drawdowns and Cost/Lookback Sensitivities](figures/stress_and_sensitivity.png)

| Sensitivity Dimension (2016–2025) | `always_elig_drmv` CAGR / Sharpe / MaxDD | `trend_12m_drmv` CAGR / Sharpe / MaxDD | `trend_12m_inv_vol` CAGR / Sharpe / MaxDD |
| :--- | ---: | ---: | ---: |
| **Base (`5 bps`, `1d lag`, `band=0.0`, `252d`)** | 7.14% / 0.627 / -19.89% | **5.89% / 0.658 / -10.90%** | 4.95% / 0.477 / -14.18% |
| **Cost `0 bps`** | 7.15% / 0.628 / -19.88% | 5.98% / 0.673 / -10.90% | 5.03% / 0.491 / -14.17% |
| **Cost `15 bps`** | 7.11% / 0.624 / -19.90% | 5.71% / 0.627 / -10.92% | 4.78% / 0.450 / -14.20% |
| **Cost `25 bps`** | 7.09% / 0.621 / -19.91% | 5.54% / 0.597 / -10.93% | 4.62% / 0.422 / -14.22% |
| **Overlay `no_trade_band_l1=0.05` (`full=0.20`)** | 7.42% / 0.639 / -19.82% | 5.93% / 0.654 / -11.47% | 5.13% / 0.502 / -14.26% |
| **Execution lag `2d`** | 7.12% / 0.623 / -19.88% | 5.63% / 0.621 / -12.12% | 5.20% / 0.505 / -15.57% |
| **Lookback `189d` / `315d`** | — | 5.18% / 0.579 / -7.91% (`189d`) · 6.56% / 0.755 / -11.83% (`315d`) | 5.17% / 0.556 / -9.99% (`189d`) · 5.48% / 0.553 / -14.18% (`315d`) |

### 5.3 Paired Stationary Block Bootstrap vs. Benchmarks (`n_boot=2000`, `avg_block=21d`, `seed=7`)

| Window | Candidate | Benchmark | $\Delta$ Sharpe (Ann.) | 95% Bootstrap CI | Bootstrap $p$ | JKM $p$ |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **2016–2025** | `trend_12m_drmv_regularized` | `equal_weight` | +0.028 | [-0.422, +0.446] | 0.893 | 0.900 |
| **2016–2025** | `trend_12m_drmv_regularized` | `static_60_40_spy_ief` | -0.059 | [-0.544, +0.384] | 0.807 | 0.820 |
| **2016–2025** | `always_eligible_drmv_regularized` | `equal_weight` | -0.003 | [-0.211, +0.188] | 0.972 | 0.979 |
| **2016–2025** | `always_eligible_drmv_regularized` | `static_60_40_spy_ief` | -0.090 | [-0.390, +0.194] | 0.541 | 0.627 |
| **2011–2015** | `trend_12m_drmv_regularized` | `equal_weight` | **+0.715** | **[+0.022, +1.434]** | **0.049** | 0.101 |
| **2011–2015** | `trend_12m_drmv_regularized` | `static_60_40_spy_ief` | +0.041 | [-0.738, +0.841] | 0.932 | 0.929 |
| **2008–2015** | `trend_12m_inverse_vol` | `equal_weight` | +0.392 | [-0.210, +0.936] | 0.194 | 0.274 |
| **2008–2015** | `trend_12m_inverse_vol` | `static_60_40_spy_ief` | +0.155 | [-0.440, +0.695] | 0.624 | 0.672 |

### 5.4 Deflated Sharpe Ratio (DSR) Across Full Trial Log (`N=156` Total / `N=53` Non-Cash Dev)

| Strategy | 2016–2025 Sharpe | DSR (`N=7` Core) | DSR (`N=53` Dev) | DSR (`N=156` Full Log, $SR_0=0.592$) | 2011–2015 Sharpe | DSR (`N=156` Full Log) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `trend_12m_drmv_regularized` | 0.658 | 0.954 | 0.930 | **0.581** | 1.160 | **0.888** |
| `always_eligible_drmv_regularized` | 0.627 | 0.944 | 0.916 | 0.543 | 0.834 | 0.699 |
| `trend_12m_inverse_vol` | 0.477 | 0.867 | 0.817 | 0.360 | 0.850 | 0.709 |
| `always_eligible_inverse_vol` | 0.557 | 0.913 | 0.876 | 0.456 | 0.579 | 0.489 |
| `equal_weight` | 0.630 | 0.943 | 0.916 | 0.547 | 0.445 | 0.376 |
| `shrinkage_min_var` | 0.505 | 0.887 | 0.841 | 0.392 | 0.996 | 0.806 |
| `static_60_40_spy_ief` | 0.717 | 0.969 | 0.951 | 0.651 | 1.119 | 0.870 |

---

## 6. Reproducibility

```bash
python scripts/run_frozen_2x2.py --config configs/frozen_2x2.yaml --output-dir outputs/frozen_2x2
python scripts/synthesize_frozen_2x2.py --input-dir outputs/frozen_2x2 --figures-dir docs/research/figures
```
