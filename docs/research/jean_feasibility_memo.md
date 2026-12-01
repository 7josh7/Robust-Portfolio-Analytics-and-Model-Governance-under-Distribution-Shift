# Feasibility Decision Memo: Jean’s 10% Net Return Mandate

**To:** Jean  
**From:** Portfolio Analytics & Model Governance Research  
**Date:** 2026-12-01  
**Supporting Evidence:** [`phase3_2x2_results.md`](phase3_2x2_results.md) · [`phase1_baseline_audit.md`](phase1_baseline_audit.md) · [`return_drawdown_frontier.png`](figures/return_drawdown_frontier.png)

---

## 1. Feasibility Verdict

**MANDATE INFEASIBLE AS STATED.** Under the provisional constraints—unlevered long-only allocation across the 12 liquid USD ETFs plus `fred_dtb3` T-bills, a uniform 25% single-asset cap, 1-day execution lag, drifted weights, and 5 bps transaction costs—**zero tested strategies or benchmarks achieve $\ge 10\%$ net USD CAGR within a 10%, 15%, or 20% maximum drawdown limit** in either `2016–2025` or the `2007–2015` stress check.

| Drawdown Scenario | Strongest Frozen Candidate | 2016–2025 Net CAGR / Max DD / Sharpe | 2011–2015 Net CAGR / Max DD / Sharpe | Shortfall vs. 10% Target |
| :--- | :--- | ---: | ---: | ---: |
| **$\le 10\%$ Max DD** | `cash_tbill_only` (strict) / `trend_12m_drmv_regularized` (near-miss) | 2.24% (0.0% DD) / 5.89% (-10.90% DD, 0.658) | 0.05% (0.0% DD) / 5.40% (-6.04% DD, 1.160) | -4.1% to -7.8% |
| **$\le 15\%$ Max DD** | `trend_12m_drmv_regularized` | **5.89% / -10.90% / 0.658** | **5.40% / -6.04% / 1.160** | **-4.1%** |
| **$\le 20\%$ Max DD** | `always_eligible_drmv_regularized` | 7.14% / -19.89% / 0.627 | 4.57% / -7.24% / 0.834 | -2.9% |
| **Unconstrained Benchmark** | `static_60_40_spy_ief` | 9.67% / -21.17% / 0.717 | 9.39% / -8.28% / 1.119 | Breaches 20% DD (31.5% in GFC) |

---

## 2. Primary Return & Drawdown Drivers

1. **Why the legacy `13.48%` result is not repeatable at $\le 20\%$ DD:** The Phase 1 audit showed that `sample_mean_variance` (`13.48%` CAGR, `-30.02%` max DD) was **not** dynamic optimization alpha. Its initial rebalance put **70% in US equities (`35% SPY + 35% QQQ`)**, `15% TLT`, `15% VNQ`, and skipped 119/120 rebalances. A static `35/35/15/15` portfolio earns `13.46%` (`-30.30%` DD). Enforcing the uniform 25% cap and realistic 1-day lag drops `sample_mean_variance` to `11.24%` CAGR with `-28.79%` DD.
2. **Trend filtering drives drawdown control:** Adding the 12-month trend filter ($R_{i,t}^{(252)} > 0$) with unallocated budget in T-bills cuts max drawdown roughly in half across every regime—`trend_12m_drmv_regularized` holds max DD to **-10.90%** in 2016–2025 (`85d` recovery vs. `672d` for always-eligible DRMV), **+0.88%** (`-2.71%` DD) in the 2022 rate-hike selloff vs. `-18.71%`, and **-2.66%** (`-8.09%` DD) for `trend_12m_inverse_vol` in the 2008–2009 GFC vs. `-28.57%` for equal weight.
3. **Statistical modesty:** `trend_12m_drmv_regularized` survives `25 bps` cost stress (`5.54%` CAGR, `0.597` Sharpe), `2-day` lag (`5.63%`, `-12.12%` DD), `0.05` no-trade bands (`5.93%`, `0.654` Sharpe), and `189d/315d` lookbacks (`5.18%–6.56%`). However, in 2016–2025 paired stationary block bootstrap tests it is **statistically indistinguishable** from `equal_weight` (`p = 0.893`) and `static_60_40_spy_ief` (`p = 0.807`), and its full-log Deflated Sharpe Ratio across all `N=156` logged trials is **0.581** ($SR_0 = 0.592$).

---

## 3. Binding Constraints

- **Unlevered long-only + 25% single-asset cap:** Caps equity/growth concentration and forces diversification into lower-returning bond/commodity sleeves (`5.5%–7.1%` net CAGR ceiling when DD $\le 20\%$).
- **T-bill cash sleeve (`31.7%` avg cash in 2016–2025):** Essential for cutting drawdowns to ~11%, but structurally caps upside during bull markets and low-rate regimes (`0.05%` cash yield in 2011–2015).

---

## 4. Paper-Trading Decision & Recommended Mandate Revisions

- **Explicit Go / No-Go Decision:**
  - **NO-GO** for paper trading under the **10% net CAGR** mandate—no unlevered candidate meets the return target within 10%–20% drawdown.
  - **CONDITIONAL GO** for paper trading **`trend_12m_drmv_regularized`** *only if* Jean formally lowers the return expectation to **5%–6% net CAGR** under a **10%–15% drawdown budget**, treating paper trading as an execution/operational validation rather than alpha confirmation.
- **Recommended Mandate Revisions (choose one path before live capital):**
  1. **Lower return target (recommended if keeping unlevered ETFs):** Reset target to **5.5%–6.0% net CAGR** with a **12%–15% max drawdown** ceiling using `trend_12m_drmv_regularized`.
  2. **Expand instruments or add modest leverage (required if 10% net CAGR is non-negotiable):** Permit **1.5×–1.75× portfolio-level volatility targeting / modest futures leverage** or **multi-asset trend + carry** (with explicit financing costs and margin stress tests) rather than concentrating 70% in unhedged US tech/equities.
