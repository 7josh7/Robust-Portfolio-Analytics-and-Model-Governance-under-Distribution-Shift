# Decision Memo for Jean: Feasibility of the 10% Net Return Mandate

**To:** Jean · **From:** Quantitative Research · **Full Evidence:** [research_note_jean_mandate.md](research_note_jean_mandate.md) · **Frontier Chart:** [return_drawdown_frontier.png](figures/return_drawdown_frontier.png)

---

## 1. Feasibility Verdict (Up Front)

**Verdict: NO-GO for a joint ~10% USD net CAGR and ≤20% maximum drawdown mandate using long-only, unlevered ETFs plus short Treasury bills.**

Across 18 years of frozen, checksummed market history (`2016–2025` development window and `Apr 2007–Dec 2015` out-of-regime GFC/Eurozone stress check), **zero strategies**—across our pre-registered 2×2 experiment, five passive/shrinkage benchmarks (including a vol-matched `30/20/50` stock-bond-T-bill control), the audited Phase 1 baseline suite, and 168 sensitivity/control runs (`258` total logged trials)—achieved 10% net CAGR inside a 10%, 15%, or 20% drawdown limit.

**Binding Constraint (Unlevered Volatility Ceiling & Cash Drag):** Diversifying across 12 liquid cross-asset ETFs under a 25% position cap caps portfolio volatility at **7.1%–9.2%** (always invested) and **4.5%–6.0%** (with 12-month trend cash rotation averaging ~30% T-bills). At realistic after-cost multi-asset Sharpe ratios (`0.50–0.91`), `4.5%–8.5%` volatility mathematically cannot compound at 10% nominal USD CAGR. Conversely, equity-heavy portfolios that approach 10% CAGR run **10.6%–16.0%** volatility and inevitably suffer **-21% to -38%** peak-to-trough drawdowns.

---

## 2. Empirical Return / Drawdown Frontier (What Is Actually Achievable)

All numbers below enforce equal 25% caps (except 60/40), drifted daily holdings, 1-day execution lag, disabled no-trade bands, 5 bps one-way trading cost, and dated 3-month T-bill cash returns (`figures/return_drawdown_frontier.png`):

| Illustrative MDD Ceiling | Strongest Achievable Strategy Inside Ceiling | `2016–2025` Net CAGR / MDD / Cash SR | `2007–2015` Net CAGR / MDD / Cash SR | Key Driver / Trade-Off |
| :--- | :--- | ---: | ---: | :--- |
| **≤ 10% MDD** | `trend_12m_drmv` *(~10.8% in COVID shock)* | **4.85%** / -10.75% / 0.55 | **4.71%** / **-5.60%** / **0.91** | 32% / 28% avg cash; 4.8% / 4.5% vol; `-5.0%` GFC & `-4.5%` 2022 MDD |
| **Vol-Matched Passive** | `passive_30_20_50` *(30% SPY / 20% IEF / 50% T-bill)* | **6.05%** / **-10.44%** / **0.72** | 3.75% / -16.45% / 0.56 | 50% cash; 5.2% / 5.8% vol; beats trend in 16–25, `-16.5%` GFC / `-10.2%` 2022 |
| **≤ 15% MDD** | `trend_12m_capped_iv` *(or `trend_12m_drmv`)* | **5.36%** / -12.94% / 0.54 | **4.44%** / -6.05% / 0.71 | Same cash timing; simpler closed-form IV weights, slightly higher vol |
| **≤ 20% MDD** | `always_eligible_drmv` *(or `shrinkage_min_var`)* | **7.10%** / -19.92% / 0.62 | **5.48%** / -19.25% / 0.68 | Always invested (0% cash); ~8% vol; `-18.7%` in 2022 rate shock |
| **> 20% MDD** *(Reference)* | `static_60_40` *(60% SPY / 40% IEF)* | **9.78%** / -21.12% / **0.73** | **6.72%** / -31.99% / 0.56 | Strongest passive benchmark; breaches 20% MDD in both regimes |
| **> 28% MDD** *(Phase 1 Audit)* | `sample_mean_variance` *(Audited 25% cap)* | **11.24%** / -28.79% / 0.67 | *N/A (Phase 1 dev)* | High equity concentration (`49%` SPY+QQQ); `-0.66%/yr` alpha ($p=0.66$) |

**Why the Legacy 13.48% Result Was an Artifact:** Our Phase 1 audit proved the repository's prior **13.48% CAGR** (`-30.02%` MDD) for `sample_mean_variance` was not active skill—it was a hardcoded **35% cap** combined with a **99.17% trade-skip bug** that froze `35% SPY / 35% QQQ / 15% VNQ / 15% TLT` for 10 years (`0.9999999` correlation with that static mix).

---

## 3. Strongest Benchmark & Incremental Value of Trend + DRMV

- **Strongest Passive Benchmarks (`static_60_40` & Vol-Matched `passive_30_20_50`):** Unlevered `static_60_40` delivered **`9.78%` CAGR / `-21.12%` MDD / `0.73` Sharpe** in `2016–2025` (beating every 12-ETF strategy on return and Sharpe), but fell **`-31.99%`** in the GFC and `-20.61%` in 2022. Holding volatility constant near ~5%, static **`passive_30_20_50` outperformed `trend_12m_drmv` in `2016–2025`** (`6.05% / -10.44% / 0.72` vs. `4.85% / -10.75% / 0.55`) while suffering deeper crisis losses (`-16.45%` GFC, `-10.16%` 2022).
- **Value Added by 12m Trend (`trend_12m_drmv`):** **Significant downside control vs. always-invested portfolios, mixed vs. vol-matched passive.** Paired stationary block bootstrap (`2,000` draws, 21-day blocks, percentile-consistent p-values) confirms `trend_12m_drmv` cuts MDD by **+10.4 pp** vs. `60/40` in `2016–2025` ($p = 0.002$) and **+26.4 pp** in `2007–2015` ($p = 0.006$), holding GFC losses to **`+0.19%` (`-5.04%` MDD)** and 2022 losses to **`-2.01%` (`-4.51%` MDD at 75% cash)**; vs. `passive_30_20_50`, differences are not statistically significant ($p \ge 0.27$). Results survive `15 bps` trading costs, `10 bps` drifted `BIL` cash-leg costs, `2–5d` lags, and nearby lookbacks (`189d–273d`); legacy no-trade bands `(0.05, 0.20)` delay `31%–36%` of defensive exits and push drifted weights to `29.6%` (vs. `25.6%` baseline intra-month drift and `25.0%` post-trade cap).
- **Statistical Humility:** Against `always_eligible` controls, `capped_iv`, and `passive_30_20_50`, DRMV's Sharpe edge is **not statistically distinguishable** ($p \ge 0.18$). Accounting for all `258` logged trials, **zero strategies pass Deflated Sharpe Ratio $\ge 0.90$** (highest DSR is `0.59` in `2016–2025` and `0.78` in `2007–2015`).

---

## 4. Paper-Trading Go/No-Go Recommendation & Mandate Revision Options

- **Paper-Trading Decision:** **NO-GO on paper trading for a 10% unlevered mandate.** **CONDITIONAL GO** to paper-trade `trend_12m_drmv` (or simpler `trend_12m_capped_iv`) *only after* you revise the mandate to match the feasible frontier. Note that 3–6 months of paper trading validates order execution, data feeds, and slippage—it has near-zero statistical power to prove multiyear CAGR (requiring ~11 years for a 0.5 Sharpe spread).
- **Decisions Needed from Jean (Select One Path):**
  1. **Option A — Keep Unlevered Long-Only ETFs, Lower Target Return:** Adopt a **~5%–7% net CAGR** objective—deploying `trend_12m_drmv` (or `trend_12m_capped_iv`) for a **~10%–12% MDD budget**, or `always_eligible_drmv` / `static_60_40` for a **~20%–22% MDD budget**.
  2. **Option B — Keep 10% Net CAGR & ≤15%–20% MDD, Permit Modest Leverage:** Apply **1.5×–2.0× overlay leverage** (via liquid futures or institutional financing) to the `4.6%`-vol `trend_12m_drmv` engine (~`7%–9%` target vol, ~`11%–20%` scaled MDD), subject to a new backtest explicitly modeling borrow/financing spreads and roll costs.
  3. **Option C — Keep 10% Net CAGR Unlevered, Raise Drawdown Budget:** Accept a **25%–35% maximum drawdown budget** with equity-concentrated exposure (`60/40` to `80/20` passive ETFs), foregoing active trend cash drag.
