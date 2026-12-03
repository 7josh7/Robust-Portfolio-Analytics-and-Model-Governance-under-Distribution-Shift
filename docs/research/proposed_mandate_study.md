# Proposed study of Jean’s return and drawdown mandate across liquid markets

**Decision for Jean.** Does one investable rule warrant paper trading for a 10% nominal USD compound annual return after trading costs at Jean’s drawdown limit? The earlier unlevered ETF study found a hard ceiling: in 2016–2025, always-invested inverse volatility earned 7.40% with a 19.96% maximum drawdown; in April 2007–2015, the same rule earned 5.34% with a 23.76% peak-to-trough loss, while 12-month trend compressed volatility to ~4.5%–6.0% and CAGR to ~4.4%–5.4%. A winner chosen separately in each period gives Jean no single rule to follow. [Development results](../../results/phase3_2x2/summary_2016_2025.csv) · [Historical stress results](../../results/phase3_2x2/summary_2007_2015.csv) · [Prior decision memo](jean_feasibility_memo.md)

**Core arithmetic framing.** Because $\text{Net CAGR} \approx r_f + \text{SR}_{\text{net}} \cdot \sigma - \frac{1}{2}\sigma^2$, the net Sharpe ratio a rule needs for 10% net CAGR depends on the window’s T-bill yield (**0.57%** in April 2007–2015, **2.23%** in 2016–2025) and on the volatility it runs at:

| Window | Avg T-bill | Required net SR at 8% vol | at 10% vol | at 12% vol | ETF 12-month trend achieved (capped IV / DRMV) |
| --- | --- | --- | --- | --- | --- |
| Apr 2007–2015 | 0.57% | **1.22** | 0.99 | 0.85 | 0.71 / 0.91 |
| 2016–2025 | 2.23% | **1.01** | 0.83 | 0.71 | 0.54 / 0.55 |

**Both windows bind.** The low T-bill yield makes 2007–2015 look like the harder window, but trend’s Sharpe ratio was *weaker* in 2016–2025, so the shortfall is ~0.3–0.5 Sharpe in each. Phase B must not be tuned toward either window alone. Every required Sharpe ratio above sits at or beyond what standalone institutional trend indices (e.g., SG Trend) have delivered over a decade. Reaching 10% net CAGR inside a 15%–20% drawdown ceiling in both regimes therefore requires (a) enough risk-adjusted exposure to reach **8%–10% realized volatility** without choking low-volatility bonds and FX under a 1.0×–1.5× gross notional cap, (b) **higher-Sharpe, multi-engine return streams** whose combined Sharpe ratio clears roughly 0.85–1.0 in *both* windows, or both. The most likely honest answer is that no rule qualifies, so the study is sequenced to reach that answer cheaply before it buys data or builds a futures engine.

**Status of the historical evidence.** Both canonical windows have already been examined, and the Phase B candidates were chosen with knowledge of what happened in them (e.g., carry in 2012–2019, trend in 2008, 2020 and 2022). Results on 2007–2025 are therefore a **feasibility screen, not confirmation**. Confirmation comes from an untouched **1990–March 2007 holdout window** (Section 3.3) and then forward paper trading (Section 7).

### Sequence and stop rules

| Stage | Gate to proceed |
| --- | --- |
| **B0. Cheap feasibility bound** (Section 2.1) on published index returns | Some idealized long/short stack reaches the required Sharpe ratio inside the drawdown ceiling in both windows. If not, report infeasibility to Jean and stop unless Jean explicitly asks to continue. |
| **Pre-register** Phase A/B specs, trial budget, DSR threshold and holdout protocol (Sections 1, 2, 5) | Spec committed and tagged before any futures returns are computed. |
| **Data gate** (Section 3) | Checksummed dated-contract dataset from 1988, holdout years masked from the research loader. |
| **Phase A** permission ladder, then **Phase B** engines, on 2007–2025 | Findings logged against the trial budget. |
| **Open the holdout once** (Section 3.3) | Frozen candidates evaluated a single time; results reported whatever they show. |
| **Forward paper trading** (Section 7) | — |

---

## 1. Phase A — Permission Ladder (Single-Signal Ablation)

Start with a clean causal ladder using **one frozen monthly 12-month trend signal** and **one inverse-volatility sizing rule** across Steps 1–4. Keep the original 12-ETF portfolio as an investable benchmark. Treat derivatives, shorting, and leverage as research scenarios pending Jean’s confirmation of account permissions and capital.

| Step | Comparison | What changes | What it answers |
| --- | --- | --- | --- |
| 1 | **Match the vehicle** | On a common subset of equity, Treasury, and gold exposures (`SPY`/`ES`, `IEF`/`ZN`, `TLT`/`ZB`, `GLD`/`GC`), compare funded ETFs with fully collateralized long-or-cash futures on matched dates. Match economic exposure (including cheapest-to-deliver Treasury duration) and document implied repo/basis differences. | How much of the result comes from the vehicle, tracking, financing, and execution? |
| 2 | **Expand the markets** | Keep futures long-or-cash at a 1.0× gross notional ceiling. Add liquid developed-market sovereign bonds, G10 currencies vs. USD, and individual energy, metals, and agricultural futures. Compare with the narrower Step 1 futures universe. | Does wider market breadth improve Sharpe and weaker-window CAGR without shorting or leverage? |
| 3 | **Allow short positions** | On the broad Step 2 universe at 1.0× gross ceiling, replace moving to bills on a negative trend signal with a short position (keeping identical absolute sizing). Include (a) a forecast-risk-matched long-or-cash control, and (b) an **asymmetric macro-short variant** (long-or-cash equities; long/short bonds, FX, and commodities) to isolate short-equity drag. | What does profiting from falling markets add after costs, and which sectors drive short-side alpha? |
| 4 | **Test risk-aligned leverage** | On the broad long/short portfolio, compare three exposure ceilings: **1.0× gross notional**, **1.5× gross notional**, and a **margin-capped volatility-targeted tier** (initial margin ≤ **20%** of NAV, frozen). Evaluate at both **8%** and **10%** annualized forecast volatility targets before clipping. | Does relaxing the notional cap so bonds/FX can reach target volatility improve net CAGR enough to justify drawdown and margin demands? |

**Why Step 4 adds a margin-capped rung and a 10% vol target:** Gross notional is not risk-homogeneous across asset classes (USD 1 of 10Y sovereign bonds carries ~1/3 the volatility of USD 1 of equities and ~1/6 that of crude oil), so a notional cap restricts bonds and FX most. *Hypothesis H4 (to be measured, not assumed):* in the diversified 4-sector portfolio a 1.5× gross notional cap binds on most rebalance dates at an 8% target and holds realized volatility near ~5%–6%. The binding-frequency report below tests H4 directly. The margin cap is a single frozen value; 10Y-bond-equivalent notional is reported as a diagnostic for the bond sector only, not used as a cross-asset limit.

**Accounting and pre-registration guardrails for Steps 1–4:**
- Freeze the contract list, quote direction, trend convention, sector risk budgets, position limits, roll schedule, and liquidity thresholds before inspecting strategy returns.
- Compute trend from a tradable rolled excess-return series; keep common-sector budgets fixed when expanding from Step 1 to Step 2 and log transfers from cash into new sectors.
- Reconstruct P&L from **dated contract settlements**, contract multipliers, daily FX conversions, and explicit roll trades. Credit interest **once** on eligible USD collateral (dated 3-month T-bill series). Charge bid-ask spreads, commissions, and roll execution costs.
- Report realized volatility, average and peak gross notional, initial/variation margin-to-equity, cash availability, sector-level long vs. short P&L attribution, and how often each exposure limit binds.
- Check contract rounding at **two capital tiers** until Jean confirms account size: **USD 250,000** and **USD 2,000,000**. The USD 250k tier cannot hold the 28-market universe in whole contracts (agricultural, non-US equity and pre-2021 bond markets have no micro contracts), so freeze a **reduced micro-eligible universe** for that tier ex ante (Section 3.2) rather than discovering the shortfall from returns. If a market lacks coverage in a canonical window, report the shorter matched comparison and leave its two-window mandate verdict open.

---

## 2. Phase B — Strategy Engine Upgrades (Pre-Registered)

### 2.1 B0 — Cheap feasibility bound (before buying data)

Before acquiring futures data, bound what Phase B could achieve using **published monthly index returns**: a long/short trend series (e.g., SG Trend Index; AQR Time Series Momentum factors), a multi-asset carry series (e.g., AQR Century of Factor Premia carry), and the existing frozen ETF `60/40` and capped inverse-volatility core. For each window:
- Report each stream’s net Sharpe ratio and the monthly excess-return correlations among them.
- Form at most **four** pre-declared combinations (trend alone; trend + carry 50/50 risk; core + trend overlay; core + trend-and-carry overlay), scale each to 10% volatility using only **trailing 36-month** volatility (no look-ahead), finance leverage at T-bill + 75 bps, and deduct a stated fee/implementation haircut for index series that are gross of fees.
- **Stop rule:** if no combination reaches the required net Sharpe ratio at 10% volatility in *both* windows (≥0.99 in 2007–2015 and ≥0.83 in 2016–2025) with monthly maximum drawdown ≤20%, deliver an infeasibility note to Jean before spending on data. Monthly drawdowns understate daily drawdowns, so passing B0 is necessary but not sufficient.
- Log all B0 runs in the unified trial log.

**Why B0 replaces running B3 on the existing ETF data first.** The ETF 12-month trend rule is long-or-cash, so it is strongly correlated with any long-only core: monthly excess-return correlation between `trend_12m_capped_iv` and `static_60_40` is **0.67** (2007–2015) and **0.76** (2016–2025). Stacking two ~0.65-Sharpe streams at ρ ≈ 0.7 gives a combined Sharpe ratio of only ~0.70, so an ETF-only stack would mostly measure leverage on 60/40 and could not test the B3 hypothesis, which depends on a *long/short* overlay.

### 2.2 B1–B3 — Engine candidates

Because single-speed, binary, monthly 12-month trend following rarely clears a 1.0 net Sharpe ratio across both windows, Phase B tests parsimonious institutional upgrades on the same frozen futures dataset and cost model. **Parameters are fixed ex ante from literature defaults, not tuned** — but they are still parameters (horizons, forecast caps, volatility lookbacks, sleeve weights, carry curve points), and every configuration counts toward the trial budget in Section 5. Keep Phase B strictly separated from Phase A’s permission ablation and log every run in the same `trial_log`.

All Phase B candidates run long/short on the broad universe at the margin-capped exposure tier from Step 4.

| Candidate | Architecture (parameters fixed ex ante) | Economic rationale and hypothesis |
| --- | --- | --- |
| **B1. Multi-horizon continuous trend** | Replace binary monthly `sign(R_12m)` with an equal-weight blend of **1-month (21d), 3-month (63d), and 12-month (252d)** volatility-scaled continuous trend forecasts, capped at `[-2, +2]` standard units, rebalanced monthly. | Faster horizons cut drawdown lag in sharp shocks; continuous scaling reduces full-flip turnover at zero and preserves trend-strength conviction (AQR; Man AHL; Carver). |
| **B2. Multi-style macro (Trend + Carry)** | Equal risk weight (**50% B1 Trend / 50% Futures Carry**) on the exact same dated-contract universe. Compute carry from observable front-vs.-deferred roll yield (commodities, bonds, equities) and short-rate/FX forward differentials (currencies). | Carry tends to earn in range-bound regimes when trend bleeds; trend tends to deliver crisis convexity when carry crashes (Koijen et al. 2018; Baz, Granger & Harvey 2015). |
| **B3. Return stacking** | **Equal-Risk-Contribution core** (equities, bonds, commodities via futures, ~7% vol) **plus** the **B2 Trend + Carry** overlay on the same USD collateral, scaled to total forecast volatility. Plus one **Trend-Throttled Leveraged Risk Parity** variant (long-only equities; trend-throttled/macro-short rates and commodities). | *Hypothesis, not a finding:* two equal-risk ~0.65-Sharpe streams combine to ~0.92 at ρ = 0, ~1.03 at ρ = −0.2 and ~1.10 at ρ = −0.3. B3 only clears the required Sharpe ratio if the overlay’s **full-sample** correlation with the core is materially negative, not just negative in crises. |

**Frozen Phase B configuration list (six runs per window):**

| ID | Candidate | Forecast vol target |
| --- | --- | --- |
| B1-10 | Multi-horizon trend | 10% |
| B2-10 | Trend + Carry | 10% |
| B3-08 | ERC core + B2 overlay | 8% |
| B3-10 | ERC core + B2 overlay | 10% |
| B3T-10 | Trend-Throttled Leveraged Risk Parity | 10% |
| B1-10w | B1 with weekly rebalance and turnover buffer (sensitivity only; not eligible as a mandate candidate) | 10% |

A `60/40`-core variant is dropped (the ETF `60/40` already serves as the benchmark). The small-account capital-efficient ETF track moves to the Appendix: most such ETFs launched in 2018 or later, so any 2007–2015 series is **simulated** and must be labeled as such.

---

## 3. Candidate Futures Universe & Data-Sourcing Gate

Before writing backtest code or inspecting returns, lock a verified dated-contract data source and freeze the tradable universe. **Do not use unadjusted free continuous front-month Yahoo Finance futures series** (they contain unadjusted roll gaps, missing pre-2010 contracts, and no term-structure curve for Carry or explicit roll P&L).

### 3.1 Data-Sourcing Gate (Prerequisite)
Acquire point-in-time dated contract settlements (`OHLC`, volume, open interest, contract metadata, multipliers, tick sizes, currency, and expiry/first-notice dates) spanning **1988-01-01 to 2025-12-31**, so the 1990–March 2007 holdout and the 2007–2015 window both have full trailing lookback history. Use a provider with deep dated-contract history across CME, ICE and Eurex (e.g., **CSI Data** or **Norgate**). Databento’s CME history begins in 2010 and its non-US coverage is thin, so it can serve forward paper trading but not the historical backfill. Lock a checksummed `data/frozen_futures_1988_2025/manifest.json` mirroring `data/frozen_2007_2025/manifest.json`.

### 3.2 Proposed Frozen 28-Market Starter Universe (4 Equal-Risk Sectors)
Each sector receives a **25% ex-ante risk budget** (within-sector capped inverse volatility), keeping Step 1’s core contracts inside their parent sectors when expanding to Step 2:

| Sector (25% Risk Budget) | Step 1 Matched Core | Step 2–B3 Expanded Liquid Markets | Micro Contract Available? |
| --- | --- | --- | --- |
| **Equities (6)** | S&P 500 (`ES` ↔ `SPY`) | Nasdaq-100 (`NQ`), Russell 2000 (`RTY`), Euro Stoxx 50 (`FESX`), FTSE 100 (`Z`), Nikkei 225 (`NKD`) | US indices (`MES`, `MNQ`, `M2K`); limited non-US micros |
| **Sovereign Bonds (6)** | US 10Y Note (`ZN` ↔ `IEF`), US 30Y Bond (`ZB` ↔ `TLT`) | US 5Y Note (`ZF`), German 10Y Bund (`FGBL`), UK 10Y Gilt (`R`), Japan 10Y JGB (`JGB`) | Micro UST yield futures (`10Y`, `30Y`) post-2021 only; standard contracts needed for 2007–2025 |
| **G10 FX vs. USD (6)** | — | EUR (`6E`), JPY (`6J`), GBP (`6B`), AUD (`6A`), CAD (`6C`), CHF (`6S`) | CME Micro FX (`M6E`, `M6A`, `M6B`, etc.) |
| **Commodities (10)** | Gold (`GC` ↔ `GLD`) | **Energy:** WTI Crude (`CL`), Natural Gas (`NG`), Heating Oil (`HO`)<br>**Metals:** Silver (`SI`), Copper (`HG`)<br>**Ags:** Corn (`ZC`), Soybeans (`ZS`), Wheat (`ZW`), Live Cattle (`LE`) | Micros exist for `MGC`, `MCL`, `SIL`, `MHG`; ags mostly mini/standard |

*Roll & liquidity rule (frozen ex ante):* Roll deterministically on fixed business-day windows prior to first notice / expiry (using volume/OI cross-check to ensure liquidity) into the next liquid delivery month; for Carry (B2), pair front active contract with the next liquid deferred contract (or 3M–12M curve point for seasonal commodities like `NG`/`ZC`/`ZS` to avoid seasonality distortion).

*Contract continuity (frozen ex ante):* Russell 2000 futures traded on CME until 2008, on ICE (`TF`) from 2008 to 2017, and on CME (`RTY`) since 2017; splice on a pre-declared date using the more liquid venue, and report the splice. Before `ES`/`NQ` launched (1997/1999), use the full-size `SP`/`ND` contracts. Before 1999, freeze whether `6E` is proxied by Deutsche mark futures or the market is dropped.

*USD 250k reduced universe:* only markets with micro or e-mini contracts small enough to hold at least one contract at the sector risk budget (US equity micros, micro FX, `MGC`, `MCL`, `SIL`, `MHG`, and `ZN`/`ZF` where rounding permits). Freeze this list before Phase A.

### 3.3 Untouched holdout window (1990–March 2007)
- Mask holdout years in the research loader so Phase A/B code cannot read them by accident; record the mask in the manifest.
- Before opening, freeze and tag the Phase A/B candidates, code, data hashes and holdout-universe substitution rules. Markets that did not exist yet (e.g., `RTY` micro, EUR before 1999) follow the frozen substitution rule or are dropped; the holdout tests the *rule*, not exact universe parity.
- Run each frozen candidate **once**. Report results whatever they show; a holdout failure is not grounds for re-tuning and re-running.

---

## 4. Freeze Mandate Accounting & Reconcile the Historical Record

- **Working mandate assumptions (recorded 2026-12-02, issue #13; not confirmed by Jean).** These stand in for Jean’s answers and are used everywhere this study needs a mandate term. If Jean later gives different answers, record them here with a date and rerun only the reporting, not the strategy search.

  | Term | Assumption |
  | --- | --- |
  | Investment horizon | 5 years |
  | Return target | 10% nominal USD net CAGR, pre-tax, after trading costs (primary); 9% reported separately for continuity with [frozen_experiment_spec.md](frozen_experiment_spec.md), but 9% alone does **not** satisfy the mandate |
  | Maximum tolerable loss | 20% peak-to-trough on daily NAV; 15% reported as the preferred ceiling and 10% as a reference |
  | Nature of the loss limit | Historical screening criterion, **not** an operational stop (so no exit, fill or re-entry rules are modeled) |
  | Account size | USD 2,000,000 (standard-contract tier is primary); USD 250,000 kept as a sensitivity tier |
  | Permissions | Exchange-traded futures, short positions and leverage allowed, subject to the 20% initial-margin-to-NAV cap; no OTC derivatives, options or single stocks |

  Until Jean confirms, evaluate drawdown ceilings of **10%, 15%, and 20%** and label every mandate verdict as resting on these assumptions.
- Retain the frozen ETF and Treasury-bill data (`data/frozen_2007_2025/`), point-in-time eligibility, monthly rebalance schedule, next-close execution, drifted holdings, and 25% per-ETF cap for all ETF benchmarks. Charge 5 bps per dollar of risky ETFs traded (repeat at 15 bps and 2-session execution lag); for futures, model explicit per-contract commissions + empirical half-spread + roll slippage, and stress at **2×–3× base slippage** and **2-session execution lag**.
- Recompute daily compounded wealth from an initial value of 1.0, including first-day losses and open drawdowns. Compute 1-day and 21-day 95% Expected Shortfall from the worst 5% of net loss probability mass. Verify **Chan (2021) Example 3.6 truncation invariance** (zero look-ahead) on the new futures engine before logging official results.
- Publish two primary summary tables:
  1. **Within-window rankings** for `2016–2025` and `Apr 2007–Dec 2015`.
  2. **Same-rule cross-window feasibility table**, retaining only rules meeting the same drawdown ceiling in *both* windows, ranked by $\min(\text{CAGR}_{07\text{–}15},\; \text{CAGR}_{16\text{–}25})$, with exact distance to the ceiling printed before rounding. Add the holdout result as a third column once it is opened.

---

## 5. Decision Rules & Statistical Inference

| Question | Decision rule |
| --- | --- |
| **Absolute mandate feasibility (Primary)** | Require the **same executable rule** to reach the agreed CAGR (10% primary; 9% continuity) and stay inside the agreed drawdown ceiling in **both** canonical windows, at base costs and under cost/lag stress tests, **and** to clear the DSR threshold below. Report shortfalls in percentage points for any failed condition. The holdout result is reported alongside and must not show a drawdown beyond the ceiling for the candidate to proceed to paper trading. |
| **Incremental value of breadth and carry (Phase A Step 2, B1, B2)** | Evaluate paired differences ($\Delta\text{CAGR}$, $\Delta\text{MDD}$, $\Delta\text{SR}$) with 95% stationary block bootstrap CIs (21-day mean block, plus 63-day and 126-day crisis-duration checks). Recognize finite-sample power ($\text{SE}(\text{SR}) \approx 0.32$ per decade): for these established **risk premia and diversification effects**, do not require a single-window 95% lower bound; instead require positive economic improvement in both windows and stress-test survival. |
| **Leverage, shorting and return stacking (Phase A Steps 3–4, B3)** | Return stacking and higher exposure ceilings are **leverage, not a premium**: they scale risk rather than add a return source. Require a positive lower 95% CI on $\Delta\text{SR}$ (not just $\Delta\text{CAGR}$) versus the next-lower permission rung in both windows, plus compliance with the drawdown ceiling and margin cap. |
| **Complexity gate (Optimizer / Appendix diagnostics)** | Require a strict bar before adding optimization complexity (such as Wasserstein DRMV over capped inverse volatility): positive lower 95% CI on $\Delta\text{SR}$ in both windows and compliance with the drawdown ceiling; otherwise retain the simpler rule by parsimony. |

**Trial budget and DSR threshold (frozen before Phase A).**
- The unified trial log already holds **258** rows from earlier phases. Budget for this study: **B0 ≤ 4**, **Phase A ≤ 20** (Step 4 alone is 3 ceilings × 2 vol targets × 2 capital tiers = 12), **Phase B = 6** (Section 2.2). Cost/lag stress reruns of a logged configuration are logged but do not count as new trials. Exceeding the budget requires a dated amendment in this document before the extra run.
- A mandate candidate must reach a **Deflated Sharpe Ratio ≥ 0.95** in each window, computed with the total logged trial count $N$. Also report DSR at an effective $N$ from clustering correlated trials, but the decision uses the conservative total. For reference, with ~50 independent trials and ~10 years of data, the best Sharpe ratio expected from noise alone is ~0.73.

Keep **one unified trial log** (`trial_log.csv` / `trial_log.jsonl`) covering every B0, Phase A, Phase B, benchmark, sensitivity, holdout and exploratory run.

---

## 6. Freeze Before Any Unseen Evidence

Before opening the holdout or forward evaluation, freeze and tag code, data SHA-256 hashes, contract roll calendars, cost assumptions, and reporting scripts.

## 7. Forward Paper Trading & the Decision Memo

Start the prospective paper-trading record at the first scheduled signal after the freeze, logging target vs. filled contracts/weights, execution shortfall, margin utilization, roll slippage, cash yield, and daily NAV. Review operational implementation after 12 monthly rebalances (acknowledging multiyear CAGR/MDD confirmation requires the full investment horizon).

Deliver a **one-page decision memo for Jean** reporting:
1. The B0 feasibility bound and whether it was passed.
2. The strongest same-rule candidate at each drawdown ceiling (10%, 15%, 20%), its closest passive/investable benchmark, and its holdout result.
3. The incremental net CAGR, MDD, volatility, and margin-to-equity from each permission (Vehicle → Breadth → Shorting → Leverage) and each Phase B engine upgrade (Multi-Horizon Trend, Trend + Carry, Return Stacking).
4. The **least permissive** vehicle, shorting, leverage, and capital-tier combination that qualifies—or, if every candidate misses, the closest feasible frontier point and exact shortfall.

---

## Appendix — Secondary ETF & Wasserstein Attribution Diagnostics

Because [jean_feasibility_memo.md](jean_feasibility_memo.md) already established that the unlevered 12-ETF universe cannot clear 10% net CAGR inside ≤20% MDD (and DRMV’s Sharpe spread over capped IV was statistically indistinguishable at $p \ge 0.18$), run the checks below as **secondary / parallel diagnostics** so primary engineering bandwidth stays focused on B0 and Phases A and B.

### A.1 Test whether lower exposure explains the ETF trend result
The static risk-matched `passive_30_20_50` comparison is already in [research_note_jean_mandate.md](research_note_jean_mandate.md). This check adds a *dynamic* risk-matched control. Freeze four monthly portfolios on the 12-ETF universe using the original 12-month positive-total-return signal and capped inverse-volatility weights (252-day shrinkage covariance on excess returns for volatility forecasts):
- **Always invested:** Original capped inverse-volatility portfolio across all active ETFs.
- **Fixed cash allocation (70/30):** 70% in that portfolio, 30% in T-bills (independent passive control).
- **Risk-matched control:** Unfiltered risky composition scaled at signal time by $\text{clip}(\hat\sigma_{\text{trend}} / \hat\sigma_{\text{unfiltered}}, 0, 1)$, balance in T-bills (isolates asset selection from time-varying risk scaling).
- **Trend portfolio:** Frozen 12-month eligibility rule moving excluded weights to T-bills.
- *Criterion:* Predeclare a **3.0 pp MDD improvement** over the risk-matched control (lower 95% CI clearing 3.0 pp in both windows) and report any CAGR gained or surrendered alongside leverage-clip dates.

### A.2 Isolate the contribution of Wasserstein robustness
The matched $\delta = 0$ vs. $\delta > 0$ comparison ran under issue #10 (the smallest frozen positive radius fell back on every solve). This check adds only a trailing-validation radius selection. Run the same mean–variance solver twice in each eligibility regime (trend-filtered primary; always-invested secondary), once at ambiguity radius $\delta = 0$ and once at $\delta > 0$, holding point-in-time means, shrinkage covariance, nominal return floor (computed before applying the radius constraint), cash budget, caps, turnover penalty, and fallback policy identical ([Solver](../../src/robust.py) · [Existing selection code](../../src/selection.py)). Remove joint tuning of the covariance estimator and target multiplier. Select $\delta > 0$ on the trailing validation window by net cash-excess Sharpe (breaking ties toward the smallest $\delta$), log constraint margins and fallback dates, and apply the Section 5 complexity gate before preferring $\delta > 0$ over $\delta = 0$ or capped inverse volatility.

### A.3 Small-account capital-efficient ETF proxy
Track a capital-efficient ETF implementation of B3 for accounts below USD 250k. Most such ETFs launched in 2018 or later, so label any pre-launch series as **simulated** from underlying futures/ETF returns, and do not count it toward the mandate verdict.
