# Local Drive Library Review & US ETF Transferability

**Scope:** GitHub Issue #3 — Phase 2B review of the six shortlisted books and research reports under `G:\My Drive\books to read\quant 全家桶` specified in [research-plan.md](../../research-plan.md#L30-L42).  
**Target Mandate:** Liquid, long-only USD ETFs plus cash / short Treasury-bill proxy, no leverage or shorting, targeting ~10% net USD CAGR subject to an agreed maximum drawdown limit (`research-plan.md`).

---

## 1. Shortlist Inventory & Verification Summary

| Priority | Shortlist Item | Verified Local File(s) | Edition / Date / Length | Access Status |
| --- | --- | --- | --- | --- |
| 1 | Robert Carver, *Systematic Trading* | `1.Quant数学基础\7.统计学必学（英文60本）\Robert Carver - Systematic Trading_ A unique new method for designing trading and investing systems (2015, Harriman House) - libgen.lc.pdf` | 1st ed. (2015, Harriman House), Hardback ISBN `9780857194459` / eBook ISBN `9780857195005`, 326 PDF pages | **Full text accessible** |
| 1 | Ernest P. Chan, *Quantitative Trading* | `5.Quant交易策略\1.量化策略（44本）\Quantitative trading HOW TO BUILD YOUR OWN ALGORITHMIC TRADING BUSINESS.pdf` (2nd ed.); also `Ernie Chan - Quantitative Trading_ How to Build Your Own Algorithmic Trading Business (2008, Wiley) - libgen.lc.pdf` & `Quantitative Trading.pdf` (1st ed.) | 2nd ed. (2021, Wiley), Hardback ISBN `9781119800064` / ePDF `9781119800088`, 256 PDF pages; 1st ed. (2008, Wiley), ISBN `9780470284889`, 204 PDF pages | **Full text accessible** (both editions verified; Ch. 3 extracted from 2nd ed.) |
| 1 | GF Securities, *大类资产配置体系：基于预期不确定性优化* | `5.Quant交易策略\2.精选研报（121份）\4.资产量化（16份）\大类资产配置体系：基于预期不确定性优化.pdf` | Ma Pufan & Yan Jiawei, GF Securities Financial Engineering, 2017-02-13, 42 slides | **Partially accessible** (prose and tables extracted; formula objects on slides 28–30, 32 are image-embedded) |
| 1 | Huatai Securities, *基于 CSCV 框架的回测过拟合概率* | `5.Quant交易策略\2.精选研报（121份）\3.AI量化（41份）\20190617-人工智能系列之二十二：基于CSCV框架的回测过拟合概率.pdf` | Lin Xiaoming, Chen Ye, Li Ziyu, He Kang, Huatai Securities AI Series #22, 2019-06-17, 22 pages | **Full text accessible** |
| 2 | Grinold & Kahn, *主动投资组合管理* (2nd ed.) | `0.Quant行业入门\3.经典入门（20本）\18.主动投资组合管理 创造高收益并控制风险的量化投资方法（原书第2版）(高清).pdf` | Chinese translation of 2nd ed., 530 PDF pages (`Pdg2Pic` / `FreePic2Pdf_Lib v3.02`) | **Source access gap** (image-only scanned PDF; 0/10 sampled pages yielded text) |
| 2 | Bohai Securities, *初识量化趋势交易体系* (CTA Series #1) | `5.Quant交易策略\2.精选研报（121份）\2.期货量化（37份）\初识量化趋势交易体系+金融工程cta策略专题报告之一.pdf` | Pan Binghong & Hao Liang, Bohai Securities, 2016-12-29, 16 pages | **Full text accessible** (covers Part 1 / non-ferrous metals only) |

---

## 2. Source Access Gaps

1. **Grinold & Kahn, *主动投资组合管理* (2nd ed., Chinese translation):**
   - **File:** `0.Quant行业入门\3.经典入门（20本）\18.主动投资组合管理 创造高收益并控制风险的量化投资方法（原书第2版）(高清).pdf` (530 pages).
   - **Gap:** Created with `Pdg2Pic` / `FreePic2Pdf_Lib - v3.02`; `0/10` sampled pages (`1, 6, 11, 21, 51, 101, 201, 301, 401, 501`) returned any extractable text via `pypdf`. Only 12 top-level chapter bookmarks (`1` through `12`) are present. No English edition of *Active Portfolio Management* was found in `0.Quant行业入门\3.经典入门（20本）`.
   - **Impact:** Forecast-to-weights (Fundamental Law of Active Management, IC-to-alpha scaling), benchmark-relative risk, and attribution formulas cannot be cited directly from this local copy without OCR or an alternative text edition.
2. **GF Securities (`大类资产配置体系：基于预期不确定性优化.pdf`), slides 28–30 & 32:**
   - **Gap:** The mathematical formulation of the expected-return uncertainty set $U$ (slides 28–29), the step-by-step robust optimization objective (slide 30), and the conditional robust-trigger inequality (slide 32) are embedded as PowerPoint equation images rather than text.
   - **Impact:** The prose intuition ("优先配置收益确定性较高的资产", "分步求解", "在预期误差较大时采用 Robust 优化") and all backtest tables (slides 13, 15, 16, 34, 36) were extracted directly, but the exact norm/geometry of $U$ (e.g., box vs. ellipsoidal) and threshold value on slide 32 cannot be verified from text alone.
3. **Bohai Securities (`初识量化趋势交易体系+金融工程cta策略专题报告之一.pdf`):**
   - **Scope Gap:** This is Part 1 ("专题报告之一") of a multi-part series. It documents the 4-tier capital/margin framework and backtests only the non-ferrous metals sector (copper and aluminum, pp. 7–13); results for the remaining three sectors (ferrous, chemicals, agriculture) and the aggregated 18-contract portfolio are deferred to subsequent reports not included in the shortlist.

---

## 3. Extracted Methods & Citations by Source

### 3.1 Robert Carver, *Systematic Trading* (2015, Harriman House)
- **Chapters read:** Ch. 8 (*Combined Forecasts*, book pp. 125–133), Ch. 9 (*Volatility targeting*, pp. 135–151), Ch. 10 (*Position Sizing*, pp. 153–163), Ch. 11 (*Portfolios*, pp. 165–176), Ch. 14 (*Asset Allocating Investor*, pp. 225–244).
- **Key methods extracted:**
  - **Forecast scaling & capping (Ch. 8, pp. 128–133; Ch. 10, p. 161):** Forecasts are scaled to a long-run average absolute value of `10` and capped at `[-20, +20]`. For a static asset allocator ("no-rule" rule, Ch. 7 p. 116 & Ch. 14 p. 228), the forecast is fixed at `+10`.
  - **Volatility targeting (Ch. 9, Table 25 p. 147 & Table 26 p. 148; p. 151):** Uses Half-Kelly to cap percentage volatility target by expected Sharpe ratio and skew (e.g., for an asset allocator with zero skew and realistic max `SR <= 0.40`, recommended max vol target is `20%`; halved for negative skew). Daily cash volatility target = `(trading capital * % vol target) / 16` (assuming 256 trading days/yr, p. 151). Profits/losses are rolled into trading capital daily/weekly (p. 149).
  - **Subsystem position sizing (Ch. 10, pp. 159–161):** `volatility scalar = daily cash volatility target / instrument value volatility`; `subsystem position = (volatility scalar * forecast) / 10`.
  - **Instrument weights, IDM, and position inertia (Ch. 11, pp. 166–175):** `portfolio instrument position = subsystem position * instrument weight * IDM`, where Instrument Diversification Multiplier (IDM) is computed from subsystem return correlations (unadjusted instrument correlations for static allocators; `0.7x` instrument correlations for dynamic systems, p. 170) and capped at `2.5` to guard against crisis correlation spikes (p. 170). **Position inertia** (p. 173–174): do not trade if current rounded position is within `10%` of target position.
  - **Unleveraged ETF Asset Allocator calibration (Ch. 14, pp. 227–232):** Uses a slow `20-week` (`100` business-day SMA or `144`-day EWMA, p. 228 & fn. 150) volatility lookback to keep ETF turnover around `0.4` round trips/year (`~0.032` SR annual cost drag, `~0.24%`/yr at `7.5%` vol, p. 230). Because an unleveraged ETF portfolio cannot borrow, Carver sets a `90%` desired leverage factor (leaving `10%` cash reserve for vol drops, p. 229) and solves iteratively for the achievable vol target (`7.5%` in his 10-ETF example, p. 230). Explicitly notes that at `SR = 0.4` and `7.5%` vol, expected excess return is only `3.0%/yr + risk-free rate`—to earn more without leverage, one must reduce or exclude low-volatility bonds (p. 230).

### 3.2 Ernest P. Chan, *Quantitative Trading* (2nd ed., 2021, Wiley)
- **Chapters read:** Contents (pp. vii–x), Preface to 2nd Ed. (pp. xi–xiv), Ch. 3 (*Backtesting*, book pp. 33–79, specifically *Split and Dividend Adjustment*, *Survivorship Bias*, *Look-Ahead Bias* pp. 58–59, *Data-Snooping Bias* pp. 59–63, *Sensitivity Analysis* pp. 71–72, and *Transaction Costs* pp. 72–77).
- **Key methods extracted:**
  - **Look-ahead bias truncation test (Ch. 3, pp. 58–59):** Run the backtest on `[1, T]` to produce positions file `A`, then re-run on truncated data `[1, T - N]` (`N = 10` to `100` days) to produce `B`. Truncate the last `N` rows of `A` and verify `A == B` element-by-element. Any discrepancy proves look-ahead leakage.
  - **Data-snooping & parameter parsimony (Ch. 3, pp. 59–63):** Rule of thumb: at most `5` free parameters (p. 60). Cites Bailey et al. (2014) *Deflated Sharpe Ratio* and Bailey et al. (2012) *Minimum Backtest Length* (e.g., to be 95% confident true `SR >= 1`, a backtest `SR >= 1.5` requires `2,739` daily observations, or `10.87` years, p. 61).
  - **Sensitivity analysis & parameter averaging (Ch. 3, pp. 71–72):** Perturb parameters and remove conditions one-by-one; if out-of-sample performance collapses outside a narrow optimum, the model is overfit. Where multiple parameter sets are viable, split capital across them rather than picking the single in-sample winner (p. 72).
  - **Execution realism (Ch. 3, p. 72; Ch. 5):** Explicitly model commissions, bid-ask spread, slippage, and market impact; validate operational plumbing with paper trading (p. 62).

---

## 4. Comparison: Local CSCV Report vs. Bailey et al. (2014 / 2017)

**Local report:** Huatai Securities (`20190617-人工智能系列之二十二：基于CSCV框架的回测过拟合概率.pdf`, 22 pp.).  
**Reference papers cited in report (p. 4, p. 6, p. 20):**
- Bailey, D. H., Borwein, J., López de Prado, M., & Zhu, Q. J. (2014), *"Pseudo-mathematics and financial charlatanism: The effects of backtest overfitting on out-of-sample performance,"* *Notices of the AMS*, 61(5), 458–471.
- Bailey, D. H., Borwein, J., López de Prado, M., & Zhu, Q. J. (2017), *"The probability of backtest overfitting,"* *Journal of Computational Finance*, 20(4), 39–70 (circulated earlier as the 2013/2014 working paper linked in `research-plan.md`).

### 4.1 Methodological Alignment & Differences
1. **CSCV / PBO mechanics (Report pp. 6–8):** Huatai implements the exact CSCV construction from Bailey et al.: form an $M_{T \times N}$ matrix of $N$ strategy return series over $T$ periods, partition into an even number $S$ of contiguous blocks of length $T/S$, enumerate all $\binom{S}{S/2}$ combinations to form equal-length in-sample ($J$) and out-of-sample ($\bar{J}$) sets, identify $n^* = \arg\max_n \text{SR}_n(J)$, compute $n^*$'s relative OOS rank $\omega$, transform to logit $\lambda = \log(\omega / (1-\omega))$, and compute PBO as the probability that $n^*$ falls in the bottom half out-of-sample.
2. **Minor notation slip in Huatai (p. 7):** Huatai defines $\omega = \text{Rank}(n^*)/(N+1)$ using *descending* rank (so smaller $\omega$ is better, e.g., $\omega = 0.125$ is 1st of 7, p. 12). Under descending rank, overfitting corresponds to $\omega > 0.5$ ($\lambda > 0$). On p. 7, the integral formula mistakenly writes $\int_{-\infty}^0 f(\lambda)d\lambda = \#\{\omega_m < 0.5\}/\binom{S}{S/2}$, though the immediately following prose and all empirical tables (pp. 12–15) correctly count $\omega \ge 0.5$.
3. **Evaluation metric adaptation (pp. 12–13):** Bailey et al. focus primarily on Sharpe ratio; Huatai demonstrates that for benchmarked portfolios (CSI 500 index-enhanced), ranking by raw Sharpe ratio yields misleadingly high PBO (`45.0%–54.3%`) due to shared market beta, whereas ranking by **Information Ratio** lowers PBO to `16.7%–46.9%` (`34.5%` at $T/S = 8$).
4. **Empirical contrast across strategy types (pp. 9–15, Charts 5, 17, 20, 23):**
   - *Case 1 (7 ML stock-selection models, $T=96$ mo, 2011–2019):* Long-short SR PBO `7.4%` ($T/S=8$), Top-decile SR PBO `20.6%`, Index-enhanced IR PBO `34.5%`.
   - *Case 2 (6 CV schemes for LR/XGBoost, $T=96$ mo):* Long-short SR PBO `20%–50%` (LR) and `10%–40%` (XGBoost).
   - *Case 3 (50ETF dual-MA timing, $T=168$ mo, 2005–2019, 2.5 bps one-way cost, $T+1$ close fill):* Choosing best MA pair among `7` candidates gives PBO `74.3%–80.1%` (for $T/S \in \{12,14,21,28\}$); grid-searching `91` pairs gives PBO `57.1%–70.0%`. Thus single-ETF timing parameter selection is heavily overfit.

### 4.2 Implications for Our US ETF Mandate
- **Do not grid-search trend parameters:** Huatai's Case 3 (single-ETF dual-MA timing) is directly analogous to tuning lookbacks on US ETFs and shows `57%–80%` PBO. This strongly supports `research-plan.md` §3's decision to **freeze a single canonical 12-month time-series momentum rule** rather than optimizing lookbacks.
- **Limitations of CSCV alone:** As Huatai explicitly warns (p. 1, p. 21), CSCV shuffles contiguous blocks and **ignores path-dependence and regime autocorrelation**. Moreover, with small $N$ (e.g., 4 strategies in our 2×2 design), CSCV has coarse rank resolution; it should complement—not replace—prespecified trial logging, the 2007–2015 out-of-regime validation, and Deflated Sharpe Ratio / stationary block bootstrap.

---

## 5. Transferability Evaluation to a Liquid, Long-Only USD ETF Mandate

### 5.1 GF Securities Multi-Asset Uncertainty Report (`大类资产配置体系：基于预期不确定性优化.pdf`)
- **What it tests (slides 11–16, 32–36):** Monthly rebalanced allocation across 6 indices (CSI 300, S&P 500, Hang Seng, NYMEX Crude, SGE Gold, CSI Aggregate Bond) over a 3-year window (`2014-01-01` to `2016-12-31`). Compares standard MVO (constrained by either 95% monthly VaR/downside or annualized volatility) against a conditional Robust MVO that penalizes assets with high expected-return estimation error. At an `8%` vol target (slide 36), Robust MVO raises CAGR from `10.29%` to `11.92%` and cuts max drawdown from `12.22%` to `5.70%` (vs. `4%` monthly downside control: `13.21%` CAGR, `6.62%` max DD, slide 34). Also tests Risk Parity (`7.07%` CAGR, `3.01%` max DD) and Risk Parity + trend timing (`10.23%` CAGR, `4.66%` max DD, slide 16).
- **Transferability assessment:**
  - **What transfers:** The empirical demonstration (slides 18–25) that **expected-return estimation error dominates volatility and correlation error** in MVO weight instability, and that penalizing uncertain return estimates reduces turnover/drawdown. This directly supports our Wasserstein / robust mean-variance design (`src/robust.py`).
  - **What does NOT transfer directly:**
    1. *Sample length & regime bias:* 36 months (`2014–2016`) is far too short and coincided with a strong Chinese bond bull market; realized `SR > 1.2` is not credible over multi-decade US ETF samples.
    2. *Uninvestable index proxies & zero costs:* Uses spot/index series (e.g., NYMEX Crude `CL.NYM`, CSI Total Bond) with no ETF expense ratios, bid-ask spreads, or futures roll drag, and frames asset access around Chinese FOF/QDII restrictions (slides 4, 7) that do not apply to US-listed ETFs.
    3. *Conditional robust trigger:* Applying Robust MVO only when estimation error exceeds a threshold (slide 32) introduces an extra unverified hyperparameter.

### 5.2 Bohai Securities Futures CTA Report (`初识量化趋势交易体系+金融工程cta策略专题报告之一.pdf`)
- **What it tests (pp. 4–13):** A 4-tier futures CTA hierarchy (50% max portfolio margin -> sector weights -> equal weight per selected contract -> equal weight per strategy) with 3 trend rules: BOLL `(n, b, FilterLen, isFilter)`, ATR Channel `(n, b, FilterLen, isFilter)`, and MACD `(FLen, SLen, DLen, FilterLen, isFilter)` across hourly, daily, and weekly bars. Backtests copper BOLL daily (`2.5%` margin, `2.36%` CAGR, `11.63%` max DD, `-0.15` Sharpe, `+14.24%` in 2008), copper ATR daily (`2.5%` margin, `2.22%` CAGR, `12.29%` max DD), and aluminum ATR weekly (`5%` margin, `2.80%` CAGR, `17.72%` max DD) over `1995–2016` with 1-tick slippage and 20 RMB/contract commission.
- **Transferability assessment:**
  - **What transfers:**
    1. *Avoiding unconstrained ATR concentration (p. 4):* Bohai rejects Turtle/ATR sizing because low-volatility range-bound contracts consume excessive margin and crowd out diversification. In our long-only ETF mandate, `research-plan.md` §3 addresses this via **total-portfolio per-asset caps (e.g., 25%)** with unallocated trend-filtered capital held in short T-bills.
    2. *Skepticism toward over-parameterized indicators (p. 12):* Bohai drops MACD in metals because its 5 parameters exhibit severe temporal instability—consistent with Chan (p. 60) and Huatai Case 3.
  - **What does NOT transfer directly:**
    1. *Shorting & leverage:* Copper strategies earned `+14%–15%` in 2008 by shorting futures on margin. A long-only, unleveraged USD ETF portfolio cannot profit from falling markets; trend filtering can only avoid drawdowns by rotating to T-bills.
    2. *Futures mechanics:* Volume-based next-open contract rolls and `2.5%–5%` margin allocations do not map to fully funded, dividend-adjusted ETFs.
    3. *Ex-post contract/timeframe selection:* Excluding 4 of 6 sector contracts (zinc, lead, nickel, tin) and selecting hourly vs. daily vs. weekly bars per contract after inspecting history (pp. 11–12) introduces selection bias that must be avoided in our frozen Phase 3 ETF test.

### 5.3 Carver (2015) & Chan (2021) — Practical US ETF Implementation Takeaways
- **Return realism without leverage (Carver Ch. 14, p. 230):** An unleveraged, diversified stock-bond ETF portfolio capped at `90%` invested (`7.5%` vol target) with `SR = 0.4` yields only `~3.0% + T-bill` net. Reaching `~10%` net USD CAGR without leverage requires either concentrated equity/risky-asset exposure (accepting higher drawdown) or strong genuine alpha—confirming the core feasibility question in `research-plan.md`.
- **Turnover & cost control (Carver Ch. 11 & 14):** Slow volatility estimation (`100`-day SMA / `144`-day EWMA) and `10%` position inertia keep ETF turnover low (`~0.4` round trips/yr), though in our core 2×2 test (`research-plan.md` §3) no-trade bands are disabled first so trend exits are not delayed, then tested separately as an execution overlay.
- **Backtest hygiene (Chan Ch. 3):** Enforce the `T - N` truncation check for look-ahead bias, use split/dividend-adjusted total returns, keep free parameters minimal, and test sensitivity before freezing.
