# B0 feasibility bound: go/stop note for Jean

**Verdict: STOP.** None of the four pre-declared combinations of published trend, carry and a 60/40 core reaches the Sharpe ratio needed for 10% net CAGR at 10% volatility in *both* windows within a 20% drawdown. This holds after a fee and cost haircut, and it still holds with no haircut. The closest rule, a 60/40 core with a trend overlay, falls short by 0.21 Sharpe in 2007–2015 and 0.30 in 2016–2025, and its 2007–2015 drawdown (−21.1%) is beyond the ceiling.

**Recommendation.** Do not buy futures data or build the futures engine for this mandate (issues #14–#22) unless Jean explicitly asks to continue. B0 bounds what idealized, published versions of the Phase B engines achieved, and a custom futures build would have to beat them by a wide margin. Jean's realistic choices are a lower return target (about 7%–9%), a looser drawdown limit, or accepting that 10% at ≤20% drawdown was not achievable with these strategies in both historical windows.

Spec: [proposed_mandate_study.md](proposed_mandate_study.md) Section 2.1 · Config: [b0_feasibility.yaml](../../configs/b0_feasibility.yaml) · Results: [results/b0_feasibility/](../../results/b0_feasibility/) · Issue #12. Mandate terms are the working assumptions recorded under issue #13.

## What was tested

| Input | Source | Fees and costs |
| --- | --- | --- |
| Trend | AQR *Time Series Momentum: Factors, Monthly*, `TSMOM` (long/short 12-month trend, 58 futures and forwards) | Academic factor, gross; haircut 0.20 Sharpe per year (~2%/yr at 10% vol), sized by trailing 36-month vol |
| Carry | AQR *Century of Factor Premia*, `All Macro Carry` (equity indices, bonds, currencies, commodities) | Gross of fees and trading costs per AQR; same haircut |
| Core | 60/40 `SPY`/`IEF`, monthly rebalanced, 5 bps per dollar traded, rebuilt from the frozen ETF snapshot | Net. Tracks the frozen `static_60_40` series with monthly correlation 0.9995 (2007–2015) and 0.9999 (2016–2025) |

The combinations use only the 60/40 core, to stay within the budget of four. It is the more favourable choice: its Sharpe ratio beat the capped inverse-volatility ETF core in both windows (0.68 vs 0.56 and 0.75 vs 0.63, table below), and the two cores are 0.89–0.93 correlated, so a capped inverse-volatility core would only lower the bound.

Each combination puts its legs at equal risk and scales to 10% volatility using only the trailing 36 months. Borrowing to lever the cash-funded core costs T-bill + 75 bps; trend and carry are futures-style excess returns already financed at the T-bill rate. Windows are April 2007–December 2015 (105 months) and January 2016–December 2025 (120 months). The raw AQR workbooks are not committed (public repository); [their manifest](../../data/published_indices_2026_12/manifest.json) records URLs and SHA-256 hashes.

## Required Sharpe ratio for 10% net CAGR

| Window | Average T-bill | at 8% vol | at 10% vol | at 12% vol |
| --- | --- | --- | --- | --- |
| Apr 2007–2015 | 0.6% | 1.22 | **0.99** | 0.85 |
| 2016–2025 | 2.2% | 1.01 | **0.83** | 0.71 |

## The streams on their own

| Stream (excess over T-bills) | 2007–2015 Sharpe | 2016–2025 Sharpe |
| --- | --- | --- |
| Trend, gross | 0.77 | 0.03 |
| Trend, after haircut | 0.59 | −0.19 |
| Carry, gross | 0.25 | −0.17 |
| Carry, after haircut | 0.05 | −0.33 |
| 60/40 core | 0.68 | 0.75 |
| Capped inverse-volatility ETF core (frozen) | 0.56 | 0.63 |

Monthly correlations of the gross streams:

| Pair | 2007–2015 | 2016–2025 |
| --- | --- | --- |
| Trend vs 60/40 | −0.07 | −0.29 |
| Trend vs capped inverse-volatility core | −0.02 | −0.29 |
| Carry vs 60/40 | 0.44 | 0.09 |
| Carry vs capped inverse-volatility core | 0.43 | 0.11 |
| 60/40 vs capped inverse-volatility core | 0.89 | 0.93 |
| Trend vs carry | −0.11 | 0.09 |

The long/short trend factor does diversify the core, as the study assumed (unlike the long-or-cash ETF trend rule, which was 0.67–0.76 correlated with 60/40). The problem is its return: published trend earned almost nothing over 2016–2025 before costs, and multi-asset carry lost money there. Diversification cannot lift a combination built on a near-zero-Sharpe leg to 0.83.

## The four combinations at 10% target volatility

After the 0.20 Sharpe haircut (base case, logged as trials):

| Combination | Sharpe 07–15 | Sharpe 16–25 | Net CAGR 07–15 | Net CAGR 16–25 | Max DD 07–15 | Max DD 16–25 |
| --- | --- | --- | --- | --- | --- | --- |
| Trend alone | 0.62 | −0.17 | 7.4% | 0.1% | −13.5% | −23.3% |
| Trend + carry | 0.44 | −0.43 | 5.1% | −3.2% | −15.0% | −45.4% |
| **Core + trend** | **0.78** | **0.53** | **9.4%** | **7.2%** | **−21.1%** | **−13.3%** |
| Core + trend + carry | 0.51 | 0.19 | 6.3% | 3.7% | −30.9% | −16.0% |
| *Required* | *0.99* | *0.83* | *10%* | *10%* | *≥ −20%* | *≥ −20%* |

With no haircut (cost sensitivity, an upper bound), the best is still core + trend at 0.90 / 0.70 Sharpe and 11.0% / 9.0% CAGR: short of the required 0.99 in 2007–2015 and 0.83 in 2016–2025.

Core + trend borrowed up to 0.41× NAV and averaged 1.5× gross exposure. Realized volatility overshot the 10% target in 2007–2015 (11.5%–12.2% across combinations; 11.7% for core + trend) and was close to it in 2016–2025 (9.7%–11.3%). Core + trend's −21.1% drawdown, its deciding breach, came at that higher realized volatility; at exactly 10% it would be shallower, but its Sharpe ratio would still be short of 0.99.

## Caveats

- **Monthly drawdowns understate daily drawdowns.** Daily peak-to-trough losses would be deeper, so the drawdown results above are flattering. Passing B0 was necessary, not sufficient; failing it is decisive.
- **The haircut is a judgement.** 0.20 Sharpe per year is modest next to typical managed-futures fees (often 1%–2% management plus performance fees). The zero-haircut run shows the verdict does not depend on it.
- **AQR rebuilds full history on each update**, so a later download can differ slightly from the hashed files used here.
- **Trailing-volatility estimates for the first months of 2007 use 2004–2007 data.** That overlaps the reserved 1990–March 2007 holdout period, but only for volatility estimates, not for any reported return. The futures holdout protocol is unaffected because no futures data was used.
- **Financing scope.** T-bill + 75 bps is charged only on borrowing to lever the cash-funded 60/40 core. Trend and carry are futures-style excess returns, so their leverage (trend + carry ran at 2.7–4.5× gross) carries only the implicit T-bill financing already in the series. Charging the spread there too could only lower these results.
- **Trial log.** B0 used its budget of four trials (the four combinations). Each was logged once per window as a base-case row (category `diagnostic`) and once more at zero haircut (category `sensitivity`), for 16 rows under phase `b0_feasibility`. Following the frozen DSR rule, every logged row counts toward N. B0's monthly rows have no daily Sharpe ratio, so they raise N without entering the cross-trial Sharpe variance. The log now holds 274 trials, and the Phase 3 Deflated Sharpe table was recomputed with that N (its highest DSR moved from 0.591 to 0.586 in 2016–2025 and from 0.775 to 0.772 in 2007–2015).

## What would change the verdict

- A lower hurdle: at about 7% net CAGR, core + trend's 2016–2025 result (7.2%) and drawdowns would be close, though its 2007–2015 drawdown would still need checking against daily data.
- A higher volatility target: at 12% volatility the required Sharpe ratios fall to 0.85 / 0.71, but drawdowns scale up with it, and core + trend already breaches −20% at 10%.
- Evidence of a trend implementation materially better than AQR's published factor in 2016–2025. The futures build would be the way to test that, at the cost the study set out to avoid.
