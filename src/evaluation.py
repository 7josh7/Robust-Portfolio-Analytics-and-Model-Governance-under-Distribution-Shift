"""Statistical evaluation layer for walk-forward backtest results.

Adds inference on top of the rolling backtest artifacts produced by
``scripts/run_backtest.py``: stationary-block-bootstrap confidence
intervals, probabilistic and deflated Sharpe ratios, pairwise Sharpe
difference tests (Jobson-Korkie/Memmel and block bootstrap), Newey-West
alpha regressions, regime-conditional summaries, and transaction-cost
sensitivity rebuilt from gross returns and executed turnover.

All statistics operate on strictly out-of-sample daily returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sstats

from .backtest import (
    annualized_return,
    annualized_volatility,
    cash_excess_sharpe_ratio,
    cvar,
    downside_deviation,
    excess_returns,
    sharpe_ratio,
)
from .features import max_drawdown

EULER_GAMMA = 0.5772156649015329


# ---------------------------------------------------------------------------
# Stationary block bootstrap (Politis & Romano, 1994)
# ---------------------------------------------------------------------------

def stationary_bootstrap_indices(
    n_obs: int,
    avg_block: float,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate index matrix (n_boot, n_obs) via the stationary bootstrap."""

    p = 1.0 / float(avg_block)
    starts = rng.integers(0, n_obs, size=(n_boot, n_obs))
    restart = rng.random(size=(n_boot, n_obs)) < p
    restart[:, 0] = True
    indices = np.empty((n_boot, n_obs), dtype=np.int64)
    current = starts[:, 0].copy()
    for t in range(n_obs):
        new_start = restart[:, t]
        current = np.where(new_start, starts[:, t], (current + 1) % n_obs)
        indices[:, t] = current
    return indices


def _vectorized_ann_return(samples: np.ndarray, periods_per_year: int = 252) -> np.ndarray:
    wealth = np.prod(1.0 + samples, axis=1)
    return wealth ** (periods_per_year / samples.shape[1]) - 1.0


def _vectorized_ann_vol(samples: np.ndarray, periods_per_year: int = 252) -> np.ndarray:
    return samples.std(axis=1, ddof=1) * np.sqrt(periods_per_year)


def _vectorized_sharpe(samples: np.ndarray, periods_per_year: int = 252) -> np.ndarray:
    vol = _vectorized_ann_vol(samples, periods_per_year)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(vol > 0, _vectorized_ann_return(samples, periods_per_year) / vol, np.nan)


def _vectorized_arithmetic_sharpe(samples: np.ndarray, periods_per_year: int = 252) -> np.ndarray:
    sd = samples.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, samples.mean(axis=1) / sd * np.sqrt(periods_per_year), np.nan)


def _vectorized_max_drawdown(samples: np.ndarray) -> np.ndarray:
    wealth = np.cumprod(1.0 + samples, axis=1)
    peak = np.maximum.accumulate(wealth, axis=1)
    return (wealth / peak - 1.0).min(axis=1)


def bootstrap_summary_table(
    daily_returns: pd.DataFrame,
    n_boot: int = 2000,
    avg_block: float = 21.0,
    seed: int = 7,
    ci: float = 0.95,
    cash_returns: pd.Series | None = None,
) -> pd.DataFrame:
    """Point estimates with bootstrap CIs for Sharpe, return, and max drawdown."""

    lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2
    rng = np.random.default_rng(seed)
    index_cache: dict[int, np.ndarray] = {}
    rows = []
    for name in daily_returns.columns:
        r = daily_returns[name].dropna()
        values = r.to_numpy()
        if len(values) not in index_cache:
            index_cache[len(values)] = stationary_bootstrap_indices(len(values), avg_block, n_boot, rng)
        idx = index_cache[len(values)]
        samples = values[idx]
        sr_dist = _vectorized_sharpe(samples)
        ar_dist = _vectorized_ann_return(samples)
        dd_dist = _vectorized_max_drawdown(samples)
        row = {
            "strategy": name,
            "sharpe": sharpe_ratio(r),
            "sharpe_lo": np.quantile(sr_dist, lo_q),
            "sharpe_hi": np.quantile(sr_dist, hi_q),
            "ann_return": annualized_return(r),
            "ann_return_lo": np.quantile(ar_dist, lo_q),
            "ann_return_hi": np.quantile(ar_dist, hi_q),
            "max_drawdown": max_drawdown(r),
            "max_drawdown_lo": np.quantile(dd_dist, lo_q),
            "max_drawdown_hi": np.quantile(dd_dist, hi_q),
        }
        if cash_returns is not None:
            ex = excess_returns(r, cash_returns)
            ex_dist = _vectorized_arithmetic_sharpe(ex.to_numpy()[idx])
            row["cash_excess_sharpe"] = cash_excess_sharpe_ratio(r, cash_returns)
            row["cash_excess_sharpe_lo"] = np.quantile(ex_dist, lo_q)
            row["cash_excess_sharpe_hi"] = np.quantile(ex_dist, hi_q)
        rows.append(row)
    return pd.DataFrame(rows).set_index("strategy")


# ---------------------------------------------------------------------------
# Probabilistic and deflated Sharpe ratio (Bailey & Lopez de Prado, 2012/2014)
# ---------------------------------------------------------------------------

def _sharpe_daily(returns: pd.Series) -> float:
    r = returns.dropna()
    sd = r.std()
    return float(r.mean() / sd) if sd > 0 else np.nan


def probabilistic_sharpe_ratio(
    returns: pd.Series,
    sr_benchmark_daily: float = 0.0,
    cash_returns: pd.Series | None = None,
) -> float:
    """P[true SR > benchmark], adjusting for skewness and kurtosis (non-annualized SR)."""

    r = excess_returns(returns.dropna(), cash_returns)
    n = len(r)
    if n < 3:
        return np.nan
    sr = _sharpe_daily(r)
    if not np.isfinite(sr):
        return np.nan
    skew = float(sstats.skew(r))
    kurt = float(sstats.kurtosis(r, fisher=False))
    radicand = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    if not np.isfinite(radicand) or radicand <= 0:
        return np.nan
    denom = np.sqrt(radicand)
    z = (sr - sr_benchmark_daily) * np.sqrt(n - 1) / denom
    return float(sstats.norm.cdf(z))


def expected_max_sharpe(n_trials: int, sr_variance_daily: float) -> float:
    """E[max SR] across n_trials of zero-true-SR strategies (daily units)."""

    if n_trials <= 1 or not np.isfinite(sr_variance_daily) or sr_variance_daily <= 0:
        return 0.0
    z1 = sstats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = sstats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(sr_variance_daily) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe_ratio(
    returns: pd.Series,
    candidate_daily_sharpes: pd.Series,
    cash_returns: pd.Series | None = None,
) -> dict[str, float]:
    """DSR: PSR against the expected max Sharpe from the pool of trials."""

    clean_candidates = candidate_daily_sharpes.dropna()
    sr_var = float(np.var(clean_candidates, ddof=1)) if len(clean_candidates) > 1 else 0.0
    sr0 = expected_max_sharpe(len(clean_candidates), sr_var)
    return {
        "sr0_daily": sr0,
        "sr0_annualized": sr0 * np.sqrt(252),
        "dsr": probabilistic_sharpe_ratio(returns, sr_benchmark_daily=sr0, cash_returns=cash_returns),
    }


# ---------------------------------------------------------------------------
# Pairwise Sharpe difference tests
# ---------------------------------------------------------------------------

def jobson_korkie_memmel_test(
    returns_a: pd.Series,
    returns_b: pd.Series,
    cash_returns: pd.Series | None = None,
) -> dict[str, float]:
    """Jobson-Korkie (1981) test with the Memmel (2003) correction."""

    joined = pd.concat([returns_a, returns_b], axis=1, join="inner").dropna()
    ra = excess_returns(joined.iloc[:, 0], cash_returns)
    rb = excess_returns(joined.iloc[:, 1], cash_returns)
    n = len(joined)
    sra, srb = _sharpe_daily(ra), _sharpe_daily(rb)
    rho = float(ra.corr(rb))
    theta = (1.0 / n) * (
        2.0 * (1.0 - rho)
        + 0.5 * (sra**2 + srb**2)
        - sra * srb * (rho**2)
    )
    if not np.isfinite(theta) or theta <= 1e-18:
        return {"sr_diff_annualized": (sra - srb) * np.sqrt(252), "z_stat": np.nan, "p_value": np.nan}
    z = (sra - srb) / np.sqrt(theta)
    return {
        "sr_diff_annualized": (sra - srb) * np.sqrt(252),
        "z_stat": float(z),
        "p_value": float(2.0 * (1.0 - sstats.norm.cdf(abs(z)))),
    }


def bootstrap_sharpe_difference_test(
    returns_a: pd.Series,
    returns_b: pd.Series,
    n_boot: int = 2000,
    avg_block: float = 21.0,
    seed: int = 7,
    cash_returns: pd.Series | None = None,
) -> dict[str, float]:
    """Two-sided block-bootstrap p-value for H0: SR_a == SR_b (Ledoit-Wolf style).

    Resamples the two series jointly (same time indices) so cross-correlation
    is preserved, then studentizes the observed Sharpe difference against the
    bootstrap distribution of differences recentered at the observed value.
    """

    joined = pd.concat([returns_a, returns_b], axis=1, join="inner").dropna()
    ra = excess_returns(joined.iloc[:, 0], cash_returns)
    rb = excess_returns(joined.iloc[:, 1], cash_returns)
    va, vb = ra.to_numpy(), rb.to_numpy()
    n = len(joined)
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(n, avg_block, n_boot, rng)

    def _sr(x: np.ndarray) -> float:
        sd = x.std(ddof=1)
        return x.mean() / sd if sd > 0 else np.nan

    def _sr_rows(matrix: np.ndarray) -> np.ndarray:
        sd = matrix.std(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(sd > 0, matrix.mean(axis=1) / sd, np.nan)

    observed = _sr(va) - _sr(vb)
    boot = _sr_rows(va[idx]) - _sr_rows(vb[idx])
    boot = boot[np.isfinite(boot)]
    centered = boot - boot.mean()
    p_value = float((np.abs(centered) >= abs(observed)).mean())
    return {
        "sr_diff_annualized": float(observed * np.sqrt(252)),
        "boot_se_annualized": float(boot.std(ddof=1) * np.sqrt(252)),
        "p_value": p_value,
        "ci_lo_annualized": float(np.quantile(boot, 0.025) * np.sqrt(252)),
        "ci_hi_annualized": float(np.quantile(boot, 0.975) * np.sqrt(252)),
    }


def pairwise_sharpe_tests(
    daily_returns: pd.DataFrame,
    candidates: list[str],
    benchmarks: list[str],
    n_boot: int = 2000,
    avg_block: float = 21.0,
    seed: int = 7,
    cash_returns: pd.Series | None = None,
) -> pd.DataFrame:
    rows = []
    for cand in candidates:
        for bench in benchmarks:
            jkm = jobson_korkie_memmel_test(
                daily_returns[cand], daily_returns[bench], cash_returns=cash_returns
            )
            boot = bootstrap_sharpe_difference_test(
                daily_returns[cand],
                daily_returns[bench],
                n_boot=n_boot,
                avg_block=avg_block,
                seed=seed,
                cash_returns=cash_returns,
            )
            rows.append(
                {
                    "candidate": cand,
                    "benchmark": bench,
                    "sr_diff_annualized": boot["sr_diff_annualized"],
                    "boot_ci_lo": boot["ci_lo_annualized"],
                    "boot_ci_hi": boot["ci_hi_annualized"],
                    "boot_p_value": boot["p_value"],
                    "jkm_z": jkm["z_stat"],
                    "jkm_p_value": jkm["p_value"],
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Newey-West alpha regression
# ---------------------------------------------------------------------------

def newey_west_alpha(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    lags: int = 21,
    cash_returns: pd.Series | None = None,
) -> dict[str, float]:
    """OLS of strategy on benchmark with HAC (Newey-West) errors; alpha annualized."""

    import statsmodels.api as sm

    joined = pd.concat([strategy_returns, benchmark_returns], axis=1, join="inner").dropna()
    y_series = excess_returns(joined.iloc[:, 0], cash_returns)
    x_series = excess_returns(joined.iloc[:, 1], cash_returns)
    y = y_series.to_numpy()
    x = sm.add_constant(x_series.to_numpy())
    model = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {
        "alpha_annualized": float(model.params[0] * 252),
        "alpha_t_stat": float(model.tvalues[0]),
        "alpha_p_value": float(model.pvalues[0]),
        "beta": float(model.params[1]),
        "r_squared": float(model.rsquared),
    }


def alpha_table(
    daily_returns: pd.DataFrame,
    candidates: list[str],
    benchmark: str,
    lags: int = 21,
    cash_returns: pd.Series | None = None,
) -> pd.DataFrame:
    rows = []
    for cand in candidates:
        res = newey_west_alpha(
            daily_returns[cand], daily_returns[benchmark], lags=lags, cash_returns=cash_returns
        )
        res["strategy"] = cand
        rows.append(res)
    return pd.DataFrame(rows).set_index("strategy")


# ---------------------------------------------------------------------------
# Conditional / subperiod summaries
# ---------------------------------------------------------------------------

def build_volatility_regimes(
    market_returns: pd.Series,
    lookback: int = 63,
    stressed_quantile: float = 2 / 3,
) -> pd.Series:
    """Label each day calm/stressed from trailing realized market volatility.

    Full-sample quantile thresholds make this a diagnostic conditioning
    variable, not a tradable signal; it is used only to describe when
    performance differences arise.
    """

    rolling_vol = market_returns.rolling(lookback).std() * np.sqrt(252)
    threshold = rolling_vol.quantile(stressed_quantile)
    labels = pd.Series(
        np.where(rolling_vol >= threshold, "stressed", "calm"),
        index=rolling_vol.index,
        name="vol_regime",
    )
    labels[rolling_vol.isna()] = np.nan
    return labels


def conditional_performance_table(
    daily_returns: pd.DataFrame,
    regime_series: pd.Series,
    cash_returns: pd.Series | None = None,
) -> pd.DataFrame:
    rows = []
    for strategy in daily_returns.columns:
        joined = pd.concat(
            [daily_returns[strategy], regime_series.rename("regime")], axis=1, join="inner"
        ).dropna()
        for regime_name, frame in joined.groupby("regime"):
            r = frame[strategy]
            row = {
                "strategy": strategy,
                "regime": regime_name,
                "days": len(r),
                "ann_return": annualized_return(r),
                "ann_vol": annualized_volatility(r),
                "sharpe": sharpe_ratio(r),
                "max_drawdown": max_drawdown(r),
                "cvar_5pct": cvar(r),
            }
            if cash_returns is not None:
                row["cash_excess_sharpe"] = cash_excess_sharpe_ratio(r, cash_returns)
            rows.append(row)
    return pd.DataFrame(rows)


def window_performance_table(
    daily_returns: pd.DataFrame,
    windows: dict[str, tuple[str, str]],
    cash_returns: pd.Series | None = None,
) -> pd.DataFrame:
    rows = []
    for label, (start, end) in windows.items():
        segment = daily_returns.loc[start:end]
        for strategy in segment.columns:
            r = segment[strategy].dropna()
            if r.empty:
                continue
            row = {
                "window": label,
                "strategy": strategy,
                "days": len(r),
                "cum_return": float((1 + r).prod() - 1),
                "ann_vol": annualized_volatility(r),
                "sharpe": sharpe_ratio(r),
                "max_drawdown": max_drawdown(r),
            }
            if cash_returns is not None:
                row["cash_excess_sharpe"] = cash_excess_sharpe_ratio(r, cash_returns)
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Transaction-cost sensitivity
# ---------------------------------------------------------------------------

def rebuild_net_returns(
    gross_daily_returns: pd.DataFrame,
    rebalance_results: pd.DataFrame,
    cost_bps: float,
) -> pd.DataFrame:
    """Recompute net returns at an arbitrary linear cost from executed turnover.

    Mirrors the engine's cost convention: turnover * bps / 10^4 deducted from
    the first day of each holding window.
    """

    net = gross_daily_returns.copy()
    for strategy in net.columns:
        strat_rb = rebalance_results[rebalance_results["strategy"] == strategy]
        for date, row in strat_rb.iterrows():
            cost = row["turnover"] * cost_bps / 10_000.0
            loc = net.index.searchsorted(date)
            if loc < len(net.index):
                net.iloc[loc, net.columns.get_loc(strategy)] -= cost
    return net


def cost_sensitivity_table(
    gross_daily_returns: pd.DataFrame,
    rebalance_results: pd.DataFrame,
    bps_grid: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0, 50.0),
    cash_returns: pd.Series | None = None,
) -> pd.DataFrame:
    rows = []
    for bps in bps_grid:
        net = rebuild_net_returns(gross_daily_returns, rebalance_results, bps)
        for strategy in net.columns:
            r = net[strategy].dropna()
            row = {
                "cost_bps": bps,
                "strategy": strategy,
                "ann_return": annualized_return(r),
                "sharpe": sharpe_ratio(r),
            }
            if cash_returns is not None:
                row["cash_excess_sharpe"] = cash_excess_sharpe_ratio(r, cash_returns)
            rows.append(row)
    return pd.DataFrame(rows)


def drawdown_recovery_stats(returns: pd.Series) -> dict[str, object]:
    """Compute max drawdown and peak-to-recovery duration in trading days."""

    clean = returns.dropna()
    if clean.empty:
        return {"max_drawdown": np.nan, "recovery_days": np.nan, "recovered": False}
    wealth = (1.0 + clean).cumprod()
    running_max = wealth.cummax()
    drawdowns = wealth / running_max - 1.0
    worst_dd = float(drawdowns.min())
    if worst_dd >= -1e-12:
        return {"max_drawdown": 0.0, "recovery_days": 0.0, "recovered": True}
    trough_date = drawdowns.idxmin()
    peak_date = wealth.loc[:trough_date].idxmax()
    peak_level = float(wealth.loc[peak_date])
    post_trough = wealth.loc[trough_date:]
    recovered_dates = post_trough[post_trough >= peak_level - 1e-12]
    if recovered_dates.empty:
        return {"max_drawdown": worst_dd, "recovery_days": np.nan, "recovered": False}
    recovery_date = recovered_dates.index[0]
    peak_pos = int(clean.index.get_loc(peak_date))
    recovery_pos = int(clean.index.get_loc(recovery_date))
    return {
        "max_drawdown": worst_dd,
        "recovery_days": float(recovery_pos - peak_pos),
        "recovered": True,
    }


def rolling_annualized_returns(
    returns: pd.Series,
    window: int = 756,
    periods_per_year: int = 252,
) -> pd.Series:
    """Compute rolling compounded annualized return over `window` trading days."""

    clean = returns.dropna()
    if len(clean) < window:
        return pd.Series(dtype=float, name=returns.name)
    log_sum = np.log1p(clean).rolling(window).sum()
    return np.expm1(log_sum * (float(periods_per_year) / float(window))).rename(returns.name)


def compute_factor_betas(
    strategy_returns: pd.Series,
    factor_returns: pd.DataFrame,
    cash_returns: pd.Series | None = None,
) -> dict[str, float]:
    """Compute OLS regression betas of excess strategy returns on excess factor returns."""

    joined = pd.concat([strategy_returns.rename("_strat"), factor_returns], axis=1, join="inner").dropna()
    if len(joined) < 5:
        return {col: np.nan for col in factor_returns.columns}
    y = excess_returns(joined["_strat"], cash_returns).to_numpy(dtype=float)
    x_cols = list(factor_returns.columns)
    x_mat = np.column_stack(
        [excess_returns(joined[col], cash_returns).to_numpy(dtype=float) for col in x_cols]
    )
    if np.allclose(np.std(y), 0.0):
        return {col: 0.0 for col in x_cols}
    design = np.column_stack([np.ones(len(joined)), x_mat])
    coefs, *_ = np.linalg.lstsq(design, y, rcond=None)
    return {col: float(coefs[idx + 1]) for idx, col in enumerate(x_cols)}
