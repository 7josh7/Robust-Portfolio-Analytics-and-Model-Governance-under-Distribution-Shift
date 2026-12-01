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
    cash_excess_sharpe,
    cvar,
    downside_deviation,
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
        if cash_returns is None:
            r = daily_returns[name].dropna()
            values = r.to_numpy(dtype=float)
            if len(values) not in index_cache:
                index_cache[len(values)] = stationary_bootstrap_indices(len(values), avg_block, n_boot, rng)
            idx = index_cache[len(values)]
            samples = values[idx]
            sr_dist = _vectorized_sharpe(samples)
            point_sr = sharpe_ratio(r)
        else:
            joined = pd.concat(
                [
                    pd.to_numeric(daily_returns[name], errors="coerce").rename("r"),
                    pd.to_numeric(cash_returns, errors="coerce").rename("rf"),
                ],
                axis=1,
                join="inner",
            ).dropna()
            r = joined["r"]
            rf = joined["rf"]
            values = r.to_numpy(dtype=float)
            rf_values = rf.to_numpy(dtype=float)
            if len(values) not in index_cache:
                index_cache[len(values)] = stationary_bootstrap_indices(len(values), avg_block, n_boot, rng)
            idx = index_cache[len(values)]
            samples = values[idx]
            excess_samples = samples - rf_values[idx]
            sr_dist = _vectorized_cash_excess_sharpe(excess_samples)
            point_sr = cash_excess_sharpe(r, cash_returns=rf)
        ar_dist = _vectorized_ann_return(samples)
        dd_dist = _vectorized_max_drawdown(samples)
        valid_sr = sr_dist[np.isfinite(sr_dist)]
        rows.append(
            {
                "strategy": name,
                "sharpe": point_sr,
                "sharpe_lo": float(np.quantile(valid_sr, lo_q)) if valid_sr.size > 0 else np.nan,
                "sharpe_hi": float(np.quantile(valid_sr, hi_q)) if valid_sr.size > 0 else np.nan,
                "ann_return": annualized_return(r),
                "ann_return_lo": float(np.quantile(ar_dist, lo_q)),
                "ann_return_hi": float(np.quantile(ar_dist, hi_q)),
                "max_drawdown": max_drawdown(r),
                "max_drawdown_lo": float(np.quantile(dd_dist, lo_q)),
                "max_drawdown_hi": float(np.quantile(dd_dist, hi_q)),
            }
        )
    return pd.DataFrame(rows).set_index("strategy")


# ---------------------------------------------------------------------------
# Probabilistic and deflated Sharpe ratio (Bailey & Lopez de Prado, 2012/2014)
# ---------------------------------------------------------------------------

def _excess_returns(returns: pd.Series, cash_returns: pd.Series | None = None) -> pd.Series:
    if cash_returns is None:
        return pd.to_numeric(returns, errors="coerce").dropna()
    joined = pd.concat(
        [
            pd.to_numeric(returns, errors="coerce").rename("r"),
            pd.to_numeric(cash_returns, errors="coerce").rename("rf"),
        ],
        axis=1,
        join="inner",
    ).dropna()
    return (joined["r"] - joined["rf"]).rename(returns.name)


def _vectorized_cash_excess_sharpe(excess_samples: np.ndarray, periods_per_year: int = 252) -> np.ndarray:
    mean = excess_samples.mean(axis=1)
    sd = excess_samples.std(axis=1, ddof=1)
    zero_rows = np.all(np.abs(excess_samples) <= 1e-15, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(sd > 1e-15, (mean / sd) * np.sqrt(periods_per_year), np.nan)
    return np.where(zero_rows, 0.0, out)


def _sharpe_daily(returns: pd.Series, cash_returns: pd.Series | None = None) -> float:
    r = _excess_returns(returns, cash_returns=cash_returns)
    if r.empty:
        return np.nan
    values = r.to_numpy(dtype=float)
    if np.allclose(values, 0.0, atol=1e-15):
        return 0.0
    if len(values) < 2:
        return np.nan
    sd = float(np.std(values, ddof=1))
    return float(np.mean(values) / sd) if sd > 1e-15 else np.nan


def probabilistic_sharpe_ratio(
    returns: pd.Series,
    sr_benchmark_daily: float = 0.0,
    cash_returns: pd.Series | None = None,
) -> float:
    """P[true SR > benchmark], adjusting for skewness and kurtosis (non-annualized SR)."""

    r = _excess_returns(returns, cash_returns=cash_returns)
    n = len(r)
    if n < 2 or float(r.std(ddof=1)) <= 1e-15:
        return np.nan
    sr = _sharpe_daily(r)
    skew = float(sstats.skew(r))
    kurt = float(sstats.kurtosis(r, fisher=False))
    denom_sq = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    if not np.isfinite(denom_sq) or denom_sq <= 0:
        return np.nan
    denom = float(np.sqrt(denom_sq))
    z = (sr - sr_benchmark_daily) * np.sqrt(n - 1) / denom
    return float(sstats.norm.cdf(z))


def expected_max_sharpe(n_trials: int, sr_variance_daily: float) -> float:
    """E[max SR] across n_trials of zero-true-SR strategies (daily units)."""

    if n_trials <= 1 or sr_variance_daily <= 0:
        return 0.0
    z1 = sstats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = sstats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(sr_variance_daily) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe_ratio(
    returns: pd.Series,
    candidate_daily_sharpes: pd.Series,
    n_trials: int | None = None,
    cash_returns: pd.Series | None = None,
) -> dict[str, float]:
    """DSR: PSR against the expected max Sharpe from the pool of trials."""

    valid = candidate_daily_sharpes.dropna()
    trials = int(n_trials) if n_trials is not None else len(valid)
    sr_var = float(np.var(valid, ddof=1)) if len(valid) > 1 else 0.0
    sr0 = expected_max_sharpe(trials, sr_var)
    return {
        "n_trials": trials,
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

    if cash_returns is None:
        joined = pd.concat([returns_a, returns_b], axis=1, join="inner").dropna()
        ra, rb = joined.iloc[:, 0], joined.iloc[:, 1]
    else:
        joined = pd.concat(
            [returns_a, returns_b, pd.to_numeric(cash_returns, errors="coerce")],
            axis=1,
            join="inner",
        ).dropna()
        rf = joined.iloc[:, 2]
        ra = joined.iloc[:, 0] - rf
        rb = joined.iloc[:, 1] - rf
    n = len(joined)
    if n < 2:
        return {"sr_diff_annualized": np.nan, "z_stat": np.nan, "p_value": np.nan}
    sra, srb = _sharpe_daily(ra), _sharpe_daily(rb)
    if float(ra.std(ddof=1)) <= 1e-15 or float(rb.std(ddof=1)) <= 1e-15:
        rho = np.nan
    else:
        rho = float(ra.corr(rb))
    if not np.isfinite(sra) or not np.isfinite(srb) or not np.isfinite(rho):
        return {
            "sr_diff_annualized": float((sra - srb) * np.sqrt(252)) if np.isfinite(sra) and np.isfinite(srb) else np.nan,
            "z_stat": np.nan,
            "p_value": np.nan,
        }
    theta = (1.0 / n) * (
        2.0 * (1.0 - rho)
        + 0.5 * (sra**2 + srb**2)
        - sra * srb * (rho**2)
    )
    if not np.isfinite(theta) or theta <= 0:
        return {"sr_diff_annualized": float((sra - srb) * np.sqrt(252)), "z_stat": np.nan, "p_value": np.nan}
    z = (sra - srb) / np.sqrt(theta)
    return {
        "sr_diff_annualized": float((sra - srb) * np.sqrt(252)),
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
    """Two-sided block-bootstrap p-value for H0: SR_a == SR_b.

    Resamples the two excess-return series jointly (same time indices) so
    cross-correlation is preserved, then compares the observed Sharpe difference
    against the recentered bootstrap distribution.
    """

    if cash_returns is None:
        joined = pd.concat([returns_a, returns_b], axis=1, join="inner").dropna()
        va, vb = joined.iloc[:, 0].to_numpy(dtype=float), joined.iloc[:, 1].to_numpy(dtype=float)
    else:
        joined = pd.concat(
            [returns_a, returns_b, pd.to_numeric(cash_returns, errors="coerce")],
            axis=1,
            join="inner",
        ).dropna()
        vrf = joined.iloc[:, 2].to_numpy(dtype=float)
        va = joined.iloc[:, 0].to_numpy(dtype=float) - vrf
        vb = joined.iloc[:, 1].to_numpy(dtype=float) - vrf
    n = len(joined)
    if n < 2:
        return {
            "sr_diff_annualized": np.nan,
            "boot_se_annualized": np.nan,
            "p_value": np.nan,
            "ci_lo_annualized": np.nan,
            "ci_hi_annualized": np.nan,
        }
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(n, avg_block, n_boot, rng)

    def _sr(x: np.ndarray) -> float:
        if np.allclose(x, 0.0, atol=1e-15):
            return 0.0
        sd = x.std(ddof=1)
        return float(x.mean() / sd) if sd > 1e-15 else np.nan

    def _sr_rows(matrix: np.ndarray) -> np.ndarray:
        zero_rows = np.all(np.abs(matrix) <= 1e-15, axis=1)
        sd = matrix.std(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(sd > 1e-15, matrix.mean(axis=1) / sd, np.nan)
        return np.where(zero_rows, 0.0, out)

    observed = _sr(va) - _sr(vb)
    boot = _sr_rows(va[idx]) - _sr_rows(vb[idx])
    boot = boot[np.isfinite(boot)]
    if boot.size == 0 or not np.isfinite(observed):
        return {
            "sr_diff_annualized": float(observed * np.sqrt(252)) if np.isfinite(observed) else np.nan,
            "boot_se_annualized": np.nan,
            "p_value": np.nan,
            "ci_lo_annualized": np.nan,
            "ci_hi_annualized": np.nan,
        }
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


def paired_bootstrap_metrics_test(
    daily_returns: pd.DataFrame,
    candidates: list[str],
    benchmarks: list[str],
    cash_returns: pd.Series | None = None,
    n_boot: int = 2000,
    avg_block: float = 21.0,
    seed: int = 7,
    ci: float = 0.95,
) -> pd.DataFrame:
    """Paired stationary block bootstrap CIs & two-sided p-values on matched dates.

    Computes candidate-minus-benchmark differences for net CAGR, max drawdown,
    and cash-excess Sharpe ratio using identical time-index resamples so cross-
    sectional and serial dependence are preserved.
    """

    lo_q, hi_q = (1.0 - ci) / 2.0, 1.0 - (1.0 - ci) / 2.0

    def _summarize_diff(observed: float, boot_diffs: np.ndarray) -> tuple[float, float, float]:
        valid = boot_diffs[np.isfinite(boot_diffs)]
        if valid.size == 0 or not np.isfinite(observed):
            return np.nan, np.nan, np.nan
        centered = valid - valid.mean()
        p_val = float((np.abs(centered) >= abs(observed)).mean())
        return float(np.quantile(valid, lo_q)), float(np.quantile(valid, hi_q)), p_val

    rows = []
    for cand in candidates:
        for bench in benchmarks:
            if cash_returns is None:
                joined = pd.concat(
                    [
                        pd.to_numeric(daily_returns[cand], errors="coerce").rename("cand"),
                        pd.to_numeric(daily_returns[bench], errors="coerce").rename("bench"),
                    ],
                    axis=1,
                    join="inner",
                ).dropna()
                rf_series: pd.Series | None = None
                vrf = np.zeros(len(joined), dtype=float)
            else:
                joined = pd.concat(
                    [
                        pd.to_numeric(daily_returns[cand], errors="coerce").rename("cand"),
                        pd.to_numeric(daily_returns[bench], errors="coerce").rename("bench"),
                        pd.to_numeric(cash_returns, errors="coerce").rename("rf"),
                    ],
                    axis=1,
                    join="inner",
                ).dropna()
                rf_series = joined["rf"]
                vrf = rf_series.to_numpy(dtype=float)

            n = len(joined)
            if n < 2:
                rows.append(
                    {
                        "candidate": cand,
                        "benchmark": bench,
                        "matched_days": n,
                        "cagr_diff": np.nan,
                        "cagr_diff_ci_lo": np.nan,
                        "cagr_diff_ci_hi": np.nan,
                        "cagr_diff_p_value": np.nan,
                        "mdd_diff": np.nan,
                        "mdd_diff_ci_lo": np.nan,
                        "mdd_diff_ci_hi": np.nan,
                        "mdd_diff_p_value": np.nan,
                        "sharpe_diff": np.nan,
                        "sharpe_diff_ci_lo": np.nan,
                        "sharpe_diff_ci_hi": np.nan,
                        "sharpe_diff_p_value": np.nan,
                    }
                )
                continue

            ra = joined["cand"]
            rb = joined["bench"]
            va = ra.to_numpy(dtype=float)
            vb = rb.to_numpy(dtype=float)
            da = va - vrf
            db = vb - vrf

            rng = np.random.default_rng(seed)
            idx = stationary_bootstrap_indices(n, avg_block, n_boot, rng)

            cagr_obs = annualized_return(ra) - annualized_return(rb)
            cagr_boot = _vectorized_ann_return(va[idx]) - _vectorized_ann_return(vb[idx])
            cagr_lo, cagr_hi, cagr_p = _summarize_diff(cagr_obs, cagr_boot)

            mdd_obs = max_drawdown(ra) - max_drawdown(rb)
            mdd_boot = _vectorized_max_drawdown(va[idx]) - _vectorized_max_drawdown(vb[idx])
            mdd_lo, mdd_hi, mdd_p = _summarize_diff(mdd_obs, mdd_boot)

            sr_obs = cash_excess_sharpe(ra, cash_returns=rf_series) - cash_excess_sharpe(rb, cash_returns=rf_series)
            sr_boot = _vectorized_cash_excess_sharpe(da[idx]) - _vectorized_cash_excess_sharpe(db[idx])
            sr_lo, sr_hi, sr_p = _summarize_diff(sr_obs, sr_boot)

            rows.append(
                {
                    "candidate": cand,
                    "benchmark": bench,
                    "matched_days": n,
                    "cagr_diff": float(cagr_obs),
                    "cagr_diff_ci_lo": cagr_lo,
                    "cagr_diff_ci_hi": cagr_hi,
                    "cagr_diff_p_value": cagr_p,
                    "mdd_diff": float(mdd_obs),
                    "mdd_diff_ci_lo": mdd_lo,
                    "mdd_diff_ci_hi": mdd_hi,
                    "mdd_diff_p_value": mdd_p,
                    "sharpe_diff": float(sr_obs),
                    "sharpe_diff_ci_lo": sr_lo,
                    "sharpe_diff_ci_hi": sr_hi,
                    "sharpe_diff_p_value": sr_p,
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
    """OLS of (excess) strategy on (excess) benchmark with HAC (Newey-West) errors; alpha annualized."""

    import statsmodels.api as sm

    if cash_returns is None:
        joined = pd.concat([strategy_returns, benchmark_returns], axis=1, join="inner").dropna()
        y = joined.iloc[:, 0].to_numpy(dtype=float)
        x = sm.add_constant(joined.iloc[:, 1].to_numpy(dtype=float))
    else:
        joined = pd.concat(
            [strategy_returns, benchmark_returns, pd.to_numeric(cash_returns, errors="coerce")],
            axis=1,
            join="inner",
        ).dropna()
        rf = joined.iloc[:, 2].to_numpy(dtype=float)
        y = joined.iloc[:, 0].to_numpy(dtype=float) - rf
        x = sm.add_constant(joined.iloc[:, 1].to_numpy(dtype=float) - rf)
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
            daily_returns[cand],
            daily_returns[benchmark],
            lags=lags,
            cash_returns=cash_returns,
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
            sr = (
                cash_excess_sharpe(r, cash_returns=cash_returns)
                if cash_returns is not None
                else sharpe_ratio(r)
            )
            rows.append(
                {
                    "strategy": strategy,
                    "regime": regime_name,
                    "days": len(r),
                    "ann_return": annualized_return(r),
                    "ann_vol": annualized_volatility(r),
                    "sharpe": sr,
                    "max_drawdown": max_drawdown(r),
                    "cvar_5pct": cvar(r),
                }
            )
    return pd.DataFrame(rows)


def window_performance_table(
    daily_returns: pd.DataFrame,
    windows: dict[str, tuple[str, str]],
    cash_returns: pd.Series | None = None,
) -> pd.DataFrame:
    rows = []
    for label, (start, end) in windows.items():
        segment = daily_returns.loc[start:end]
        rf_segment = cash_returns.loc[start:end] if cash_returns is not None else None
        for strategy in segment.columns:
            r = segment[strategy].dropna()
            if r.empty:
                continue
            sr = (
                cash_excess_sharpe(r, cash_returns=rf_segment)
                if rf_segment is not None
                else sharpe_ratio(r)
            )
            rows.append(
                {
                    "window": label,
                    "strategy": strategy,
                    "days": len(r),
                    "cum_return": float((1 + r).prod() - 1),
                    "ann_vol": annualized_volatility(r),
                    "sharpe": sr,
                    "max_drawdown": max_drawdown(r),
                }
            )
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
    the first day of each holding window (``first_return_date`` when present,
    falling back to the rebalance index date for legacy artifacts).
    """

    net = gross_daily_returns.copy()
    if net.empty:
        return net
    net_dates = pd.DatetimeIndex(pd.to_datetime(net.index))
    has_first_return_col = "first_return_date" in rebalance_results.columns

    for strategy in net.columns:
        col_pos = net.columns.get_loc(strategy)
        strat_rb = rebalance_results[rebalance_results["strategy"] == strategy]
        for date, row in strat_rb.iterrows():
            cost = float(row["turnover"]) * float(cost_bps) / 10_000.0
            use_first_return = has_first_return_col and pd.notna(row["first_return_date"])
            cost_date = pd.Timestamp(row["first_return_date"] if use_first_return else date)
            if use_first_return:
                matches = np.where(net_dates == cost_date)[0]
                if matches.size > 0:
                    net.iloc[int(matches[0]), col_pos] -= cost
            else:
                if net_dates[0] <= cost_date <= net_dates[-1]:
                    loc = int(net_dates.searchsorted(cost_date))
                    if loc < len(net_dates):
                        net.iloc[loc, col_pos] -= cost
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
            sr = (
                cash_excess_sharpe(r, cash_returns=cash_returns)
                if cash_returns is not None
                else sharpe_ratio(r)
            )
            rows.append(
                {
                    "cost_bps": bps,
                    "strategy": strategy,
                    "ann_return": annualized_return(r),
                    "sharpe": sr,
                }
            )
    return pd.DataFrame(rows)
