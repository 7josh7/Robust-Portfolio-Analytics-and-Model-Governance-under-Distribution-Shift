"""Execute the frozen Phase 3 2x2 ETF trend & robust allocation experiment.

Strictly follows the pre-registered protocol locked in
``docs/research/frozen_experiment_spec.md`` with zero unlogged tuning:
- Verifies SHA-256 checksums of ``data/frozen_2007_2025/`` against ``manifest.json``.
- Executes the 4 core 2x2 strategies + 4 external benchmarks under
  ``configs/frozen_2x2_2016_2025.yaml`` (development window: 2016-2025) and
  ``configs/frozen_2x2_2007_2015.yaml`` (out-of-regime stress check: canonical
  April 2007 cut ``2007-04-09`` fill / ``2007-04-10..2015-12-31`` OOS, full
  ``2007-01-08..2015-12-31`` OOS, and balanced 12-ETF ``2011-05-09..2015-12-31``).
- Exports reproducible net/gross return series, rebalance diagnostics, exposure
  summaries, rolling 3-year CAGR panels, complete 19-column ``trial_log.csv``
  (backfilling Phase 1 audited trials + Phase 3 runs), and ``run_metadata.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src import backtest, data, evaluation, strategies_2x2, trial_log  # noqa: E402
from src.config import BacktestConfig  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "frozen_2007_2025" / "manifest.json"
DEFAULT_CONFIG_2016_2025 = PROJECT_ROOT / "configs" / "frozen_2x2_2016_2025.yaml"
DEFAULT_CONFIG_2007_2015 = PROJECT_ROOT / "configs" / "frozen_2x2_2007_2015.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "phase3_2x2"
DEFAULT_PHASE1_DIR = PROJECT_ROOT / "results" / "phase1_audit"

# Canonical window cut dates from docs/research/frozen_experiment_spec.md Section 4.2
CANONICAL_2007_REBAL_START = "2007-04-09"
CANONICAL_2007_OOS_START = "2007-04-10"
BALANCED_2011_REBAL_START = "2011-05-06"
BALANCED_2011_OOS_START = "2011-05-09"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_frozen_manifest(manifest_path: str | Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Verify SHA-256 checksums of all frozen dataset parquet files against manifest.json."""

    mpath = Path(manifest_path)
    if not mpath.exists():
        raise FileNotFoundError(f"Frozen dataset manifest not found: {mpath}")

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    if not files:
        raise ValueError(f"Manifest {mpath} contains no 'files' checksum entries.")

    root = mpath.resolve().parents[2]  # repo root above data/frozen_2007_2025/manifest.json
    for fname, meta in files.items():
        rel_path = meta.get("relative_path")
        target = root / rel_path if rel_path else mpath.parent / fname
        if not target.exists():
            raise FileNotFoundError(f"Frozen dataset file missing: {target}")
        expected_sha = str(meta["sha256"])
        actual_sha = sha256_file(target)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {target}: expected {expected_sha}, got {actual_sha}"
            )
    return manifest


def load_window_market_data(cfg: BacktestConfig, repo_root: Path = PROJECT_ROOT) -> tuple[pd.DataFrame, pd.Series]:
    """Load frozen ETF simple returns (DEFAULT_UNIVERSE) and dated T-bill daily cash returns."""

    prices_path = Path(cfg.raw_data_path)
    if not prices_path.is_absolute():
        prices_path = repo_root / prices_path
    tbill_path = Path(cfg.cash_data_path) if cfg.cash_data_path else None
    if tbill_path is None:
        raise ValueError("Frozen config must specify cash_data_path.")
    if not tbill_path.is_absolute():
        tbill_path = repo_root / tbill_path

    prices = pd.read_parquet(prices_path)
    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()
    prices = prices.loc[cfg.start_date : cfg.end_date, data.DEFAULT_UNIVERSE]
    simple_returns = data.compute_returns(prices).simple_returns

    tbill = pd.read_parquet(tbill_path)
    tbill.index = pd.to_datetime(tbill.index)
    tbill = tbill.sort_index()
    if "cash_return" not in tbill.columns:
        raise ValueError(f"Expected 'cash_return' column in {tbill_path}")
    cash_returns = pd.to_numeric(tbill["cash_return"], errors="coerce").reindex(simple_returns.index)
    if cash_returns.isna().any():
        raise ValueError("Frozen T-bill cash_return series contains NaNs on ETF trading dates.")
    return simple_returns, cash_returns.rename("cash_return")


def compute_rolling_3y_cagr(
    daily_returns: pd.DataFrame,
    window_days: int = 756,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Compute exact rolling 3-year (756 trading days) geometric annualized net CAGR."""

    out: dict[str, pd.Series] = {}
    exponent = float(periods_per_year) / float(window_days)
    for col in daily_returns.columns:
        r = pd.to_numeric(daily_returns[col], errors="coerce").fillna(0.0)
        n = len(r)
        values = np.full(n, np.nan, dtype=float)
        if n >= window_days:
            wealth = np.cumprod(1.0 + r.to_numpy(dtype=float))
            prev_wealth = np.empty(n - window_days + 1, dtype=float)
            prev_wealth[0] = 1.0
            if n > window_days:
                prev_wealth[1:] = wealth[: n - window_days]
            ratios = wealth[window_days - 1 :] / prev_wealth
            values[window_days - 1 :] = np.power(np.clip(ratios, 1e-12, None), exponent) - 1.0
        out[col] = pd.Series(values, index=daily_returns.index, name=col, dtype=float)
    return pd.DataFrame(out, index=daily_returns.index)


def compute_cvar_horizon(
    returns: pd.Series,
    horizon_days: int = 21,
    alpha: float = 0.05,
    overlapping: bool = True,
) -> float:
    """Compute multi-day (default 21 trading days = 1 month) 95% Expected Shortfall (CVaR)."""

    r = pd.to_numeric(returns, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(r)
    if n < horizon_days:
        return float("nan")
    if horizon_days == 1:
        return backtest.cvar(pd.Series(r), alpha=alpha)

    wealth = np.cumprod(1.0 + r)
    if overlapping:
        prev = np.empty(n - horizon_days + 1, dtype=float)
        prev[0] = 1.0
        if n > horizon_days:
            prev[1:] = wealth[: n - horizon_days]
        horizon_ret = wealth[horizon_days - 1 :] / prev - 1.0
    else:
        n_blocks = n // horizon_days
        if n_blocks == 0:
            return float("nan")
        trimmed = r[: n_blocks * horizon_days].reshape(n_blocks, horizon_days)
        horizon_ret = np.prod(1.0 + trimmed, axis=1) - 1.0
    return backtest.cvar(pd.Series(horizon_ret), alpha=alpha)


def compute_factor_attribution(
    strategy_returns: pd.Series,
    spy_returns: pd.Series,
    ief_returns: pd.Series,
    cash_returns: pd.Series,
    nw_lags: int = 5,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Excess-return multivariate OLS on SPY & IEF with Newey-West HAC errors, plus univariate betas."""

    joined = pd.concat(
        [
            pd.to_numeric(strategy_returns, errors="coerce").rename("p"),
            pd.to_numeric(spy_returns, errors="coerce").rename("spy"),
            pd.to_numeric(ief_returns, errors="coerce").rename("ief"),
            pd.to_numeric(cash_returns, errors="coerce").rename("rf"),
        ],
        axis=1,
        join="inner",
    ).dropna()

    if len(joined) < max(10, nw_lags + 3):
        return {
            "spy_beta": float("nan"),
            "ief_beta": float("nan"),
            "spy_beta_univariate": float("nan"),
            "ief_beta_univariate": float("nan"),
            "factor_r_squared": float("nan"),
            "nw_alpha_annualized": float("nan"),
            "nw_alpha_t_stat": float("nan"),
            "nw_alpha_p_value": float("nan"),
        }

    yp = (joined["p"] - joined["rf"]).to_numpy(dtype=float)
    x_spy = (joined["spy"] - joined["rf"]).to_numpy(dtype=float)
    x_ief = (joined["ief"] - joined["rf"]).to_numpy(dtype=float)

    if np.allclose(yp, 0.0, atol=1e-15):
        return {
            "spy_beta": 0.0,
            "ief_beta": 0.0,
            "spy_beta_univariate": 0.0,
            "ief_beta_univariate": 0.0,
            "factor_r_squared": 0.0,
            "nw_alpha_annualized": 0.0,
            "nw_alpha_t_stat": 0.0,
            "nw_alpha_p_value": 1.0,
        }

    X_multi = sm.add_constant(np.column_stack([x_spy, x_ief]))
    multi_model = sm.OLS(yp, X_multi).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})

    var_spy = float(np.var(x_spy, ddof=1))
    var_ief = float(np.var(x_ief, ddof=1))
    uni_spy = float(np.cov(yp, x_spy, ddof=1)[0, 1] / var_spy) if var_spy > 1e-15 else float("nan")
    uni_ief = float(np.cov(yp, x_ief, ddof=1)[0, 1] / var_ief) if var_ief > 1e-15 else float("nan")

    return {
        "spy_beta": float(multi_model.params[1]),
        "ief_beta": float(multi_model.params[2]),
        "spy_beta_univariate": uni_spy,
        "ief_beta_univariate": uni_ief,
        "factor_r_squared": float(multi_model.rsquared),
        "nw_alpha_annualized": float(multi_model.params[0] * periods_per_year),
        "nw_alpha_t_stat": float(multi_model.tvalues[0]),
        "nw_alpha_p_value": float(multi_model.pvalues[0]),
    }


def enrich_rebalance_results(
    rebalance_results: pd.DataFrame,
    weights_history: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Attach max_single_asset_weight, risky_weight_sum, sleeve weights, and incl-cash HHI to rebalance rows."""

    enriched = rebalance_results.copy()
    max_w_vals: list[float] = []
    risky_sum_vals: list[float] = []
    eq_vals: list[float] = []
    dur_vals: list[float] = []
    cred_vals: list[float] = []
    real_vals: list[float] = []
    fi_vals: list[float] = []
    hhi_cash_vals: list[float] = []

    for dt, row in enriched.iterrows():
        strat = str(row["strategy"])
        w_df = weights_history.get(strat)
        if w_df is None or dt not in w_df.index:
            max_w_vals.append(float("nan"))
            risky_sum_vals.append(float("nan"))
            eq_vals.append(float("nan"))
            dur_vals.append(float("nan"))
            cred_vals.append(float("nan"))
            real_vals.append(float("nan"))
            fi_vals.append(float("nan"))
            hhi_cash_vals.append(float("nan"))
            continue
        w = w_df.loc[dt]
        if isinstance(w, pd.DataFrame):
            w = w.iloc[0]
        cash_w = float(row.get("cash_weight", max(0.0, 1.0 - float(w.sum()))))
        max_w_vals.append(float(w.max()))
        risky_sum_vals.append(float(w.sum()))
        eq_vals.append(float(w.reindex(strategies_2x2.EQUITY_TICKERS).fillna(0.0).sum()))
        dur_vals.append(float(w.reindex(strategies_2x2.DURATION_TICKERS).fillna(0.0).sum()))
        cred_vals.append(float(w.reindex(strategies_2x2.CREDIT_TICKERS).fillna(0.0).sum()))
        real_vals.append(float(w.reindex(strategies_2x2.REAL_ASSETS_TICKERS).fillna(0.0).sum()))
        fi_vals.append(float(w.reindex(strategies_2x2.FIXED_INCOME_TICKERS).fillna(0.0).sum()))
        hhi_cash_vals.append(float((w ** 2).sum() + cash_w ** 2))

    enriched["max_single_asset_weight"] = max_w_vals
    enriched["risky_weight_sum"] = risky_sum_vals
    enriched["equity_weight"] = eq_vals
    enriched["duration_weight"] = dur_vals
    enriched["credit_weight"] = cred_vals
    enriched["real_assets_weight"] = real_vals
    enriched["fixed_income_weight"] = fi_vals
    enriched["concentration_incl_cash"] = hhi_cash_vals
    return enriched


def slice_window_artifacts(
    artifacts: dict[str, Any],
    rebal_start_date: str | pd.Timestamp | None,
    oos_start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Slice backtest outputs cleanly so rebalance execution dates align 1-to-1 with OOS return dates."""

    daily_net = artifacts["daily_returns"].copy()
    daily_gross = artifacts["gross_daily_returns"].copy()
    rebal = artifacts["rebalance_results"].copy()
    weights_hist = {k: v.copy() for k, v in artifacts["weights_history"].items()}
    daily_weights_hist = {k: v.copy() for k, v in artifacts["daily_weights_history"].items()}

    if oos_start_date is not None:
        oos_ts = pd.Timestamp(oos_start_date)
        daily_net = daily_net.loc[daily_net.index >= oos_ts]
        daily_gross = daily_gross.loc[daily_gross.index >= oos_ts]
        daily_weights_hist = {k: v.loc[v.index >= oos_ts] for k, v in daily_weights_hist.items()}
    if rebal_start_date is not None:
        rb_ts = pd.Timestamp(rebal_start_date)
        rebal = rebal.loc[rebal.index >= rb_ts]
        weights_hist = {k: v.loc[v.index >= rb_ts] for k, v in weights_hist.items()}
    if end_date is not None:
        end_ts = pd.Timestamp(end_date)
        daily_net = daily_net.loc[daily_net.index <= end_ts]
        daily_gross = daily_gross.loc[daily_gross.index <= end_ts]
        rebal = rebal.loc[rebal.index <= end_ts]
        weights_hist = {k: v.loc[v.index <= end_ts] for k, v in weights_hist.items()}
        daily_weights_hist = {k: v.loc[v.index <= end_ts] for k, v in daily_weights_hist.items()}

    return {
        "daily_returns": daily_net,
        "gross_daily_returns": daily_gross,
        "rebalance_results": rebal,
        "weights_history": weights_hist,
        "daily_weights_history": daily_weights_hist,
    }


def build_window_summary_and_exposures(
    window_artifacts: dict[str, Any],
    asset_returns: pd.DataFrame,
    cash_returns: pd.Series,
    strategy_order: tuple[str, ...] = strategies_2x2.ALL_STRATEGIES,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute comprehensive summary table, exposure/attribution table, and rolling 3y CAGR DataFrame."""

    daily_net: pd.DataFrame = window_artifacts["daily_returns"]
    daily_gross: pd.DataFrame = window_artifacts["gross_daily_returns"]
    rebal: pd.DataFrame = window_artifacts["rebalance_results"]
    weights_hist: dict[str, pd.DataFrame] = window_artifacts["weights_history"]

    rolling_3y = compute_rolling_3y_cagr(daily_net, window_days=756, periods_per_year=252)
    ordered_names = [s for s in strategy_order if s in daily_net.columns]
    for extra in daily_net.columns:
        if extra not in ordered_names:
            ordered_names.append(extra)

    spy_ret = asset_returns["SPY"].reindex(daily_net.index)
    ief_ret = asset_returns["IEF"].reindex(daily_net.index)
    rf_window = cash_returns.reindex(daily_net.index)

    summary_rows: list[dict[str, Any]] = []
    exposure_rows: list[dict[str, Any]] = []

    for strat in ordered_names:
        r_net = daily_net[strat].dropna()
        r_gross = daily_gross[strat].dropna() if strat in daily_gross.columns else pd.Series(dtype=float)
        strat_rb = rebal[rebal["strategy"] == strat]
        w_df = weights_hist.get(strat, pd.DataFrame())

        net_cagr = backtest.annualized_return(r_net)
        gross_cagr = backtest.annualized_return(r_gross) if not r_gross.empty else float("nan")
        cost_drag = gross_cagr - net_cagr if pd.notna(gross_cagr) else float("nan")
        ann_vol = backtest.annualized_volatility(r_net)
        ce_sr = backtest.cash_excess_sharpe(r_net, cash_returns=rf_window)
        daily_sr = evaluation._sharpe_daily(r_net, cash_returns=rf_window)
        dd_info = backtest.max_drawdown_recovery_info(r_net)
        mdd = float(dd_info["max_drawdown"])
        calmar = net_cagr / abs(mdd) if pd.notna(mdd) and abs(mdd) > 1e-12 else float("nan")
        down_dev = backtest.downside_deviation(r_net)

        cvar_1d = backtest.cvar(r_net, alpha=0.05)
        cvar_21d = compute_cvar_horizon(r_net, horizon_days=21, alpha=0.05, overlapping=True)
        cvar_21d_nonoverlap = compute_cvar_horizon(r_net, horizon_days=21, alpha=0.05, overlapping=False)

        avg_hhi = float(strat_rb["concentration"].mean()) if not strat_rb.empty else float("nan")
        max_hhi = float(strat_rb["concentration"].max()) if not strat_rb.empty else float("nan")
        avg_hhi_cash = (
            float(strat_rb["concentration_incl_cash"].mean())
            if "concentration_incl_cash" in strat_rb.columns and not strat_rb.empty
            else float("nan")
        )
        avg_top3 = float(strat_rb["top_3_weight_share"].mean()) if not strat_rb.empty else float("nan")
        max_top3 = float(strat_rb["top_3_weight_share"].max()) if not strat_rb.empty else float("nan")
        max_single = float(w_df.max().max()) if not w_df.empty else float("nan")

        cash_series = strat_rb["cash_weight"] if "cash_weight" in strat_rb.columns else pd.Series(dtype=float)
        avg_cash = float(cash_series.mean()) if not cash_series.empty else float("nan")
        med_cash = float(cash_series.median()) if not cash_series.empty else float("nan")
        max_cash = float(cash_series.max()) if not cash_series.empty else float("nan")

        if not w_df.empty:
            eq_w = w_df.reindex(columns=strategies_2x2.EQUITY_TICKERS).fillna(0.0).sum(axis=1)
            dur_w = w_df.reindex(columns=strategies_2x2.DURATION_TICKERS).fillna(0.0).sum(axis=1)
            cred_w = w_df.reindex(columns=strategies_2x2.CREDIT_TICKERS).fillna(0.0).sum(axis=1)
            real_w = w_df.reindex(columns=strategies_2x2.REAL_ASSETS_TICKERS).fillna(0.0).sum(axis=1)
            fi_w = w_df.reindex(columns=strategies_2x2.FIXED_INCOME_TICKERS).fillna(0.0).sum(axis=1)
            avg_eq = float(eq_w.mean())
            avg_dur = float(dur_w.mean())
            avg_cred = float(cred_w.mean())
            avg_real = float(real_w.mean())
            avg_fi = float(fi_w.mean())
            per_ticker_avg = {f"avg_w_{t}": float(w_df[t].mean()) if t in w_df.columns else 0.0 for t in data.DEFAULT_UNIVERSE}
        else:
            avg_eq = avg_dur = avg_cred = avg_real = avg_fi = float("nan")
            per_ticker_avg = {f"avg_w_{t}": float("nan") for t in data.DEFAULT_UNIVERSE}

        attr = compute_factor_attribution(r_net, spy_ret, ief_ret, rf_window, nw_lags=5)

        avg_turn = float(strat_rb["turnover"].mean()) if not strat_rb.empty else float("nan")
        ann_turn = avg_turn * 12.0 if pd.notna(avg_turn) else float("nan")
        skip_frac = float(strat_rb["trade_skipped"].fillna(False).mean()) if "trade_skipped" in strat_rb.columns and not strat_rb.empty else float("nan")

        r3y_s = rolling_3y[strat].dropna()
        if not r3y_s.empty:
            r3y_min = float(r3y_s.min())
            r3y_p25 = float(r3y_s.quantile(0.25))
            r3y_med = float(r3y_s.median())
            r3y_p75 = float(r3y_s.quantile(0.75))
            r3y_max = float(r3y_s.max())
            r3y_ge10 = float((r3y_s >= 0.10).mean())
        else:
            r3y_min = r3y_p25 = r3y_med = r3y_p75 = r3y_max = r3y_ge10 = float("nan")

        category = strategies_2x2.STRATEGY_CATEGORIES.get(strat, "diagnostic")
        summary_rows.append(
            {
                "strategy": strat,
                "category": category,
                "oos_days": int(len(r_net)),
                "rebalance_count": int(len(strat_rb)),
                "net_cagr": net_cagr,
                "annualized_return": net_cagr,
                "gross_annualized_return": gross_cagr,
                "annualized_return_cost_drag": cost_drag,
                "annualized_cost_drag_bps": cost_drag * 10_000.0 if pd.notna(cost_drag) else float("nan"),
                "annualized_volatility": ann_vol,
                "cash_excess_sharpe": ce_sr,
                "daily_sharpe_excess": daily_sr,
                "max_drawdown": mdd,
                "max_drawdown_peak_date": str(pd.Timestamp(dd_info["peak_date"]).date()) if pd.notna(dd_info["peak_date"]) else "",
                "max_drawdown_trough_date": str(pd.Timestamp(dd_info["trough_date"]).date()) if pd.notna(dd_info["trough_date"]) else "",
                "max_drawdown_recovery_date": str(pd.Timestamp(dd_info["recovery_date"]).date()) if pd.notna(dd_info["recovery_date"]) else "",
                "max_drawdown_peak_to_trough_days": dd_info["peak_to_trough_days"],
                "max_drawdown_recovery_days": dd_info["recovery_days"],
                "max_drawdown_peak_to_recovery_days": dd_info["peak_to_recovery_days"],
                "max_drawdown_recovered": bool(dd_info["recovered"]),
                "calmar_ratio": calmar,
                "downside_deviation": down_dev,
                "cvar_5pct_daily": cvar_1d,
                "cvar_5pct_21d": cvar_21d,
                "cvar_5pct_21d_nonoverlap": cvar_21d_nonoverlap,
                "average_concentration": avg_hhi,
                "max_concentration": max_hhi,
                "average_concentration_incl_cash": avg_hhi_cash,
                "average_top_3_weight_share": avg_top3,
                "max_top_3_weight_share": max_top3,
                "max_single_asset_weight": max_single,
                "average_cash_weight": avg_cash,
                "median_cash_weight": med_cash,
                "max_cash_weight": max_cash,
                "avg_equity_exposure": avg_eq,
                "avg_duration_exposure": avg_dur,
                "avg_credit_exposure": avg_cred,
                "avg_real_assets_exposure": avg_real,
                "avg_fixed_income_exposure": avg_fi,
                "spy_beta": attr["spy_beta"],
                "ief_beta": attr["ief_beta"],
                "spy_beta_univariate": attr["spy_beta_univariate"],
                "ief_beta_univariate": attr["ief_beta_univariate"],
                "factor_r_squared": attr["factor_r_squared"],
                "nw_alpha_annualized": attr["nw_alpha_annualized"],
                "nw_alpha_t_stat": attr["nw_alpha_t_stat"],
                "nw_alpha_p_value": attr["nw_alpha_p_value"],
                "average_turnover": avg_turn,
                "annualized_turnover": ann_turn,
                "trade_skip_fraction": skip_frac,
                "rolling_3y_cagr_min": r3y_min,
                "rolling_3y_cagr_p25": r3y_p25,
                "rolling_3y_cagr_median": r3y_med,
                "rolling_3y_cagr_p75": r3y_p75,
                "rolling_3y_cagr_max": r3y_max,
                "rolling_3y_cagr_pct_ge_10pct": r3y_ge10,
            }
        )

        exposure_rows.append(
            {
                "strategy": strat,
                "category": category,
                "average_cash_weight": avg_cash,
                "median_cash_weight": med_cash,
                "max_cash_weight": max_cash,
                "avg_equity_exposure": avg_eq,
                "avg_duration_exposure": avg_dur,
                "avg_credit_exposure": avg_cred,
                "avg_real_assets_exposure": avg_real,
                "avg_fixed_income_exposure": avg_fi,
                "average_concentration": avg_hhi,
                "average_concentration_incl_cash": avg_hhi_cash,
                "average_top_3_weight_share": avg_top3,
                "max_single_asset_weight": max_single,
                "spy_beta": attr["spy_beta"],
                "ief_beta": attr["ief_beta"],
                "spy_beta_univariate": attr["spy_beta_univariate"],
                "ief_beta_univariate": attr["ief_beta_univariate"],
                "factor_r_squared": attr["factor_r_squared"],
                "nw_alpha_annualized": attr["nw_alpha_annualized"],
                "nw_alpha_t_stat": attr["nw_alpha_t_stat"],
                "nw_alpha_p_value": attr["nw_alpha_p_value"],
                **per_ticker_avg,
            }
        )

    summary_df = pd.DataFrame(summary_rows).set_index("strategy")
    exposure_df = pd.DataFrame(exposure_rows).set_index("strategy")
    return summary_df, exposure_df, rolling_3y


def run_truncation_invariance_check(
    simple_returns: pd.DataFrame,
    cash_returns: pd.Series,
    cfg: BacktestConfig,
    truncate_days: int = 60,
    slice_days: int = 1140,
) -> dict[str, Any]:
    """Verify Chan (2021) Example 3.6 truncation invariance on actual frozen ETF returns."""

    sub_returns = simple_returns.iloc[:slice_days]
    sub_cash = cash_returns.iloc[:slice_days]
    strategies = strategies_2x2.build_2x2_strategies(include_benchmarks=True)

    art_full = backtest.run_rolling_backtest(sub_returns, strategies, cfg, cash_returns=sub_cash)
    art_trunc = backtest.run_rolling_backtest(
        sub_returns.iloc[:-truncate_days],
        strategies,
        cfg,
        cash_returns=sub_cash.iloc[:-truncate_days],
    )

    common_dates = art_trunc["daily_returns"].index
    max_ret_diff = float(
        (art_full["daily_returns"].loc[common_dates] - art_trunc["daily_returns"].loc[common_dates])
        .abs()
        .max()
        .max()
    )
    max_weight_diff = 0.0
    for name in strategies_2x2.ALL_STRATEGIES:
        tw = art_trunc["weights_history"][name]
        fw = art_full["weights_history"][name].loc[tw.index]
        max_weight_diff = max(max_weight_diff, float((fw - tw).abs().max().max()))

    passed = max_ret_diff <= 1e-12 and max_weight_diff <= 1e-12
    if not passed:
        raise AssertionError(
            f"Chan Ex 3.6 truncation invariance failed: max_ret_diff={max_ret_diff}, max_weight_diff={max_weight_diff}"
        )
    return {
        "passed": passed,
        "slice_days": int(len(sub_returns)),
        "truncated_days": int(truncate_days),
        "matched_oos_days": int(len(common_dates)),
        "max_abs_daily_return_diff": max_ret_diff,
        "max_abs_weight_diff": max_weight_diff,
    }


def _build_window_trial_records(
    summary_df: pd.DataFrame,
    window_id: str,
    cfg: BacktestConfig,
    config_hash: str,
    timestamp_utc: str,
    parameter_notes: str = "base",
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, (strat, row) in enumerate(summary_df.iterrows(), start=1):
        records.append(
            trial_log.build_trial_record(
                trial_id=f"P3-{window_id}-{idx:04d}",
                timestamp_utc=timestamp_utc,
                ticket="#6",
                phase="phase3_2x2",
                window=window_id,
                strategy_id=str(strat),
                category=str(row["category"]),
                config_hash=config_hash,
                cost_bps=float(cfg.transaction_cost_bps),
                execution_lag_days=int(cfg.execution_lag_days),
                no_trade_band_l1=float(cfg.no_trade_band_l1),
                parameter_notes=parameter_notes,
                net_cagr=float(row["net_cagr"]),
                ann_vol=float(row["annualized_volatility"]),
                cash_excess_sharpe=float(row["cash_excess_sharpe"]),
                daily_sharpe_excess=float(row["daily_sharpe_excess"]),
                max_drawdown=float(row["max_drawdown"]),
                cvar_5pct=float(row["cvar_5pct_daily"]),
                avg_turnover=float(row["average_turnover"]),
            )
        )
    return records


def _format_summary_markdown(title: str, summary_df: pd.DataFrame) -> str:
    cols = [
        ("net_cagr", lambda v: f"{v*100:6.2f}%"),
        ("max_drawdown", lambda v: f"{v*100:6.2f}%"),
        ("annualized_volatility", lambda v: f"{v*100:6.2f}%"),
        ("cash_excess_sharpe", lambda v: f"{v:6.3f}"),
        ("cvar_5pct_daily", lambda v: f"{v*100:6.2f}%"),
        ("cvar_5pct_21d", lambda v: f"{v*100:6.2f}%"),
        ("average_cash_weight", lambda v: f"{v*100:5.1f}%"),
        ("average_turnover", lambda v: f"{v*100:5.1f}%"),
        ("max_single_asset_weight", lambda v: f"{v*100:5.1f}%"),
    ]
    header = "| Strategy | Net CAGR | Max DD | Ann Vol | Cash SR | 1d CVaR | 21d CVaR | Avg Cash | Avg Turn | Max Wt |"
    sep = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [f"\n### {title}", header, sep]
    for strat, row in summary_df.iterrows():
        cells = [fmt(float(row[col])) if pd.notna(row[col]) else "   nan" for col, fmt in cols]
        lines.append(f"| `{strat}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_frozen_experiment(
    config_dev_path: Path = DEFAULT_CONFIG_2016_2025,
    config_stress_path: Path = DEFAULT_CONFIG_2007_2015,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    phase1_dir: Path = DEFAULT_PHASE1_DIR,
) -> dict[str, Any]:
    """Execute the full frozen Phase 3 2x2 experiment across both windows and export all artifacts."""

    run_ts = trial_log.utc_now_iso()
    manifest = verify_frozen_manifest(manifest_path)

    cfg_dev = BacktestConfig.from_yaml(config_dev_path)
    cfg_stress = BacktestConfig.from_yaml(config_stress_path)
    hash_dev = trial_log.compute_config_hash(cfg_dev)
    hash_stress = trial_log.compute_config_hash(cfg_stress)

    strategies = strategies_2x2.build_2x2_strategies(include_benchmarks=True)

    # 1. Development window: 2016-2025
    ret_dev, cash_dev = load_window_market_data(cfg_dev)
    art_dev = backtest.run_rolling_backtest(ret_dev, strategies, cfg_dev, cash_returns=cash_dev)
    art_dev["rebalance_results"] = enrich_rebalance_results(art_dev["rebalance_results"], art_dev["weights_history"])
    summary_dev, exposure_dev, rolling_3y_dev = build_window_summary_and_exposures(art_dev, ret_dev, cash_dev)

    # Chan (2021) Ex 3.6 truncation invariance check on frozen data
    trunc_check = run_truncation_invariance_check(ret_dev, cash_dev, cfg_dev, truncate_days=60, slice_days=1140)

    # 2. Historical out-of-regime stress check: 2007-2015
    ret_stress, cash_stress = load_window_market_data(cfg_stress)
    art_stress_full = backtest.run_rolling_backtest(ret_stress, strategies, cfg_stress, cash_returns=cash_stress)
    art_stress_full["rebalance_results"] = enrich_rebalance_results(
        art_stress_full["rebalance_results"], art_stress_full["weights_history"]
    )

    # 2a. Full Jan 2007 - Dec 2015 summary
    summary_stress_full, _, _ = build_window_summary_and_exposures(art_stress_full, ret_stress, cash_stress)

    # 2b. Canonical April 2007 cut (2007-04-09 fill / 2007-04-10..2015-12-31 OOS)
    art_stress_apr = slice_window_artifacts(
        art_stress_full,
        rebal_start_date=CANONICAL_2007_REBAL_START,
        oos_start_date=CANONICAL_2007_OOS_START,
    )
    summary_stress_apr, exposure_stress_apr, rolling_3y_stress_apr = build_window_summary_and_exposures(
        art_stress_apr, ret_stress, cash_stress
    )

    # 2c. Pre-registered balanced 12-ETF subwindow (2011-05-06 fill / 2011-05-09..2015-12-31 OOS)
    art_balanced_12 = slice_window_artifacts(
        art_stress_full,
        rebal_start_date=BALANCED_2011_REBAL_START,
        oos_start_date=BALANCED_2011_OOS_START,
    )
    summary_balanced_12, _, _ = build_window_summary_and_exposures(art_balanced_12, ret_stress, cash_stress)

    # Export all tracked artifacts
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary_dev.to_csv(out / "summary_2016_2025.csv")
    summary_stress_apr.to_csv(out / "summary_2007_2015.csv")
    summary_stress_full.to_csv(out / "summary_2007_2015_full.csv")
    summary_balanced_12.to_csv(out / "summary_2011_2015_balanced12.csv")

    art_dev["daily_returns"].to_csv(out / "daily_returns_net_2016_2025.csv")
    art_dev["gross_daily_returns"].to_csv(out / "daily_returns_gross_2016_2025.csv")
    art_dev["rebalance_results"].to_csv(out / "rebalance_results_2016_2025.csv")
    rolling_3y_dev.to_csv(out / "rolling_3y_cagr_2016_2025.csv")
    exposure_dev.to_csv(out / "exposure_summary_2016_2025.csv")

    art_stress_apr["daily_returns"].to_csv(out / "daily_returns_net_2007_2015.csv")
    art_stress_apr["gross_daily_returns"].to_csv(out / "daily_returns_gross_2007_2015.csv")
    art_stress_apr["rebalance_results"].to_csv(out / "rebalance_results_2007_2015.csv")
    rolling_3y_stress_apr.to_csv(out / "rolling_3y_cagr_2007_2015.csv")
    exposure_stress_apr.to_csv(out / "exposure_summary_2007_2015.csv")

    # Build complete trial_log.csv + trial_log.jsonl (Phase 1 audited backfill + Phase 3 runs)
    phase1_trials = trial_log.backfill_phase1_audit_trials(phase1_dir)
    phase3_records: list[dict[str, Any]] = []
    phase3_records.extend(
        _build_window_trial_records(summary_dev, "2016_2025", cfg_dev, hash_dev, run_ts, "base")
    )
    phase3_records.extend(
        _build_window_trial_records(summary_stress_apr, "2007_2015_apr", cfg_stress, hash_stress, run_ts, "base_canonical_apr2007")
    )
    phase3_records.extend(
        _build_window_trial_records(summary_stress_full, "2007_2015_full", cfg_stress, hash_stress, run_ts, "base_full_jan2007")
    )
    phase3_records.extend(
        _build_window_trial_records(summary_balanced_12, "2011_2015_balanced", cfg_stress, hash_stress, run_ts, "base_balanced12_may2011")
    )
    all_trials = pd.concat([phase1_trials, trial_log.records_to_dataframe(phase3_records)], ignore_index=True)
    trial_log.save_trial_log(
        all_trials,
        csv_path=out / "trial_log.csv",
        jsonl_path=out / "trial_log.jsonl",
    )

    metadata = {
        "run_timestamp_utc": run_ts,
        "ticket": "#6",
        "command": "python scripts/run_frozen_2x2.py",
        "configs": {
            "2016_2025": {
                "path": config_dev_path.relative_to(PROJECT_ROOT).as_posix() if config_dev_path.is_relative_to(PROJECT_ROOT) else str(config_dev_path),
                "config_hash": hash_dev,
                "config_start": cfg_dev.start_date,
                "config_end": cfg_dev.end_date,
                "oos_start": str(art_dev["daily_returns"].index.min().date()),
                "oos_end": str(art_dev["daily_returns"].index.max().date()),
                "oos_trading_days": int(len(art_dev["daily_returns"])),
                "first_rebalance_date": str(art_dev["rebalance_results"].index.min().date()),
                "last_rebalance_date": str(art_dev["rebalance_results"].index.max().date()),
                "rebalance_count": int(art_dev["rebalance_results"].index.nunique()),
            },
            "2007_2015_apr": {
                "path": config_stress_path.relative_to(PROJECT_ROOT).as_posix() if config_stress_path.is_relative_to(PROJECT_ROOT) else str(config_stress_path),
                "config_hash": hash_stress,
                "config_start": cfg_stress.start_date,
                "config_end": cfg_stress.end_date,
                "oos_start": str(art_stress_apr["daily_returns"].index.min().date()),
                "oos_end": str(art_stress_apr["daily_returns"].index.max().date()),
                "oos_trading_days": int(len(art_stress_apr["daily_returns"])),
                "first_rebalance_date": str(art_stress_apr["rebalance_results"].index.min().date()),
                "last_rebalance_date": str(art_stress_apr["rebalance_results"].index.max().date()),
                "rebalance_count": int(art_stress_apr["rebalance_results"].index.nunique()),
            },
            "2007_2015_full": {
                "oos_start": str(art_stress_full["daily_returns"].index.min().date()),
                "oos_end": str(art_stress_full["daily_returns"].index.max().date()),
                "oos_trading_days": int(len(art_stress_full["daily_returns"])),
                "rebalance_count": int(art_stress_full["rebalance_results"].index.nunique()),
            },
            "2011_2015_balanced": {
                "oos_start": str(art_balanced_12["daily_returns"].index.min().date()),
                "oos_end": str(art_balanced_12["daily_returns"].index.max().date()),
                "oos_trading_days": int(len(art_balanced_12["daily_returns"])),
                "rebalance_count": int(art_balanced_12["rebalance_results"].index.nunique()),
            },
        },
        "dataset_checksums_verified": {
            fname: meta["sha256"] for fname, meta in manifest["files"].items()
        },
        "sleeve_definitions": {
            "equity": list(strategies_2x2.EQUITY_TICKERS),
            "duration": list(strategies_2x2.DURATION_TICKERS),
            "credit": list(strategies_2x2.CREDIT_TICKERS),
            "real_assets": list(strategies_2x2.REAL_ASSETS_TICKERS),
            "fixed_income_spec_section_5_1": list(strategies_2x2.FIXED_INCOME_TICKERS),
        },
        "cvar_21d_definition": "Rolling 21-trading-day (1-month) compounded net return 95% Expected Shortfall (alpha=0.05); non-overlapping 21-day ES also reported as cvar_5pct_21d_nonoverlap.",
        "truncation_invariance_check": trunc_check,
        "trial_log_counts": {
            "total_rows": int(len(all_trials)),
            "phase1_audit_rows": int(len(phase1_trials)),
            "phase3_2x2_rows": int(len(phase3_records)),
        },
    }
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    return {
        "summary_2016_2025": summary_dev,
        "summary_2007_2015": summary_stress_apr,
        "summary_2007_2015_full": summary_stress_full,
        "summary_2011_2015_balanced12": summary_balanced_12,
        "trial_log": all_trials,
        "metadata": metadata,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen Phase 3 2x2 ETF trend & robust allocation comparison.")
    parser.add_argument("--config-dev", type=Path, default=DEFAULT_CONFIG_2016_2025)
    parser.add_argument("--config-stress", type=Path, default=DEFAULT_CONFIG_2007_2015)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--phase1-dir", type=Path, default=DEFAULT_PHASE1_DIR)
    args = parser.parse_args()

    res = run_frozen_experiment(
        config_dev_path=args.config_dev,
        config_stress_path=args.config_stress,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        phase1_dir=args.phase1_dir,
    )
    print(_format_summary_markdown("2016-2025 Development Window (Already Inspected)", res["summary_2016_2025"]))
    print(_format_summary_markdown("2007-2015 Historical Stress Check (Canonical April 2007 Cut)", res["summary_2007_2015"]))
    print(_format_summary_markdown("2011-2015 Balanced 12-ETF Subwindow", res["summary_2011_2015_balanced12"]))
    print(f"\nSaved Phase 3 outputs to {args.output_dir} (trial_log rows: {len(res['trial_log'])})")


if __name__ == "__main__":
    main()
