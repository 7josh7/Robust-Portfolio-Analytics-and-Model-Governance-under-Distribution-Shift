from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any, Callable
import warnings

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src import backtest, baselines, data, evaluation, trend  # noqa: E402
from src.config import BacktestConfig  # noqa: E402

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
)

CORE_2X2_STRATEGIES = [
    "always_eligible_inverse_vol",
    "always_eligible_drmv_regularized",
    "trend_12m_inverse_vol",
    "trend_12m_drmv_regularized",
]

BENCHMARK_STRATEGIES = [
    "cash_tbill_only",
    "equal_weight",
    "shrinkage_min_var",
    "static_60_40_spy_ief",
]

GFC_252D_STRATEGIES = [
    "always_eligible_inverse_vol",
    "trend_12m_inverse_vol",
    "cash_tbill_only",
    "equal_weight",
    "static_60_40_spy_ief",
]

EQUITY_TICKERS = ["SPY", "QQQ", "IWM", "EFA", "EEM"]
BOND_TICKERS = ["TLT", "IEF", "LQD", "HYG"]
REAL_ASSET_TICKERS = ["GLD", "DBC", "VNQ"]

TRIAL_LOG_COLUMNS = [
    "trial_id",
    "timestamp_utc",
    "window_name",
    "start_date",
    "end_date",
    "strategy_name",
    "is_core_2x2",
    "is_benchmark",
    "trend_lookback_days",
    "execution_lag_days",
    "transaction_cost_bps",
    "no_trade_band_l1",
    "full_rebalance_band_l1",
    "net_cagr",
    "ann_vol",
    "cash_excess_sharpe",
    "max_drawdown",
    "recovery_days",
    "cvar_95_daily",
    "avg_turnover",
    "avg_cash_weight",
    "equity_beta_spy",
    "duration_beta_tlt",
    "dsr_core_8",
    "dsr_all_trials",
    "notes",
]


def equal_weight_strategy(train_returns, val_returns, previous_weights, config):
    cols_df = val_returns if not val_returns.empty else train_returns
    return baselines.fit_equal_weight(cols_df)


def shrinkage_min_var_strategy(train_returns, val_returns, previous_weights, config):
    return baselines.fit_shrinkage_min_variance(
        train_returns=train_returns,
        target_return=None,
        bounds=tuple(config["bounds"]),
        previous_weights=previous_weights,
        turnover_penalty=config["turnover_penalty"],
    )


def build_core_and_benchmark_strategies() -> dict[str, object]:
    return {
        "always_eligible_inverse_vol": trend.always_eligible_inverse_vol_strategy,
        "always_eligible_drmv_regularized": trend.always_eligible_drmv_regularized_strategy,
        "trend_12m_inverse_vol": trend.trend_12m_inverse_vol_strategy,
        "trend_12m_drmv_regularized": trend.trend_12m_drmv_regularized_strategy,
        "cash_tbill_only": trend.cash_tbill_only_strategy,
        "equal_weight": equal_weight_strategy,
        "shrinkage_min_var": shrinkage_min_var_strategy,
        "static_60_40_spy_ief": trend.static_60_40_spy_ief_strategy,
    }


def _slice_for_window(
    returns: pd.DataFrame,
    start_date: str,
    end_date: str,
    warmup_days: int,
    execution_lag_days: int,
) -> pd.DataFrame:
    end_ts = pd.Timestamp(end_date)
    start_ts = pd.Timestamp(start_date)
    end_pos = int(returns.index.searchsorted(end_ts, side="right")) - 1
    start_pos = int(returns.index.searchsorted(start_ts, side="left"))
    slice_start = max(0, start_pos - warmup_days - execution_lag_days)
    return returns.iloc[slice_start : end_pos + 1]


def _compute_strategy_metrics(
    strategy_name: str,
    daily_returns: pd.Series,
    weights_df: pd.DataFrame,
    rebalance_df: pd.DataFrame,
    factor_returns: pd.DataFrame,
    cash_returns: pd.Series,
) -> dict[str, object]:
    r = daily_returns.dropna()
    dd_stats = evaluation.drawdown_recovery_stats(r)
    betas = evaluation.compute_factor_betas(r, factor_returns[["SPY", "TLT"]], cash_returns=cash_returns)
    strat_reb = rebalance_df[rebalance_df["strategy"] == strategy_name]
    avg_turnover = float(strat_reb["turnover"].mean()) if not strat_reb.empty else 0.0
    avg_cash = float(strat_reb["cash_weight"].mean()) if not strat_reb.empty else np.nan
    avg_hhi = float(strat_reb["concentration"].mean()) if not strat_reb.empty else 0.0
    if not weights_df.empty:
        max_w = float(weights_df.max().max())
        avg_max_w = float(weights_df.max(axis=1).mean())
        eq_w = float(weights_df[[c for c in EQUITY_TICKERS if c in weights_df.columns]].sum(axis=1).mean())
        bd_w = float(weights_df[[c for c in BOND_TICKERS if c in weights_df.columns]].sum(axis=1).mean())
        ra_w = float(weights_df[[c for c in REAL_ASSET_TICKERS if c in weights_df.columns]].sum(axis=1).mean())
    else:
        max_w = avg_max_w = eq_w = bd_w = ra_w = 0.0

    roll_3y = evaluation.rolling_annualized_returns(r, window=756, periods_per_year=252).dropna()
    return {
        "net_cagr": backtest.annualized_return(r),
        "ann_vol": backtest.annualized_volatility(r),
        "cash_excess_sharpe": backtest.cash_excess_sharpe_ratio(r, cash_returns),
        "max_drawdown": dd_stats["max_drawdown"],
        "recovery_days": dd_stats["recovery_days"],
        "recovered": dd_stats["recovered"],
        "cvar_95_daily": backtest.cvar(r, alpha=0.05),
        "avg_turnover": avg_turnover,
        "avg_hhi": avg_hhi,
        "max_weight": max_w,
        "avg_max_weight": avg_max_w,
        "avg_equity_weight": eq_w,
        "avg_bond_weight": bd_w,
        "avg_real_asset_weight": ra_w,
        "avg_cash_weight": avg_cash,
        "equity_beta_spy": betas["SPY"],
        "duration_beta_tlt": betas["TLT"],
        "rolling_3y_mean": float(roll_3y.mean()) if not roll_3y.empty else np.nan,
        "rolling_3y_min": float(roll_3y.min()) if not roll_3y.empty else np.nan,
        "rolling_3y_max": float(roll_3y.max()) if not roll_3y.empty else np.nan,
        "rolling_3y_pct_pos": float((roll_3y > 0.0).mean()) if not roll_3y.empty else np.nan,
        "_daily_sharpe": evaluation._sharpe_daily(evaluation.excess_returns(r, cash_returns)),
    }


def _run_window_backtest(
    returns: pd.DataFrame,
    cash_returns: pd.Series,
    strategies: dict[str, object],
    cfg_dict: dict,
    start_date: str,
    end_date: str,
    train_window: int,
    val_window: int,
) -> dict[str, object]:
    lag = int(cfg_dict["execution_lag_days"])
    run_cfg = dict(cfg_dict)
    run_cfg["train_window"] = train_window
    run_cfg["val_window"] = val_window
    sliced = _slice_for_window(returns, start_date, end_date, train_window + val_window, lag)
    raw = backtest.run_rolling_backtest(
        simple_returns=sliced,
        strategies=strategies,
        config=run_cfg,
        cash_returns=cash_returns.reindex(sliced.index).ffill().fillna(0.0),
    )
    filtered = backtest.filter_backtest_window(
        daily_returns=raw["daily_returns"],
        weights_history=raw["weights_history"],
        rebalance_results=raw["rebalance_results"],
        gross_daily_returns=raw["gross_daily_returns"],
        start_date=start_date,
        end_date=end_date,
    )
    return filtered


def _record_trials_from_run(
    trial_rows: list[dict],
    series_store: dict[tuple[str, str], pd.Series],
    window_name: str,
    filtered: dict[str, object],
    returns: pd.DataFrame,
    cash_returns: pd.Series,
    cfg_dict: dict,
    notes: str,
) -> pd.DataFrame:
    daily = filtered["daily_returns"]
    weights_hist = filtered["weights_history"]
    reb = filtered["rebalance_results"]
    start_str = str(daily.index.min().date()) if not daily.empty else ""
    end_str = str(daily.index.max().date()) if not daily.empty else ""
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    summary_rows = []
    for strat in daily.columns:
        r = daily[strat].dropna()
        w_df = weights_hist.get(strat, pd.DataFrame())
        m = _compute_strategy_metrics(strat, r, w_df, reb, returns, cash_returns)
        trial_id = len(trial_rows) + 1
        series_store[(window_name, f"{trial_id}_{strat}")] = r
        row = {
            "trial_id": trial_id,
            "timestamp_utc": ts_utc,
            "window_name": window_name,
            "start_date": start_str,
            "end_date": end_str,
            "strategy_name": strat,
            "is_core_2x2": strat in CORE_2X2_STRATEGIES,
            "is_benchmark": strat in BENCHMARK_STRATEGIES,
            "trend_lookback_days": int(cfg_dict["trend_lookback_days"]),
            "execution_lag_days": int(cfg_dict["execution_lag_days"]),
            "transaction_cost_bps": float(cfg_dict["transaction_cost_bps"]),
            "no_trade_band_l1": float(cfg_dict["no_trade_band_l1"]),
            "full_rebalance_band_l1": float(cfg_dict["full_rebalance_band_l1"]),
            "net_cagr": m["net_cagr"],
            "ann_vol": m["ann_vol"],
            "cash_excess_sharpe": m["cash_excess_sharpe"],
            "max_drawdown": m["max_drawdown"],
            "recovery_days": m["recovery_days"],
            "cvar_95_daily": m["cvar_95_daily"],
            "avg_turnover": m["avg_turnover"],
            "avg_cash_weight": m["avg_cash_weight"],
            "equity_beta_spy": m["equity_beta_spy"],
            "duration_beta_tlt": m["duration_beta_tlt"],
            "dsr_core_8": np.nan,
            "dsr_all_trials": np.nan,
            "notes": notes,
        }
        trial_rows.append(row)
        summary_rows.append({"strategy": strat, **m})
    return pd.DataFrame(summary_rows).set_index("strategy")


def _run_sensitivity_sweep(
    scenarios: list[tuple[dict[str, Any], dict[str, Any], str, str]],
    windows: dict[str, tuple[str, str, int, int, dict[str, Any]]],
    returns: pd.DataFrame,
    cash_series: pd.Series,
    cfg_dict: dict[str, Any],
    trial_rows: list[dict[str, Any]],
    series_store: dict[str, pd.Series],
    *,
    strategy_filter: set[str] | None = None,
    window_predicate: Callable[[str, dict[str, Any]], bool] | None = None,
) -> pd.DataFrame:
    """Run a parameter sensitivity sweep across windows and record trial results."""

    rows: list[dict[str, Any]] = []
    for cfg_overrides, row_fields, notes, log_label in scenarios:
        mod_cfg = {**cfg_dict, **cfg_overrides}
        for w_name, (w_start, w_end, tr_w, va_w, strat_map) in windows.items():
            if window_predicate is not None and not window_predicate(w_name, cfg_overrides):
                continue
            run_strats = (
                {k: v for k, v in strat_map.items() if k in strategy_filter}
                if strategy_filter is not None
                else strat_map
            )
            print(f"Running {log_label} on {w_name}...")
            filt = _run_window_backtest(returns, cash_series, run_strats, mod_cfg, w_start, w_end, tr_w, va_w)
            summ = _record_trials_from_run(
                trial_rows, series_store, w_name, filt, returns, cash_series, mod_cfg, notes=notes
            )
            for strat, row in summ.iterrows():
                rows.append({"window_name": w_name, **row_fields, "strategy": strat, **row})
    return pd.DataFrame(rows)


def run_frozen_2x2_experiment(
    config_path: str | Path = "configs/frozen_2x2.yaml",
    output_dir: str | Path = "outputs/frozen_2x2",
) -> dict[str, object]:
    cfg = BacktestConfig.from_yaml(config_path)
    cfg_dict = cfg.to_dict()
    spec = cfg.experiment_spec
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    prices = pd.read_parquet(cfg.raw_data_path)
    bundle = data.compute_returns(prices)
    returns = bundle.simple_returns[spec["universe"]]
    cash_series = pd.read_parquet(cfg.cash_data_path)["cash_return"].reindex(returns.index).ffill().fillna(0.0)

    all_strategies = build_core_and_benchmark_strategies()
    gfc_strategies = {k: all_strategies[k] for k in GFC_252D_STRATEGIES}

    windows = {
        "development_2016_2025": (
            spec["development_window"]["start"],
            spec["development_window"]["end"],
            cfg.train_window,
            cfg.val_window,
            all_strategies,
        ),
        "stress_2011_2015": (
            spec["stress_check_window"]["start"],
            spec["stress_check_window"]["end"],
            cfg.train_window,
            cfg.val_window,
            all_strategies,
        ),
        "gfc_trend_2008_2015": (
            spec["gfc_trend_check_window"]["start"],
            spec["gfc_trend_check_window"]["end"],
            0,
            251,
            gfc_strategies,
        ),
    }

    trial_rows: list[dict] = []
    series_store: dict[tuple[str, str], pd.Series] = {}
    base_runs: dict[str, dict[str, object]] = {}
    base_summaries: dict[str, pd.DataFrame] = {}

    # 1. Base frozen 2x2 runs
    for w_name, (w_start, w_end, tr_w, va_w, strat_map) in windows.items():
        print(f"Running base frozen 2x2 on {w_name} ({w_start} to {w_end})...")
        filtered = _run_window_backtest(returns, cash_series, strat_map, cfg_dict, w_start, w_end, tr_w, va_w)
        base_runs[w_name] = filtered
        summary = _record_trials_from_run(
            trial_rows, series_store, w_name, filtered, returns, cash_series, cfg_dict, notes="base_frozen_spec"
        )
        base_summaries[w_name] = summary

        # Export base daily returns, weights, rebalance results, rolling 3y, bootstrap
        filtered["daily_returns"].to_parquet(out_path / f"daily_returns_{w_name}.parquet")
        filtered["daily_returns"].to_csv(out_path / f"daily_returns_{w_name}.csv")
        filtered["rebalance_results"].to_parquet(out_path / f"rebalance_results_{w_name}.parquet")
        weights_combined = pd.concat(filtered["weights_history"], names=["strategy", "date"])
        weights_combined.to_parquet(out_path / f"weights_{w_name}.parquet")

        roll_3y_df = pd.DataFrame(
            {
                col: evaluation.rolling_annualized_returns(filtered["daily_returns"][col], window=756, periods_per_year=252)
                for col in filtered["daily_returns"].columns
            }
        ).dropna(how="all")
        roll_3y_df.to_csv(out_path / f"rolling_3y_returns_{w_name}.csv")

        cands = [s for s in strat_map if s not in {"equal_weight", "static_60_40_spy_ief", "cash_tbill_only"}]
        boot_tbl = evaluation.pairwise_sharpe_tests(
            filtered["daily_returns"],
            candidates=cands,
            benchmarks=["equal_weight", "static_60_40_spy_ief"],
            n_boot=int(spec["bootstrap"]["n_boot"]),
            avg_block=float(spec["bootstrap"]["avg_block_days"]),
            seed=int(spec["bootstrap"]["seed"]),
            cash_returns=cash_series,
        )
        boot_tbl.to_csv(out_path / f"pairwise_bootstrap_{w_name}.csv", index=False)

    # 2. Cost sensitivity (0, 15, 25 bps; 5 bps already in base)
    cost_rows = []
    for w_name, filtered in base_runs.items():
        for bps in spec["cost_scenarios_bps"]:
            if abs(float(bps) - float(cfg.transaction_cost_bps)) < 1e-9:
                net = filtered["daily_returns"]
            else:
                net = evaluation.rebuild_net_returns(
                    filtered["gross_daily_returns"], filtered["rebalance_results"], float(bps)
                )
                cost_cfg = dict(cfg_dict, transaction_cost_bps=float(bps))
                cost_filtered = dict(filtered, daily_returns=net)
                _record_trials_from_run(
                    trial_rows, series_store, w_name, cost_filtered, returns, cash_series, cost_cfg, notes=f"cost_bps={bps}"
                )
            for strat in net.columns:
                r = net[strat].dropna()
                cost_rows.append(
                    {
                        "window_name": w_name,
                        "cost_bps": float(bps),
                        "strategy": strat,
                        "net_cagr": backtest.annualized_return(r),
                        "cash_excess_sharpe": backtest.cash_excess_sharpe_ratio(r, cash_series),
                        "max_drawdown": evaluation.drawdown_recovery_stats(r)["max_drawdown"],
                    }
                )
    pd.DataFrame(cost_rows).to_csv(out_path / "sensitivity_costs.csv", index=False)

    # 3. Band sensitivity
    band_scenarios = [
        (
            {"no_trade_band_l1": nb, "full_rebalance_band_l1": fb},
            {"no_trade_band_l1": nb, "full_rebalance_band_l1": fb},
            f"band=({nb},{fb})",
            f"band sensitivity ({nb}, {fb})",
        )
        for band_cfg in spec["no_trade_band_sensitivity"]
        for nb, fb in [(float(band_cfg["no_trade_band_l1"]), float(band_cfg["full_rebalance_band_l1"]))]
        if not (nb == 0.0 and fb == 0.0)
    ]
    _run_sensitivity_sweep(
        band_scenarios, windows, returns, cash_series, cfg_dict, trial_rows, series_store
    ).to_csv(out_path / "sensitivity_bands.csv", index=False)

    # 4. Execution lag sensitivity (lag = 2)
    lag_scenarios = [
        (
            {"execution_lag_days": int(lag_days)},
            {"execution_lag_days": int(lag_days)},
            f"lag={lag_days}",
            f"lag={lag_days} sensitivity",
        )
        for lag_days in spec["execution_lag_sensitivity_days"]
        if int(lag_days) != int(cfg.execution_lag_days)
    ]
    _run_sensitivity_sweep(
        lag_scenarios, windows, returns, cash_series, cfg_dict, trial_rows, series_store
    ).to_csv(out_path / "sensitivity_lag.csv", index=False)

    # 5. Trend lookback sensitivity (189, 315) on trend strategies
    lb_scenarios = [
        (
            {"trend_lookback_days": int(lb)},
            {"trend_lookback_days": int(lb)},
            f"lookback={lb}",
            f"lookback={lb} sensitivity",
        )
        for lb in spec["trend_lookback_sensitivity_days"]
        if int(lb) != int(cfg.trend_lookback_days)
    ]
    _run_sensitivity_sweep(
        lb_scenarios,
        windows,
        returns,
        cash_series,
        cfg_dict,
        trial_rows,
        series_store,
        strategy_filter={"trend_12m_inverse_vol", "trend_12m_drmv_regularized"},
        window_predicate=lambda w_name, ov: not (w_name == "gfc_trend_2008_2015" and ov["trend_lookback_days"] > 251),
    ).to_csv(out_path / "sensitivity_lookback.csv", index=False)

    # 6. Stress subwindows
    stress_rows = []
    for sub_name, (s_start, s_end) in spec["stress_subwindows"].items():
        source_w = "development_2016_2025" if s_start >= "2016-01-01" else ("gfc_trend_2008_2015" if s_start < "2011-04-14" else "stress_2011_2015")
        dr = base_runs[source_w]["daily_returns"]
        sub_dr = dr.loc[(dr.index >= pd.Timestamp(s_start)) & (dr.index <= pd.Timestamp(s_end))]
        for strat in sub_dr.columns:
            r = sub_dr[strat].dropna()
            stress_rows.append(
                {
                    "subwindow": sub_name,
                    "source_window": source_w,
                    "start_date": s_start,
                    "end_date": s_end,
                    "strategy": strat,
                    "cum_return": float((1.0 + r).prod() - 1.0),
                    "ann_vol": backtest.annualized_volatility(r),
                    "max_drawdown": evaluation.drawdown_recovery_stats(r)["max_drawdown"],
                    "cvar_95_daily": backtest.cvar(r, alpha=0.05),
                }
            )
    pd.DataFrame(stress_rows).to_csv(out_path / "stress_subwindows.csv", index=False)

    # 7. Compute DSR (core_8 and all_trials) per window and update trial_log & base summaries
    trial_df = pd.DataFrame(trial_rows, columns=TRIAL_LOG_COLUMNS)
    for w_name in windows:
        w_mask = trial_df["window_name"] == w_name
        core_mask = w_mask & (trial_df["notes"] == "base_frozen_spec")
        core_sharpes = pd.Series(
            [
                evaluation._sharpe_daily(evaluation.excess_returns(series_store[(w_name, f"{int(r.trial_id)}_{r.strategy_name}")], cash_series))
                for _, r in trial_df[core_mask].iterrows()
            ]
        )
        all_sharpes = pd.Series(
            [
                evaluation._sharpe_daily(evaluation.excess_returns(series_store[(w_name, f"{int(r.trial_id)}_{r.strategy_name}")], cash_series))
                for _, r in trial_df[w_mask].iterrows()
            ]
        )
        for idx, row in trial_df[w_mask].iterrows():
            ser = series_store[(w_name, f"{int(row.trial_id)}_{row.strategy_name}")]
            dsr_c = evaluation.deflated_sharpe_ratio(ser, core_sharpes, cash_returns=cash_series)["dsr"]
            dsr_a = evaluation.deflated_sharpe_ratio(ser, all_sharpes, cash_returns=cash_series)["dsr"]
            trial_df.at[idx, "dsr_core_8"] = dsr_c
            trial_df.at[idx, "dsr_all_trials"] = dsr_a

        # Attach DSR to base summary and save
        summ = base_summaries[w_name].drop(columns=["_daily_sharpe"], errors="ignore").copy()
        base_rows = trial_df[core_mask].set_index("strategy_name")
        summ["dsr_core_8"] = base_rows["dsr_core_8"]
        summ["dsr_all_trials"] = base_rows["dsr_all_trials"]
        summ.to_csv(out_path / f"summary_{w_name}.csv")

    trial_df.to_csv(out_path / "trial_log.csv", index=False)
    print(f"Done! Exported {len(trial_df)} trials to {out_path}")
    return {"trial_log": trial_df, "base_summaries": base_summaries}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen 2x2 ETF trend and DRMV comparison.")
    parser.add_argument("--config", default="configs/frozen_2x2.yaml")
    parser.add_argument("--output-dir", default="outputs/frozen_2x2")
    args = parser.parse_args()
    run_frozen_2x2_experiment(config_path=args.config, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
