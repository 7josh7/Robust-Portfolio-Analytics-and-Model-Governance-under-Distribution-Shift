"""Run Phase 3 sensitivity battery, stress-window breakdown, paired bootstrap, and DSR (Ticket #7).

Executes the complete pre-registered robustness and statistical-inference battery
from ``docs/research/frozen_experiment_spec.md`` (Sections 5-6) across both:
  - ``2016_2025`` (Development window: 2016-01-08..2025-12-31)
  - ``2007_2015_apr`` (Out-of-regime stress check, canonical Apr 2007 cut: 2007-04-10..2015-12-31)

Tracked outputs written to ``results/phase3_sensitivity/``:
  1. ``cost_slippage_sensitivity.csv``
  2. ``execution_overlay_no_trade_band.csv``
  3. ``parameter_and_lag_sensitivity.csv``
  4. ``stress_windows_summary.csv``
  5. ``risk_matched_passive_benchmark.csv``
  6. ``paired_bootstrap_inference.csv``
  7. ``full_trial_log.csv`` (+ ``full_trial_log.jsonl``, synchronized to ``results/phase3_2x2/trial_log.{csv,jsonl}``)
  8. ``deflated_sharpe_summary.csv``
  9. ``sensitivity_metadata.json``
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sstats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src import backtest, evaluation, experiment_io, strategies_2x2, trial_log  # noqa: E402
from src.config import BacktestConfig  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

DEFAULT_PHASE3_DIR = PROJECT_ROOT / "results" / "phase3_2x2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "phase3_sensitivity"
DEFAULT_MANIFEST_PATH = experiment_io.DEFAULT_MANIFEST_PATH
DEFAULT_CONFIG_2016_2025 = experiment_io.DEFAULT_CONFIG_2016_2025
DEFAULT_CONFIG_2007_2015 = experiment_io.DEFAULT_CONFIG_2007_2015

COST_BPS_GRID: tuple[float, ...] = (0.0, 5.0, 10.0, 15.0, 25.0, 50.0)
TBILL_LEG_COST_GRID: tuple[float, ...] = (5.0, 10.0, 15.0)
CASH_ACTIVE_STRATEGIES: tuple[str, ...] = ("trend_12m_capped_iv", "trend_12m_drmv", "cash_tbill")

WINDOWS_META: dict[str, dict[str, Any]] = {
    "2016_2025": {
        "config_path": DEFAULT_CONFIG_2016_2025,
        "daily_net": "daily_returns_net_2016_2025.csv",
        "daily_gross": "daily_returns_gross_2016_2025.csv",
        "rebalance": "rebalance_results_2016_2025.csv",
        "summary": "summary_2016_2025.csv",
        "apr_slice": False,
    },
    "2007_2015_apr": {
        "config_path": DEFAULT_CONFIG_2007_2015,
        "daily_net": "daily_returns_net_2007_2015.csv",
        "daily_gross": "daily_returns_gross_2007_2015.csv",
        "rebalance": "rebalance_results_2007_2015.csv",
        "summary": "summary_2007_2015.csv",
        "apr_slice": True,
    },
}

# Exact pre-registered stress-window dates from docs/research/frozen_experiment_spec.md lines 166-171
STRESS_WINDOWS: tuple[dict[str, str], ...] = (
    {
        "stress_window": "2008_gfc",
        "label": "2008 GFC",
        "start_date": "2007-10-09",
        "end_date": "2009-03-09",
        "source_window": "2007_2015_apr",
    },
    {
        "stress_window": "2011_eurozone",
        "label": "2011 Eurozone & US Downgrade",
        "start_date": "2011-05-02",
        "end_date": "2011-10-03",
        "source_window": "2007_2015_apr",
    },
    {
        "stress_window": "2015_2016_china_oil",
        "label": "2015-16 China/Oil Stress (full)",
        "start_date": "2015-05-21",
        "end_date": "2016-02-11",
        "source_window": "concat_2007_2025",
    },
    {
        "stress_window": "2015_2016_china_oil_2015leg",
        "label": "2015 China/Oil Stress (2015 leg)",
        "start_date": "2015-05-21",
        "end_date": "2015-12-31",
        "source_window": "2007_2015_apr",
    },
    {
        "stress_window": "2015_2016_china_oil_2016leg",
        "label": "2016 China/Oil Stress (2016 leg)",
        "start_date": "2016-01-08",
        "end_date": "2016-02-11",
        "source_window": "2016_2025",
    },
    {
        "stress_window": "2018_q4",
        "label": "2018 Q4 Fed QT Selloff",
        "start_date": "2018-09-21",
        "end_date": "2018-12-24",
        "source_window": "2016_2025",
    },
    {
        "stress_window": "2020_covid",
        "label": "2020 COVID Crash (Peak-to-Trough)",
        "start_date": "2020-02-19",
        "end_date": "2020-03-23",
        "source_window": "2016_2025",
    },
    {
        "stress_window": "2020_covid_full",
        "label": "2020 COVID Shock & Initial Rebound",
        "start_date": "2020-02-19",
        "end_date": "2020-04-30",
        "source_window": "2016_2025",
    },
    {
        "stress_window": "2022_rate_shock",
        "label": "2022 Inflation & Rate Shock",
        "start_date": "2022-01-03",
        "end_date": "2022-10-12",
        "source_window": "2016_2025",
    },
    {
        "stress_window": "2011_2015_balanced12",
        "label": "2011-2015 Balanced 12-ETF Subwindow",
        "start_date": "2011-05-09",
        "end_date": "2015-12-31",
        "source_window": "2007_2015_apr",
    },
)

WITHIN_2X2_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("trend_12m_drmv", "always_eligible_drmv", "within_2x2_H1_trend"),
    ("trend_12m_capped_iv", "always_eligible_capped_iv", "within_2x2_H1_trend"),
    ("trend_12m_drmv", "trend_12m_capped_iv", "within_2x2_H2_allocator"),
    ("always_eligible_drmv", "always_eligible_capped_iv", "within_2x2_H2_allocator"),
)

RISKY_BENCHMARKS: tuple[str, ...] = ("equal_weight", "static_60_40", "shrinkage_min_var")


def _read_indexed_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index)
    return df.sort_index()


def _slice_canonical_apr_2007(art: dict[str, Any]) -> dict[str, Any]:
    """Align the canonical April 2007 cut cleanly across any lag or rebalance cadence."""

    rebal = art["rebalance_results"]
    if "signal_date" in rebal.columns:
        sig_dates = pd.to_datetime(rebal["signal_date"])
        apr_rows = rebal.loc[sig_dates >= pd.Timestamp("2007-04-01")]
        if not apr_rows.empty:
            first_row = apr_rows.iloc[0]
            rebal_start = pd.Timestamp(first_row["execution_date"])
            oos_start = pd.Timestamp(first_row["first_return_date"])
            return experiment_io.slice_window_artifacts(
                art,
                rebal_start_date=rebal_start,
                oos_start_date=oos_start,
            )
    return experiment_io.slice_window_artifacts(
        art,
        rebal_start_date=experiment_io.CANONICAL_2007_REBAL_START,
        oos_start_date=experiment_io.CANONICAL_2007_OOS_START,
    )


def _compute_return_metrics(
    r_net: pd.Series,
    r_gross: pd.Series | None,
    cash_returns: pd.Series,
) -> dict[str, float]:
    r_net = pd.to_numeric(r_net, errors="coerce").dropna()
    rf = cash_returns.reindex(r_net.index)
    net_cagr = float(backtest.annualized_return(r_net))
    gross_cagr = (
        float(backtest.annualized_return(pd.to_numeric(r_gross, errors="coerce").dropna()))
        if r_gross is not None and not r_gross.dropna().empty
        else float("nan")
    )
    ann_vol = float(backtest.annualized_volatility(r_net))
    ce_sr = float(backtest.cash_excess_sharpe(r_net, cash_returns=rf))
    daily_sr = float(evaluation.sharpe_daily(r_net, cash_returns=rf))
    dd_info = backtest.max_drawdown_recovery_info(r_net)
    mdd = float(dd_info["max_drawdown"])
    cvar_1d = float(backtest.cvar(r_net, alpha=0.05))
    cvar_21d = float(experiment_io.compute_cvar_horizon(r_net, horizon_days=21, alpha=0.05, overlapping=True))
    calmar = net_cagr / abs(mdd) if np.isfinite(mdd) and abs(mdd) > 1e-12 else float("nan")
    cost_drag_bps = (gross_cagr - net_cagr) * 10_000.0 if np.isfinite(gross_cagr) else float("nan")
    return {
        "oos_days": int(len(r_net)),
        "net_cagr": net_cagr,
        "gross_cagr": gross_cagr,
        "annualized_cost_drag_bps": cost_drag_bps,
        "ann_vol": ann_vol,
        "cash_excess_sharpe": ce_sr,
        "daily_sharpe_excess": daily_sr,
        "max_drawdown": mdd,
        "max_drawdown_recovery_days": (
            float(dd_info["recovery_days"]) if pd.notna(dd_info["recovery_days"]) else float("nan")
        ),
        "calmar_ratio": calmar,
        "cvar_5pct_daily": cvar_1d,
        "cvar_5pct_21d": cvar_21d,
    }


def _attach_drifted_cash_turnover(
    gross_daily_returns: pd.DataFrame,
    rebalance_results: pd.DataFrame,
    cash_returns: pd.Series | None = None,
    daily_weights_history: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute exact pre-trade drifted cash-leg turnover |cash_post - cash_pre_drifted| per rebalance.

    Uses ``rebalance_results["cash_turnover"]`` directly when already recorded by
    the engine; otherwise computes exact drifted pre-trade cash weights on each
    rebalance fill date from ``daily_weights_history["CASH"]`` (drifted across
    the fill day) or equivalently by compounding ``(1 + r_f) / (1 + r_gross)``
    over the prior holding period.
    """

    rb = rebalance_results.copy()
    avg_cash_turn: dict[str, float] = {}
    if rb.empty or "cash_weight" not in rb.columns:
        rb["cash_turnover"] = 0.0
        for strat in gross_daily_returns.columns:
            avg_cash_turn[strat] = 0.0
        return rb, avg_cash_turn

    if "cash_turnover" in rb.columns and rb["cash_turnover"].notna().all():
        for strat in gross_daily_returns.columns:
            sub = rb[rb["strategy"] == strat]
            avg_cash_turn[strat] = float(sub["cash_turnover"].mean()) if not sub.empty else 0.0
        return rb, avg_cash_turn

    cash_turn_col = np.zeros(len(rb), dtype=float)
    rf_series = (
        pd.to_numeric(cash_returns, errors="coerce").fillna(0.0)
        if cash_returns is not None
        else pd.Series(0.0, index=gross_daily_returns.index, dtype=float)
    )
    rf_series.index = pd.to_datetime(rf_series.index)
    gross_idx = pd.DatetimeIndex(pd.to_datetime(gross_daily_returns.index))
    has_exec_col = "execution_date" in rb.columns
    has_first_ret_col = "first_return_date" in rb.columns

    for strat in gross_daily_returns.columns:
        mask = (rb["strategy"] == strat).to_numpy()
        positions = np.where(mask)[0]
        if positions.size == 0:
            avg_cash_turn[strat] = 0.0
            continue

        # Sort positions chronologically by rebalance date
        rb_dates = pd.to_datetime(rb.index[positions])
        order = np.argsort(rb_dates.to_numpy())
        ordered_pos = positions[order]

        strat_gross = pd.to_numeric(gross_daily_returns[strat], errors="coerce").fillna(0.0)
        strat_gross.index = gross_idx
        dw_df = daily_weights_history.get(strat) if daily_weights_history else None
        if dw_df is not None and not dw_df.empty:
            dw_cash = pd.to_numeric(dw_df["CASH"], errors="coerce")
            dw_cash.index = pd.to_datetime(dw_cash.index)
        else:
            dw_cash = None

        deltas: list[float] = []
        prev_post_cash: float | None = None
        prev_first_ret: pd.Timestamp | None = None

        for step, pos in enumerate(ordered_pos):
            row = rb.iloc[pos]
            post_cash = float(row["cash_weight"]) if pd.notna(row["cash_weight"]) else 0.0
            exec_dt = pd.Timestamp(row["execution_date"]) if has_exec_col and pd.notna(row["execution_date"]) else pd.Timestamp(rb.index[pos])
            first_ret_dt = (
                pd.Timestamp(row["first_return_date"])
                if has_first_ret_col and pd.notna(row["first_return_date"])
                else exec_dt
            )

            pre_cash: float | None = None
            if dw_cash is not None and exec_dt in dw_cash.index and exec_dt in strat_gross.index:
                c_start = float(dw_cash.loc[exec_dt])
                rg_day = float(strat_gross.loc[exec_dt])
                rf_day = float(rf_series.loc[exec_dt]) if exec_dt in rf_series.index else 0.0
                denom = 1.0 + rg_day
                pre_cash = max(0.0, c_start * (1.0 + rf_day) / denom) if denom > 1e-12 else c_start
            elif step > 0 and prev_post_cash is not None and prev_first_ret is not None:
                hold_gross = strat_gross.loc[prev_first_ret:exec_dt]
                if not hold_gross.empty:
                    hold_rf = rf_series.reindex(hold_gross.index).fillna(0.0)
                    cash_factor = float(np.prod(1.0 + hold_rf.to_numpy(dtype=float)))
                    port_factor = float(np.prod(1.0 + hold_gross.to_numpy(dtype=float)))
                    pre_cash = max(0.0, prev_post_cash * cash_factor / port_factor) if port_factor > 1e-12 else prev_post_cash
                else:
                    pre_cash = prev_post_cash

            delta_c = abs(post_cash - pre_cash) if pre_cash is not None else abs(post_cash)
            cash_turn_col[pos] = delta_c
            deltas.append(delta_c)
            prev_post_cash = post_cash
            prev_first_ret = first_ret_dt

        avg_cash_turn[strat] = float(np.mean(deltas)) if deltas else 0.0

    rb["cash_turnover"] = cash_turn_col
    return rb, avg_cash_turn


def _rebuild_net_returns_with_tbill_leg(
    gross_daily_returns: pd.DataFrame,
    rebalance_results: pd.DataFrame,
    risky_cost_bps: float,
    tbill_leg_cost_bps: float,
    cash_returns: pd.Series | None = None,
    daily_weights_history: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Rebuild net returns charging risky ETF turnover plus drifted BIL T-bill leg turnover."""

    rb_with_cash, avg_cash_turn = _attach_drifted_cash_turnover(
        gross_daily_returns=gross_daily_returns,
        rebalance_results=rebalance_results,
        cash_returns=cash_returns,
        daily_weights_history=daily_weights_history,
    )
    net = evaluation.rebuild_net_returns(
        gross_daily_returns,
        rb_with_cash,
        cost_bps=risky_cost_bps,
        cash_leg_cost_bps=tbill_leg_cost_bps,
        cash_turnover_col="cash_turnover",
    )
    return net, avg_cash_turn


def run_cost_slippage_sensitivity(
    phase3_dir: Path,
    cash_by_window: dict[str, pd.Series],
    cfg_by_window: dict[str, BacktestConfig],
    baseline_cash_turnover_by_window: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate 0-50 bps risky ETF costs plus drifted BIL T-bill leg trading cost stress."""

    rows: list[dict[str, Any]] = []
    trial_entries: list[dict[str, Any]] = []

    for win, meta in WINDOWS_META.items():
        gross = _read_indexed_csv(phase3_dir / meta["daily_gross"])
        rebal = _read_indexed_csv(phase3_dir / meta["rebalance"])
        rf = cash_by_window[win]
        cfg = cfg_by_window[win]

        # Attach exact engine-computed drifted cash_turnover when available (handles 2007-04-09 carry-in!)
        if baseline_cash_turnover_by_window and win in baseline_cash_turnover_by_window:
            base_ct = baseline_cash_turnover_by_window[win]
            lookup = {
                (pd.Timestamp(dt), str(row["strategy"])): float(row["cash_turnover"])
                for dt, row in base_ct.iterrows()
            }
            matched = [
                lookup.get((pd.Timestamp(dt), str(row["strategy"])), np.nan)
                for dt, row in rebal.iterrows()
            ]
            if all(np.isfinite(matched)):
                rebal = rebal.copy()
                rebal["cash_turnover"] = matched

        # Standard risky ETF linear cost grid
        for bps in COST_BPS_GRID:
            net, avg_cash_turn = _rebuild_net_returns_with_tbill_leg(
                gross,
                rebal,
                risky_cost_bps=bps,
                tbill_leg_cost_bps=0.0,
                cash_returns=rf,
            )
            cfg_dict = cfg.to_dict()
            cfg_dict["transaction_cost_bps"] = float(bps)
            cfg_dict["tbill_leg_cost_bps"] = 0.0
            cfg_hash = trial_log.compute_config_hash(cfg_dict)

            for strat in strategies_2x2.ALL_STRATEGIES:
                if strat not in net.columns:
                    continue
                m = _compute_return_metrics(net[strat], gross[strat], rf)
                strat_rb = rebal[rebal["strategy"] == strat]
                avg_turn = float(strat_rb["turnover"].mean()) if not strat_rb.empty else 0.0
                avg_cash = float(strat_rb["cash_weight"].mean()) if not strat_rb.empty else 0.0
                rows.append(
                    {
                        "window": win,
                        "scenario": f"risky_{int(bps)}bps",
                        "cost_bps": float(bps),
                        "tbill_leg_cost_bps": 0.0,
                        "strategy": strat,
                        "category": strategies_2x2.STRATEGY_CATEGORIES[strat],
                        "avg_turnover": avg_turn,
                        "avg_cash_turnover": avg_cash_turn.get(strat, 0.0),
                        "avg_cash_weight": avg_cash,
                        **m,
                    }
                )
                # Log non-baseline cost scenarios into full_trial_log (avoid duplicating 5 bps base)
                if abs(bps - 5.0) > 1e-9:
                    trial_entries.append(
                        {
                            "window": win,
                            "strategy_id": f"{strat}__cost_{int(bps)}bps",
                            "category": "sensitivity",
                            "config_hash": cfg_hash,
                            "cost_bps": float(bps),
                            "execution_lag_days": int(cfg.execution_lag_days),
                            "no_trade_band_l1": float(cfg.no_trade_band_l1),
                            "parameter_notes": f"cost_sensitivity:risky={bps:.1f}bps,tbill_leg=0.0bps",
                            "net_cagr": m["net_cagr"],
                            "ann_vol": m["ann_vol"],
                            "cash_excess_sharpe": m["cash_excess_sharpe"],
                            "daily_sharpe_excess": m["daily_sharpe_excess"],
                            "max_drawdown": m["max_drawdown"],
                            "cvar_5pct": m["cvar_5pct_daily"],
                            "avg_turnover": avg_turn,
                        }
                    )

        # T-bill ETF (BIL) leg trading cost sensitivity on top of 5 bps risky ETF cost
        for tbill_bps in TBILL_LEG_COST_GRID:
            net, avg_cash_turn = _rebuild_net_returns_with_tbill_leg(
                gross,
                rebal,
                risky_cost_bps=5.0,
                tbill_leg_cost_bps=tbill_bps,
                cash_returns=rf,
            )
            cfg_dict = cfg.to_dict()
            cfg_dict["transaction_cost_bps"] = 5.0
            cfg_dict["tbill_leg_cost_bps"] = float(tbill_bps)
            cfg_hash = trial_log.compute_config_hash(cfg_dict)

            for strat in strategies_2x2.ALL_STRATEGIES:
                if strat not in net.columns:
                    continue
                m = _compute_return_metrics(net[strat], gross[strat], rf)
                strat_rb = rebal[rebal["strategy"] == strat]
                avg_turn = float(strat_rb["turnover"].mean()) if not strat_rb.empty else 0.0
                avg_cash = float(strat_rb["cash_weight"].mean()) if not strat_rb.empty else 0.0
                rows.append(
                    {
                        "window": win,
                        "scenario": f"risky_5bps_tbill_leg_{int(tbill_bps)}bps",
                        "cost_bps": 5.0,
                        "tbill_leg_cost_bps": float(tbill_bps),
                        "strategy": strat,
                        "category": strategies_2x2.STRATEGY_CATEGORIES[strat],
                        "avg_turnover": avg_turn,
                        "avg_cash_turnover": avg_cash_turn.get(strat, 0.0),
                        "avg_cash_weight": avg_cash,
                        **m,
                    }
                )
                if strat in CASH_ACTIVE_STRATEGIES:
                    trial_entries.append(
                        {
                            "window": win,
                            "strategy_id": f"{strat}__tbill_leg_{int(tbill_bps)}bps",
                            "category": "sensitivity",
                            "config_hash": cfg_hash,
                            "cost_bps": 5.0,
                            "execution_lag_days": int(cfg.execution_lag_days),
                            "no_trade_band_l1": float(cfg.no_trade_band_l1),
                            "parameter_notes": f"cost_sensitivity:risky=5.0bps,tbill_leg={tbill_bps:.1f}bps",
                            "net_cagr": m["net_cagr"],
                            "ann_vol": m["ann_vol"],
                            "cash_excess_sharpe": m["cash_excess_sharpe"],
                            "daily_sharpe_excess": m["daily_sharpe_excess"],
                            "max_drawdown": m["max_drawdown"],
                            "cvar_5pct": m["cvar_5pct_daily"],
                            "avg_turnover": avg_turn + avg_cash_turn.get(strat, 0.0),
                        }
                    )

    return pd.DataFrame(rows), trial_entries


def _execute_baseline_and_passive_task(task: dict[str, Any]) -> dict[str, Any]:
    """Run baseline core 2x2 + benchmarks + passive_30_20_50 for exact drifted weights & cash turnover."""

    warnings.filterwarnings("ignore", category=FutureWarning)
    win = str(task["window"])
    cfg = BacktestConfig.from_yaml(Path(task["config_path"]))
    ret_df, cash_s = experiment_io.load_window_market_data(cfg)

    strategies = strategies_2x2.build_2x2_strategies(include_benchmarks=True)
    strategies["passive_30_20_50"] = strategies_2x2.passive_30_20_50_strategy

    art = backtest.run_rolling_backtest(ret_df, strategies, cfg, cash_returns=cash_s)
    art["rebalance_results"] = experiment_io.enrich_rebalance_results(
        art["rebalance_results"], art["weights_history"]
    )
    art_sliced = _slice_canonical_apr_2007(art) if task.get("apr_slice", False) else art

    max_daily_drifted: dict[str, float] = {}
    for strat in strategies_2x2.CORE_2X2_STRATEGIES:
        dw_df = art_sliced["daily_weights_history"][strat]
        risky_cols = [c for c in dw_df.columns if c != "CASH"]
        max_daily_drifted[strat] = float(dw_df[risky_cols].max().max()) if risky_cols else 0.0

    # Extract exact engine-computed drifted cash_turnover table for all 8 baseline strategies
    rb_slice = art_sliced["rebalance_results"]
    cash_turn_df = rb_slice[["strategy", "cash_weight", "pre_trade_cash_weight", "cash_turnover"]].copy()

    # Extract passive_30_20_50 daily returns & rebalance metrics
    p_net = art_sliced["daily_returns"]["passive_30_20_50"].dropna()
    p_gross = art_sliced["gross_daily_returns"]["passive_30_20_50"].dropna()
    p_rb = rb_slice[rb_slice["strategy"] == "passive_30_20_50"]
    p_w = art_sliced["weights_history"]["passive_30_20_50"]
    p_dw = art_sliced["daily_weights_history"]["passive_30_20_50"]
    p_risky_cols = [c for c in p_dw.columns if c != "CASH"]

    p_metrics = _compute_return_metrics(p_net, p_gross, cash_s)
    p_avg_turn = float(p_rb["turnover"].mean()) if not p_rb.empty else 0.0
    p_avg_cash = float(p_rb["cash_weight"].mean()) if not p_rb.empty else 0.0
    p_max_post = float(p_w.max().max()) if not p_w.empty else 0.0
    p_max_drifted = float(p_dw[p_risky_cols].max().max()) if p_risky_cols else 0.0

    cfg_hash = trial_log.compute_config_hash(
        {
            "config": cfg.to_dict(),
            "strategy": "passive_30_20_50",
            "weights": {"SPY": 0.30, "IEF": 0.20, "CASH": 0.50},
        }
    )
    passive_summary = {
        "window": win,
        "strategy": "passive_30_20_50",
        "category": "benchmark",
        "avg_turnover": p_avg_turn,
        "annualized_turnover": p_avg_turn * 12.0,
        "avg_cash_weight": p_avg_cash,
        "max_post_trade_weight": p_max_post,
        "max_daily_drifted_weight": p_max_drifted,
        **p_metrics,
    }
    passive_trial = {
        "window": win,
        "strategy_id": "passive_30_20_50",
        "category": "benchmark",
        "config_hash": cfg_hash,
        "cost_bps": float(cfg.transaction_cost_bps),
        "execution_lag_days": int(cfg.execution_lag_days),
        "no_trade_band_l1": float(cfg.no_trade_band_l1),
        "parameter_notes": "risk_matched_passive_control:30pct_SPY_20pct_IEF_50pct_TBill",
        "net_cagr": p_metrics["net_cagr"],
        "ann_vol": p_metrics["ann_vol"],
        "cash_excess_sharpe": p_metrics["cash_excess_sharpe"],
        "daily_sharpe_excess": p_metrics["daily_sharpe_excess"],
        "max_drawdown": p_metrics["max_drawdown"],
        "cvar_5pct": p_metrics["cvar_5pct_daily"],
        "avg_turnover": p_avg_turn,
    }
    return {
        "window": win,
        "max_daily_drifted": max_daily_drifted,
        "cash_turnover_df": cash_turn_df,
        "passive_daily_net": p_net,
        "passive_summary": passive_summary,
        "passive_trial": passive_trial,
    }


def _execute_perturbation_task(task: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker executing a single backtest perturbation scenario."""

    warnings.filterwarnings("ignore", category=FutureWarning)

    win = str(task["window"])
    cfg_path = Path(task["config_path"])
    cfg = BacktestConfig.from_yaml(cfg_path)

    for key, val in task.get("cfg_overrides", {}).items():
        setattr(cfg, key, val)

    ret_df, cash_s = experiment_io.load_window_market_data(cfg)

    strat_kwargs = dict(task.get("strategy_kwargs", {}))
    all_core = strategies_2x2.build_2x2_strategies(include_benchmarks=False, **strat_kwargs)
    selected_names = list(task["strategies"])
    strategies = {name: all_core[name] for name in selected_names}

    art = backtest.run_rolling_backtest(ret_df, strategies, cfg, cash_returns=cash_s)
    art["rebalance_results"] = experiment_io.enrich_rebalance_results(
        art["rebalance_results"], art["weights_history"]
    )
    if task.get("apr_slice", False):
        art_sliced = _slice_canonical_apr_2007(art)
        # Align proposed_weights_history too for execution-band diagnostics
        rb_start = art_sliced["rebalance_results"].index.min()
        proposed_hist = {
            k: v.loc[v.index >= rb_start].copy()
            for k, v in art["proposed_weights_history"].items()
        }
    else:
        art_sliced = art
        proposed_hist = art["proposed_weights_history"]

    daily_net = art_sliced["daily_returns"]
    daily_gross = art_sliced["gross_daily_returns"]
    rebal = art_sliced["rebalance_results"]
    weights_hist = art_sliced["weights_history"]
    daily_weights_hist = art_sliced["daily_weights_history"]

    cfg_hash_payload = {
        "config": cfg.to_dict(),
        "strategy_kwargs": strat_kwargs,
        "scenario": task["scenario"],
    }
    cfg_hash = trial_log.compute_config_hash(cfg_hash_payload)

    rows: list[dict[str, Any]] = []
    trial_entries: list[dict[str, Any]] = []

    for strat in selected_names:
        r_net = daily_net[strat].dropna()
        r_gross = daily_gross[strat].dropna()
        m = _compute_return_metrics(r_net, r_gross, cash_s)
        strat_rb = rebal[rebal["strategy"] == strat].sort_index()
        w_df = weights_hist.get(strat, pd.DataFrame())
        p_df = proposed_hist.get(strat, pd.DataFrame())
        dw_df = daily_weights_hist.get(strat, pd.DataFrame())

        avg_turn = float(strat_rb["turnover"].mean()) if not strat_rb.empty else 0.0
        avg_cash = float(strat_rb["cash_weight"].mean()) if not strat_rb.empty else 0.0
        skip_frac = (
            float(strat_rb["trade_skipped"].fillna(False).mean())
            if "trade_skipped" in strat_rb.columns and not strat_rb.empty
            else 0.0
        )
        eta_s = (
            pd.to_numeric(strat_rb["execution_eta"], errors="coerce").fillna(1.0)
            if "execution_eta" in strat_rb.columns and not strat_rb.empty
            else pd.Series(dtype=float)
        )
        partial_frac = float(((eta_s > 1e-6) & (eta_s < 1.0 - 1e-6)).mean()) if not eta_s.empty else 0.0
        max_single = float(w_df.max().max()) if not w_df.empty else 0.0
        if not dw_df.empty:
            risky_cols = [c for c in dw_df.columns if c != "CASH"]
            max_daily_drifted = float(dw_df[risky_cols].max().max()) if risky_cols else 0.0
        else:
            max_daily_drifted = max_single

        # Quantify delayed trend exits: trend target wanted higher cash than executed due to band
        delayed_count = 0
        shortfalls: list[float] = []
        if not p_df.empty and not w_df.empty:
            common_dt = p_df.index.intersection(w_df.index)
            for dt in common_dt:
                prop_cash = max(0.0, 1.0 - float(p_df.loc[dt].sum()))
                exec_cash = max(0.0, 1.0 - float(w_df.loc[dt].sum()))
                rb_row = strat_rb.loc[dt]
                if isinstance(rb_row, pd.DataFrame):
                    rb_row = rb_row.iloc[0]
                skipped = bool(rb_row.get("trade_skipped", False))
                eta_val = float(rb_row.get("execution_eta", 1.0))
                if (prop_cash - exec_cash) > 1e-4 and (skipped or eta_val < 1.0 - 1e-6):
                    delayed_count += 1
                    shortfalls.append(prop_cash - exec_cash)

        n_rebal = int(len(strat_rb))
        delayed_rate = float(delayed_count / n_rebal) if n_rebal > 0 else 0.0
        avg_shortfall = float(np.mean(shortfalls)) if shortfalls else 0.0

        row = {
            "window": win,
            "task_group": task["task_group"],
            "sensitivity_axis": task["sensitivity_axis"],
            "scenario": task["scenario"],
            "strategy": strat,
            "rebalance_count": n_rebal,
            "cost_bps": float(cfg.transaction_cost_bps),
            "execution_lag_days": int(cfg.execution_lag_days),
            "no_trade_band_l1": float(cfg.no_trade_band_l1),
            "full_rebalance_band_l1": float(cfg.full_rebalance_band_l1),
            "rebalance_freq": int(cfg.rebalance_freq),
            "trend_lookback_days": int(strat_kwargs.get("trend_lookback_days", 252)),
            "trend_skip_days": int(strat_kwargs.get("trend_skip_days", 0)),
            "budget_reference": str(strat_kwargs.get("budget_reference", "equal_weight")),
            "drmv_target_scale": float(
                strat_kwargs.get("drmv_target_scale", cfg.drmv_target_scale)
                if strat_kwargs.get("drmv_target_scale") is not None
                else cfg.drmv_target_scale
            ),
            "avg_turnover": avg_turn,
            "annualized_turnover": avg_turn * (252.0 / float(cfg.rebalance_freq)),
            "avg_cash_weight": avg_cash,
            "trade_skip_fraction": skip_frac,
            "partial_rebalance_fraction": partial_frac,
            "delayed_trend_exit_count": int(delayed_count),
            "delayed_trend_exit_rate": delayed_rate,
            "avg_cash_shortfall_on_delayed_exit": avg_shortfall,
            "max_single_asset_weight": max_single,
            "max_post_trade_weight": max_single,
            "max_daily_drifted_weight": max_daily_drifted,
            **m,
        }
        rows.append(row)

        if task.get("log_trial", True):
            trial_entries.append(
                {
                    "window": win,
                    "strategy_id": f"{strat}__{task['scenario']}",
                    "category": "sensitivity",
                    "config_hash": cfg_hash,
                    "cost_bps": float(cfg.transaction_cost_bps),
                    "execution_lag_days": int(cfg.execution_lag_days),
                    "no_trade_band_l1": float(cfg.no_trade_band_l1),
                    "parameter_notes": str(task["parameter_notes"]),
                    "net_cagr": m["net_cagr"],
                    "ann_vol": m["ann_vol"],
                    "cash_excess_sharpe": m["cash_excess_sharpe"],
                    "daily_sharpe_excess": m["daily_sharpe_excess"],
                    "max_drawdown": m["max_drawdown"],
                    "cvar_5pct": m["cvar_5pct_daily"],
                    "avg_turnover": avg_turn,
                }
            )

    return {"rows": rows, "trial_entries": trial_entries, "scenario": task["scenario"], "window": win}


def _build_baseline_reference_rows(
    phase3_dir: Path,
    baseline_max_daily_drifted: dict[str, dict[str, float]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract matched baseline rows from frozen Phase 3 summaries with actual daily drifted weights."""

    band_base_rows: list[dict[str, Any]] = []
    param_base_rows: list[dict[str, Any]] = []

    for win, meta in WINDOWS_META.items():
        summary = pd.read_csv(phase3_dir / meta["summary"]).set_index("strategy")
        drifted_map = baseline_max_daily_drifted.get(win, {}) if baseline_max_daily_drifted else {}
        for strat in strategies_2x2.CORE_2X2_STRATEGIES:
            r = summary.loc[strat]
            max_post = float(r["max_single_asset_weight"])
            max_drifted = float(drifted_map.get(strat, max_post))
            common = {
                "window": win,
                "strategy": strat,
                "rebalance_count": int(r["rebalance_count"]),
                "cost_bps": 5.0,
                "execution_lag_days": 1,
                "no_trade_band_l1": 0.0,
                "full_rebalance_band_l1": 0.0,
                "rebalance_freq": 21,
                "trend_lookback_days": 252,
                "trend_skip_days": 0,
                "budget_reference": "equal_weight",
                "drmv_target_scale": 0.50,
                "avg_turnover": float(r["average_turnover"]),
                "annualized_turnover": float(r["annualized_turnover"]),
                "avg_cash_weight": float(r["average_cash_weight"]),
                "trade_skip_fraction": float(r["trade_skip_fraction"]),
                "partial_rebalance_fraction": 0.0,
                "delayed_trend_exit_count": 0,
                "delayed_trend_exit_rate": 0.0,
                "avg_cash_shortfall_on_delayed_exit": 0.0,
                "max_single_asset_weight": max_post,
                "max_post_trade_weight": max_post,
                "max_daily_drifted_weight": max_drifted,
                "oos_days": int(r["oos_days"]),
                "net_cagr": float(r["net_cagr"]),
                "gross_cagr": float(r["gross_annualized_return"]),
                "annualized_cost_drag_bps": float(r["annualized_cost_drag_bps"]),
                "ann_vol": float(r["annualized_volatility"]),
                "cash_excess_sharpe": float(r["cash_excess_sharpe"]),
                "daily_sharpe_excess": float(r["daily_sharpe_excess"]),
                "max_drawdown": float(r["max_drawdown"]),
                "max_drawdown_recovery_days": (
                    float(r["max_drawdown_recovery_days"]) if pd.notna(r["max_drawdown_recovery_days"]) else float("nan")
                ),
                "calmar_ratio": float(r["calmar_ratio"]),
                "cvar_5pct_daily": float(r["cvar_5pct_daily"]),
                "cvar_5pct_21d": float(r["cvar_5pct_21d"]),
            }
            band_base_rows.append(
                {
                    **common,
                    "task_group": "execution_overlay",
                    "sensitivity_axis": "no_trade_band",
                    "scenario": "band_off_0.00_0.00_base",
                }
            )
            param_base_rows.append(
                {
                    **common,
                    "task_group": "parameter_and_lag",
                    "sensitivity_axis": "execution_lag",
                    "scenario": "lag_1d_base",
                }
            )
            param_base_rows.append(
                {
                    **common,
                    "task_group": "parameter_and_lag",
                    "sensitivity_axis": "rebalance_freq",
                    "scenario": "rebalance_21d_base",
                }
            )
            if strat.startswith("trend_12m_"):
                param_base_rows.append(
                    {
                        **common,
                        "task_group": "parameter_and_lag",
                        "sensitivity_axis": "trend_lookback",
                        "scenario": "lookback_252d_base",
                    }
                )
                param_base_rows.append(
                    {
                        **common,
                        "task_group": "parameter_and_lag",
                        "sensitivity_axis": "budget_reference",
                        "scenario": "budget_equal_weight_base",
                    }
                )
            if strat.endswith("_drmv"):
                param_base_rows.append(
                    {
                        **common,
                        "task_group": "parameter_and_lag",
                        "sensitivity_axis": "drmv_target_scale",
                        "scenario": "drmv_target_scale_0.50_base",
                    }
                )

    return band_base_rows, param_base_rows


def build_perturbation_tasks() -> list[dict[str, Any]]:
    """Construct the complete pre-registered perturbation task list across both windows."""

    tasks: list[dict[str, Any]] = []
    core = list(strategies_2x2.CORE_2X2_STRATEGIES)
    trend_only = ["trend_12m_capped_iv", "trend_12m_drmv"]
    drmv_only = ["always_eligible_drmv", "trend_12m_drmv"]

    for win, meta in WINDOWS_META.items():
        base_task = {
            "window": win,
            "config_path": str(meta["config_path"]),
            "apr_slice": bool(meta["apr_slice"]),
            "log_trial": True,
        }

        # 1. Execution overlay: no-trade bands on drifted holdings
        tasks.append(
            {
                **base_task,
                "task_group": "execution_overlay",
                "sensitivity_axis": "no_trade_band",
                "scenario": "band_tight_0.02_0.02",
                "strategies": core,
                "cfg_overrides": {"no_trade_band_l1": 0.02, "full_rebalance_band_l1": 0.02},
                "strategy_kwargs": {},
                "parameter_notes": "execution_overlay:no_trade_band_l1=0.02,full_rebalance_band_l1=0.02",
            }
        )
        tasks.append(
            {
                **base_task,
                "task_group": "execution_overlay",
                "sensitivity_axis": "no_trade_band",
                "scenario": "band_legacy_0.05_0.20",
                "strategies": core,
                "cfg_overrides": {"no_trade_band_l1": 0.05, "full_rebalance_band_l1": 0.20},
                "strategy_kwargs": {},
                "parameter_notes": "execution_overlay:no_trade_band_l1=0.05,full_rebalance_band_l1=0.20",
            }
        )

        # 2. Execution lag perturbations (2d, 5d vs 1d baseline)
        for lag in (2, 5):
            tasks.append(
                {
                    **base_task,
                    "task_group": "parameter_and_lag",
                    "sensitivity_axis": "execution_lag",
                    "scenario": f"lag_{lag}d",
                    "strategies": core,
                    "cfg_overrides": {"execution_lag_days": lag},
                    "strategy_kwargs": {},
                    "parameter_notes": f"execution_lag_days={lag}",
                }
            )

        # 3. Trend lookback & skip-month perturbations
        for scenario, lb, skip, note in (
            ("lookback_189d", 189, 0, "trend_lookback_days=189,trend_skip_days=0"),
            ("lookback_273d", 273, 0, "trend_lookback_days=273,trend_skip_days=0"),
            ("lookback_252d_skip_1m", 252, 21, "trend_lookback_days=252,trend_skip_days=21"),
            ("lookback_231d_skip_1m", 231, 21, "trend_lookback_days=231,trend_skip_days=21"),
        ):
            tasks.append(
                {
                    **base_task,
                    "task_group": "parameter_and_lag",
                    "sensitivity_axis": "trend_lookback",
                    "scenario": scenario,
                    "strategies": trend_only,
                    "cfg_overrides": {},
                    "strategy_kwargs": {"trend_lookback_days": lb, "trend_skip_days": skip},
                    "parameter_notes": note,
                }
            )

        # 4. Rebalance cadence (quarterly 63d vs monthly 21d)
        tasks.append(
            {
                **base_task,
                "task_group": "parameter_and_lag",
                "sensitivity_axis": "rebalance_freq",
                "scenario": "rebalance_63d_quarterly",
                "strategies": core,
                "cfg_overrides": {"rebalance_freq": 63},
                "strategy_kwargs": {},
                "parameter_notes": "rebalance_freq=63",
            }
        )

        # 5. Reference risk-budget rule (capped_iv vs equal_weight)
        tasks.append(
            {
                **base_task,
                "task_group": "parameter_and_lag",
                "sensitivity_axis": "budget_reference",
                "scenario": "budget_capped_iv",
                "strategies": trend_only,
                "cfg_overrides": {},
                "strategy_kwargs": {"budget_reference": "capped_iv"},
                "parameter_notes": "budget_reference=capped_iv",
            }
        )

        # 6. DRMV target_scale perturbations (0.35, 0.65 vs 0.50 base)
        for scale in (0.35, 0.65):
            tasks.append(
                {
                    **base_task,
                    "task_group": "parameter_and_lag",
                    "sensitivity_axis": "drmv_target_scale",
                    "scenario": f"drmv_target_scale_{scale:.2f}",
                    "strategies": drmv_only,
                    "cfg_overrides": {},
                    "strategy_kwargs": {"drmv_target_scale": scale},
                    "parameter_notes": f"drmv_target_scale={scale:.2f}",
                }
            )

    return tasks


def run_stress_windows_summary(
    phase3_dir: Path,
    cash_by_window: dict[str, pd.Series],
) -> pd.DataFrame:
    """Evaluate cumulative return, MDD, volatility, cash-excess Sharpe, and cash weight across stress regimes."""

    net_2016 = _read_indexed_csv(phase3_dir / WINDOWS_META["2016_2025"]["daily_net"])
    net_2007 = _read_indexed_csv(phase3_dir / WINDOWS_META["2007_2015_apr"]["daily_net"])
    rb_2016 = _read_indexed_csv(phase3_dir / WINDOWS_META["2016_2025"]["rebalance"])
    rb_2007 = _read_indexed_csv(phase3_dir / WINDOWS_META["2007_2015_apr"]["rebalance"])

    net_concat = pd.concat([net_2007, net_2016], axis=0).sort_index()
    net_concat = net_concat[~net_concat.index.duplicated(keep="last")]
    rb_concat = pd.concat([rb_2007, rb_2016], axis=0).sort_index()
    cash_concat = pd.concat([cash_by_window["2007_2015_apr"], cash_by_window["2016_2025"]], axis=0).sort_index()
    cash_concat = cash_concat[~cash_concat.index.duplicated(keep="last")]

    series_map = {
        "2016_2025": (net_2016, rb_2016, cash_by_window["2016_2025"]),
        "2007_2015_apr": (net_2007, rb_2007, cash_by_window["2007_2015_apr"]),
        "concat_2007_2025": (net_concat, rb_concat, cash_concat),
    }

    rows: list[dict[str, Any]] = []
    for spec in STRESS_WINDOWS:
        net_df, rb_df, rf = series_map[spec["source_window"]]
        start, end = spec["start_date"], spec["end_date"]
        seg = net_df.loc[start:end]
        rf_seg = rf.reindex(seg.index)
        rb_seg = rb_df.loc[(rb_df.index >= pd.Timestamp(start)) & (rb_df.index <= pd.Timestamp(end))]

        for strat in strategies_2x2.ALL_STRATEGIES:
            if strat not in seg.columns:
                continue
            r = seg[strat].dropna()
            if r.empty:
                continue
            cum_ret = float((1.0 + r).prod() - 1.0)
            ann_ret = float(backtest.annualized_return(r))
            ann_vol = float(backtest.annualized_volatility(r))
            ce_sr = float(backtest.cash_excess_sharpe(r, cash_returns=rf_seg))
            dd_info = backtest.max_drawdown_recovery_info(r)
            cvar_1d = float(backtest.cvar(r, alpha=0.05))
            strat_rb = rb_seg[rb_seg["strategy"] == strat]
            if strat_rb.empty:
                # Fall back to last rebalance on or before window start
                prior = rb_df[(rb_df["strategy"] == strat) & (rb_df.index <= pd.Timestamp(end))]
                avg_cash = float(prior["cash_weight"].iloc[-1]) if not prior.empty else float("nan")
            else:
                avg_cash = float(strat_rb["cash_weight"].mean())

            rows.append(
                {
                    "stress_window": spec["stress_window"],
                    "label": spec["label"],
                    "source_window": spec["source_window"],
                    "start_date": str(r.index.min().date()),
                    "end_date": str(r.index.max().date()),
                    "days": int(len(r)),
                    "strategy": strat,
                    "category": strategies_2x2.STRATEGY_CATEGORIES[strat],
                    "cum_return": cum_ret,
                    "ann_return": ann_ret,
                    "max_drawdown": float(dd_info["max_drawdown"]),
                    "ann_vol": ann_vol,
                    "cash_excess_sharpe": ce_sr,
                    "cvar_5pct_daily": cvar_1d,
                    "avg_cash_weight": avg_cash,
                }
            )

    return pd.DataFrame(rows)


def build_risk_matched_passive_table(
    phase3_dir: Path,
    passive_results: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Assemble side-by-side comparison of passive_30_20_50 against trend 2x2 and static_60_40."""

    compare_strats = ("passive_30_20_50", "trend_12m_drmv", "trend_12m_capped_iv", "static_60_40")
    stress_dates_by_win = {
        "2016_2025": {
            "covid": ("2020-02-19", "2020-03-23"),
            "rate2022": ("2022-01-03", "2022-10-12"),
        },
        "2007_2015_apr": {
            "gfc": ("2007-10-09", "2009-03-09"),
            "eurozone": ("2011-05-02", "2011-10-03"),
        },
    }

    rows: list[dict[str, Any]] = []
    for win, meta in WINDOWS_META.items():
        summary = pd.read_csv(phase3_dir / meta["summary"]).set_index("strategy")
        daily_net = _read_indexed_csv(phase3_dir / meta["daily_net"])
        p_info = passive_results[win]
        daily_with_p = daily_net.copy()
        daily_with_p["passive_30_20_50"] = p_info["passive_daily_net"].reindex(daily_with_p.index)

        for strat in compare_strats:
            if strat == "passive_30_20_50":
                ps = p_info["passive_summary"]
                row: dict[str, Any] = {
                    "window": win,
                    "strategy": strat,
                    "category": "benchmark",
                    "oos_days": int(ps["oos_days"]),
                    "net_cagr": float(ps["net_cagr"]),
                    "ann_vol": float(ps["ann_vol"]),
                    "cash_excess_sharpe": float(ps["cash_excess_sharpe"]),
                    "daily_sharpe_excess": float(ps["daily_sharpe_excess"]),
                    "max_drawdown": float(ps["max_drawdown"]),
                    "max_drawdown_recovery_days": float(ps["max_drawdown_recovery_days"]),
                    "calmar_ratio": float(ps["calmar_ratio"]),
                    "cvar_5pct_daily": float(ps["cvar_5pct_daily"]),
                    "cvar_5pct_21d": float(ps["cvar_5pct_21d"]),
                    "avg_cash_weight": float(ps["avg_cash_weight"]),
                    "avg_turnover": float(ps["avg_turnover"]),
                    "annualized_turnover": float(ps["annualized_turnover"]),
                }
            else:
                r = summary.loc[strat]
                row = {
                    "window": win,
                    "strategy": strat,
                    "category": str(r["category"]),
                    "oos_days": int(r["oos_days"]),
                    "net_cagr": float(r["net_cagr"]),
                    "ann_vol": float(r["annualized_volatility"]),
                    "cash_excess_sharpe": float(r["cash_excess_sharpe"]),
                    "daily_sharpe_excess": float(r["daily_sharpe_excess"]),
                    "max_drawdown": float(r["max_drawdown"]),
                    "max_drawdown_recovery_days": (
                        float(r["max_drawdown_recovery_days"]) if pd.notna(r["max_drawdown_recovery_days"]) else float("nan")
                    ),
                    "calmar_ratio": float(r["calmar_ratio"]),
                    "cvar_5pct_daily": float(r["cvar_5pct_daily"]),
                    "cvar_5pct_21d": float(r["cvar_5pct_21d"]),
                    "avg_cash_weight": float(r["average_cash_weight"]),
                    "avg_turnover": float(r["average_turnover"]),
                    "annualized_turnover": float(r["annualized_turnover"]),
                }

            # Add key stress-episode returns & drawdowns for direct risk-matched crisis comparison
            for ep_key in ("gfc", "eurozone", "covid", "rate2022"):
                if ep_key in stress_dates_by_win[win]:
                    s_dt, e_dt = stress_dates_by_win[win][ep_key]
                    seg = daily_with_p[strat].loc[s_dt:e_dt].dropna()
                    row[f"{ep_key}_cum_return"] = float((1.0 + seg).prod() - 1.0)
                    row[f"{ep_key}_mdd"] = float(backtest.max_drawdown_recovery_info(seg)["max_drawdown"])
                else:
                    row[f"{ep_key}_cum_return"] = float("nan")
                    row[f"{ep_key}_mdd"] = float("nan")
            rows.append(row)

    return pd.DataFrame(rows)


def run_paired_bootstrap_inference(
    phase3_dir: Path,
    cash_by_window: dict[str, pd.Series],
    passive_daily_by_window: dict[str, pd.Series] | None = None,
    n_boot: int = 2000,
    avg_block: float = 21.0,
    seed: int = 7,
) -> pd.DataFrame:
    """Run paired stationary block bootstrap & JKM tests on matched dates for both windows."""

    all_rows: list[dict[str, Any]] = []
    for win, meta in WINDOWS_META.items():
        daily_net = _read_indexed_csv(phase3_dir / meta["daily_net"])
        if passive_daily_by_window and win in passive_daily_by_window:
            daily_net = daily_net.copy()
            daily_net["passive_30_20_50"] = passive_daily_by_window[win].reindex(daily_net.index)
        rf = cash_by_window[win].reindex(daily_net.index)

        pair_specs: list[tuple[str, str, str]] = []
        for cand in strategies_2x2.CORE_2X2_STRATEGIES:
            for bench in RISKY_BENCHMARKS:
                pair_specs.append((cand, bench, "vs_benchmark"))
        pair_specs.extend(WITHIN_2X2_PAIRS)
        if "passive_30_20_50" in daily_net.columns:
            pair_specs.append(("trend_12m_drmv", "passive_30_20_50", "vs_risk_matched_passive"))
            pair_specs.append(("trend_12m_capped_iv", "passive_30_20_50", "vs_risk_matched_passive"))

        for cand, bench, group in pair_specs:
            boot_df = evaluation.paired_bootstrap_metrics_test(
                daily_returns=daily_net,
                candidates=[cand],
                benchmarks=[bench],
                cash_returns=rf,
                n_boot=n_boot,
                avg_block=avg_block,
                seed=seed,
                ci=0.95,
            )
            jkm = evaluation.jobson_korkie_memmel_test(
                daily_net[cand], daily_net[bench], cash_returns=rf
            )
            row = boot_df.iloc[0].to_dict()
            row["window"] = win
            row["comparison_group"] = group
            row["n_boot"] = int(n_boot)
            row["avg_block"] = float(avg_block)
            row["seed"] = int(seed)
            row["jkm_sr_diff_annualized"] = float(jkm["sr_diff_annualized"])
            row["jkm_z_stat"] = float(jkm["z_stat"])
            row["jkm_p_value"] = float(jkm["p_value"])
            all_rows.append(row)

    ordered_cols = [
        "window",
        "comparison_group",
        "candidate",
        "benchmark",
        "matched_days",
        "n_boot",
        "avg_block",
        "seed",
        "cagr_diff",
        "cagr_diff_ci_lo",
        "cagr_diff_ci_hi",
        "cagr_diff_p_value",
        "mdd_diff",
        "mdd_diff_ci_lo",
        "mdd_diff_ci_hi",
        "mdd_diff_p_value",
        "sharpe_diff",
        "sharpe_diff_ci_lo",
        "sharpe_diff_ci_hi",
        "sharpe_diff_p_value",
        "jkm_sr_diff_annualized",
        "jkm_z_stat",
        "jkm_p_value",
    ]
    return pd.DataFrame(all_rows)[ordered_cols]


def run_deflated_sharpe_summary(
    phase3_dir: Path,
    cash_by_window: dict[str, pd.Series],
    full_trial_log_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute PSR (vs 0) and DSR using full logged trial count N (and per-window N_win)."""

    total_n = int(len(full_trial_log_df))
    full_daily_srs = pd.to_numeric(full_trial_log_df["daily_sharpe_excess"], errors="coerce").dropna()

    rows: list[dict[str, Any]] = []
    for win, meta in WINDOWS_META.items():
        daily_net = _read_indexed_csv(phase3_dir / meta["daily_net"])
        rf = cash_by_window[win].reindex(daily_net.index)

        win_trials = full_trial_log_df[full_trial_log_df["window"] == win]
        n_win = int(len(win_trials))
        win_daily_srs = pd.to_numeric(win_trials["daily_sharpe_excess"], errors="coerce").dropna()

        for strat in strategies_2x2.ALL_STRATEGIES:
            r = daily_net[strat].dropna()
            excess = evaluation.excess_returns(r, cash_returns=rf)
            ce_sr = float(backtest.cash_excess_sharpe(r, cash_returns=rf))
            daily_sr = float(evaluation.sharpe_daily(r, cash_returns=rf))
            is_zero = len(excess) < 2 or float(excess.std(ddof=1)) <= 1e-15
            skew_val = 0.0 if is_zero else float(sstats.skew(excess))
            kurt_val = 3.0 if is_zero else float(sstats.kurtosis(excess, fisher=False))

            psr0 = evaluation.probabilistic_sharpe_ratio(r, sr_benchmark_daily=0.0, cash_returns=rf)
            dsr_full = evaluation.deflated_sharpe_ratio(
                r,
                candidate_daily_sharpes=full_daily_srs,
                n_trials=total_n,
                cash_returns=rf,
            )
            dsr_win = evaluation.deflated_sharpe_ratio(
                r,
                candidate_daily_sharpes=win_daily_srs,
                n_trials=n_win,
                cash_returns=rf,
            )
            rows.append(
                {
                    "window": win,
                    "strategy": strat,
                    "category": strategies_2x2.STRATEGY_CATEGORIES[strat],
                    "n_obs": int(len(excess)),
                    "cash_excess_sharpe": ce_sr,
                    "daily_sharpe_excess": daily_sr,
                    "skew": skew_val,
                    "kurtosis": kurt_val,
                    "psr_vs_zero": float(psr0),
                    "n_trials": int(dsr_full["n_trials"]),
                    "sr0_daily": float(dsr_full["sr0_daily"]),
                    "sr0_annualized": float(dsr_full["sr0_annualized"]),
                    "dsr": float(dsr_full["dsr"]),
                    "n_trials_window": int(dsr_win["n_trials"]),
                    "sr0_annualized_window": float(dsr_win["sr0_annualized"]),
                    "dsr_window": float(dsr_win["dsr"]),
                }
            )
    return pd.DataFrame(rows)


def run_all_sensitivity_and_inference(
    phase3_dir: Path = DEFAULT_PHASE3_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    workers: int = 4,
) -> dict[str, Any]:
    """Run the full Ticket #7 sensitivity, stress-window, bootstrap, and DSR suite."""

    t0 = time.perf_counter()
    run_ts = trial_log.utc_now_iso()
    manifest = experiment_io.verify_frozen_manifest(manifest_path)

    cfg_by_window: dict[str, BacktestConfig] = {}
    cash_by_window: dict[str, pd.Series] = {}
    for win, meta in WINDOWS_META.items():
        cfg = BacktestConfig.from_yaml(meta["config_path"])
        cfg_by_window[win] = cfg
        _, cash_s = experiment_io.load_window_market_data(cfg)
        cash_by_window[win] = cash_s

    # 0. Baseline daily drifted weights, exact drifted cash-leg turnover, & risk-matched passive_30_20_50
    baseline_tasks = [
        {
            "window": win,
            "config_path": str(meta["config_path"]),
            "apr_slice": bool(meta["apr_slice"]),
        }
        for win, meta in WINDOWS_META.items()
    ]
    baseline_results_by_win: dict[str, dict[str, Any]] = {}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(baseline_tasks))) as pool:
            for res in pool.map(_execute_baseline_and_passive_task, baseline_tasks):
                baseline_results_by_win[res["window"]] = res
    else:
        for task in baseline_tasks:
            res = _execute_baseline_and_passive_task(task)
            baseline_results_by_win[res["window"]] = res

    baseline_max_daily_drifted = {
        win: res["max_daily_drifted"] for win, res in baseline_results_by_win.items()
    }
    baseline_cash_turnover = {
        win: res["cash_turnover_df"] for win, res in baseline_results_by_win.items()
    }
    passive_daily_by_window = {
        win: res["passive_daily_net"] for win, res in baseline_results_by_win.items()
    }
    passive_trials = [res["passive_trial"] for res in baseline_results_by_win.values()]

    # 1. Cost & slippage sensitivity (0-50 bps + drifted BIL T-bill leg cost check)
    cost_df, cost_trials = run_cost_slippage_sensitivity(
        phase3_dir,
        cash_by_window,
        cfg_by_window,
        baseline_cash_turnover_by_window=baseline_cash_turnover,
    )

    # 2. Backtest perturbations: no-trade band overlays + lag/lookback/cadence/budget/target_scale
    tasks = build_perturbation_tasks()
    perturbation_rows: list[dict[str, Any]] = []
    perturbation_trials: list[dict[str, Any]] = []

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_execute_perturbation_task, task): task for task in tasks}
            for fut in as_completed(futures):
                res = fut.result()
                perturbation_rows.extend(res["rows"])
                perturbation_trials.extend(res["trial_entries"])
    else:
        for task in tasks:
            res = _execute_perturbation_task(task)
            perturbation_rows.extend(res["rows"])
            perturbation_trials.extend(res["trial_entries"])

    band_base_rows, param_base_rows = _build_baseline_reference_rows(
        phase3_dir,
        baseline_max_daily_drifted=baseline_max_daily_drifted,
    )
    band_rows = band_base_rows + [r for r in perturbation_rows if r["task_group"] == "execution_overlay"]
    param_rows = param_base_rows + [r for r in perturbation_rows if r["task_group"] == "parameter_and_lag"]

    band_df = pd.DataFrame(band_rows).sort_values(
        ["window", "strategy", "no_trade_band_l1", "full_rebalance_band_l1"]
    ).reset_index(drop=True)
    param_df = pd.DataFrame(param_rows).sort_values(
        ["window", "sensitivity_axis", "strategy", "scenario"]
    ).reset_index(drop=True)

    # 3. Prespecified historical stress windows
    stress_df = run_stress_windows_summary(phase3_dir, cash_by_window)

    # 3b. Comparable ex-ante risk passive benchmark (passive_30_20_50)
    risk_matched_df = build_risk_matched_passive_table(phase3_dir, baseline_results_by_win)

    # 4. Paired stationary block bootstrap & JKM inference (including vs passive_30_20_50)
    bootstrap_df = run_paired_bootstrap_inference(
        phase3_dir,
        cash_by_window,
        passive_daily_by_window=passive_daily_by_window,
        n_boot=2000,
        avg_block=21.0,
        seed=7,
    )

    # 5. Complete auditable trial log (Phase 1 audit + Phase 3 core 2x2 + Phase 3 sensitivity)
    # Filter out any prior phase3_sensitivity rows so re-running is strictly idempotent.
    base_trials = pd.read_csv(phase3_dir / "trial_log.csv")
    base_trials = trial_log.records_to_dataframe(base_trials)
    base_trials = base_trials[base_trials["phase"] != "phase3_sensitivity"].reset_index(drop=True)

    # Deterministic sort of new trials before assigning sequential IDs
    raw_new_trials = cost_trials + perturbation_trials + passive_trials
    raw_new_trials.sort(key=lambda r: (r["window"], r["parameter_notes"], r["strategy_id"]))
    new_records: list[dict[str, Any]] = []
    seq_by_win: dict[str, int] = {}
    for entry in raw_new_trials:
        win = str(entry["window"])
        seq_by_win[win] = seq_by_win.get(win, 0) + 1
        new_records.append(
            trial_log.build_trial_record(
                trial_id=f"P3S-{win}-{seq_by_win[win]:04d}",
                timestamp_utc=run_ts,
                ticket="#7",
                phase="phase3_sensitivity",
                **entry,
            )
        )
    new_trials_df = trial_log.records_to_dataframe(new_records)
    full_trials_df = pd.concat([base_trials, new_trials_df], ignore_index=True)

    # 6. Deflated Sharpe Ratio using the COMPLETE full_trial_log trial count N
    dsr_df = run_deflated_sharpe_summary(phase3_dir, cash_by_window, full_trials_df)

    # Save all tracked CSV & metadata artifacts and synchronize phase3_2x2/trial_log.{csv,jsonl}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cost_df.to_csv(out / "cost_slippage_sensitivity.csv", index=False)
    band_df.to_csv(out / "execution_overlay_no_trade_band.csv", index=False)
    param_df.to_csv(out / "parameter_and_lag_sensitivity.csv", index=False)
    stress_df.to_csv(out / "stress_windows_summary.csv", index=False)
    risk_matched_df.to_csv(out / "risk_matched_passive_benchmark.csv", index=False)
    bootstrap_df.to_csv(out / "paired_bootstrap_inference.csv", index=False)
    trial_log.save_trial_log(
        full_trials_df,
        csv_path=out / "full_trial_log.csv",
        jsonl_path=out / "full_trial_log.jsonl",
    )
    trial_log.save_trial_log(
        full_trials_df,
        csv_path=phase3_dir / "trial_log.csv",
        jsonl_path=phase3_dir / "trial_log.jsonl",
    )
    dsr_df.to_csv(out / "deflated_sharpe_summary.csv", index=False)

    elapsed = time.perf_counter() - t0
    metadata = {
        "run_timestamp_utc": run_ts,
        "ticket": "#7",
        "command": "python scripts/run_phase3_sensitivity_and_inference.py",
        "elapsed_seconds": round(elapsed, 2),
        "bootstrap_settings": {"n_boot": 2000, "avg_block": 21.0, "seed": 7, "ci": 0.95},
        "dataset_checksums_verified": {
            fname: meta["sha256"] for fname, meta in manifest["files"].items()
        },
        "trial_counts": {
            "total_trials": int(len(full_trials_df)),
            "phase1_audit_trials": int((full_trials_df["phase"] == "phase1_audit").sum()),
            "phase3_2x2_trials": int((full_trials_df["phase"] == "phase3_2x2").sum()),
            "phase3_sensitivity_trials": int((full_trials_df["phase"] == "phase3_sensitivity").sum()),
            "trials_2016_2025": int((full_trials_df["window"] == "2016_2025").sum()),
            "trials_2007_2015_apr": int((full_trials_df["window"] == "2007_2015_apr").sum()),
        },
        "output_row_counts": {
            "cost_slippage_sensitivity.csv": int(len(cost_df)),
            "execution_overlay_no_trade_band.csv": int(len(band_df)),
            "parameter_and_lag_sensitivity.csv": int(len(param_df)),
            "stress_windows_summary.csv": int(len(stress_df)),
            "risk_matched_passive_benchmark.csv": int(len(risk_matched_df)),
            "paired_bootstrap_inference.csv": int(len(bootstrap_df)),
            "deflated_sharpe_summary.csv": int(len(dsr_df)),
            "full_trial_log.csv": int(len(full_trials_df)),
        },
    }
    (out / "sensitivity_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    return {
        "cost_slippage_sensitivity": cost_df,
        "execution_overlay_no_trade_band": band_df,
        "parameter_and_lag_sensitivity": param_df,
        "stress_windows_summary": stress_df,
        "risk_matched_passive_benchmark": risk_matched_df,
        "paired_bootstrap_inference": bootstrap_df,
        "deflated_sharpe_summary": dsr_df,
        "full_trial_log": full_trials_df,
        "metadata": metadata,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 sensitivity battery & statistical inference.")
    parser.add_argument("--phase3-dir", type=Path, default=DEFAULT_PHASE3_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    res = run_all_sensitivity_and_inference(
        phase3_dir=args.phase3_dir,
        output_dir=args.output_dir,
        workers=args.workers,
    )
    meta = res["metadata"]
    print(f"Phase 3 sensitivity & inference complete in {meta['elapsed_seconds']}s.")
    print(f"Total logged trials in full_trial_log.csv: {meta['trial_counts']['total_trials']}")
    for fname, count in meta["output_row_counts"].items():
        print(f"  - {fname}: {count} rows")


if __name__ == "__main__":
    main()
