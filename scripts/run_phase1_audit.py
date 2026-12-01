from __future__ import annotations

import hashlib
import json
import sys
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from scripts import run_backtest  # noqa: E402
from src import backtest, data, evaluation  # noqa: E402
from src.config import BacktestConfig  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*A date index has been provided.*")
warnings.filterwarnings("ignore", message=".*Maximum Likelihood optimization failed.*")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_tbill_cache(
    tbill_path: Path,
    start: str = "2011-12-01",
    end: str = "2025-12-31",
) -> tuple[pd.Series, str]:
    """Load or download 2012-2025 3M T-bill bank-discount yield (%) and record provenance."""

    meta_path = tbill_path.with_suffix(".source.json")
    if tbill_path.exists():
        series = data.load_or_download_tbill_series(
            cash_data_path=tbill_path,
            series_id="DTB3",
            start=start,
            end=end,
            refresh=False,
        )
        source_label = "cached_tbill_parquet"
        if meta_path.exists():
            source_label = json.loads(meta_path.read_text(encoding="utf-8")).get("source", source_label)
        return series, source_label

    source_label = "FRED DTB3 (3-Month Treasury Bill Secondary Market Rate, Discount Basis)"
    try:
        series = data.download_fred_series(
            series_id="DTB3",
            start=start,
            end=end,
            timeout=15,
            max_retries=2,
        )
        tbill_path.parent.mkdir(parents=True, exist_ok=True)
        series.to_frame(name="DTB3").to_parquet(tbill_path)
    except Exception as fred_exc:
        source_label = (
            f"Yahoo Finance ^IRX (13-Week Treasury Bill bank-discount yield fallback; "
            f"FRED DTB3 error: {type(fred_exc).__name__})"
        )
        series = data.load_or_download_tbill_series(
            cash_data_path=tbill_path,
            series_id="DTB3",
            start=start,
            end=end,
            refresh=True,
            timeout=20,
            max_retries=3,
            fallback_yahoo_ticker="^IRX",
        )

    return series, source_label


def _make_static_strategy(weight_map: dict[str, float]) -> backtest.StrategyFunction:
    def _strategy(train_returns, val_returns, previous_weights, config):
        w = pd.Series(0.0, index=train_returns.columns, name="weight", dtype=float)
        for ticker, weight in weight_map.items():
            if ticker in w.index:
                w.loc[ticker] = float(weight)
        forecast_vol = float((train_returns @ w).std() * np.sqrt(252)) if float(w.sum()) > 0 else 0.0
        exp_ret = float(train_returns.mean() @ w) if float(w.sum()) > 0 else 0.0
        return {
            "weights": w,
            "status": "static",
            "objective_value": np.nan,
            "forecast_vol": forecast_vol,
            "expected_return": exp_ret,
        }

    return _strategy


def _max_single_asset_weights(weights_history: dict[str, pd.DataFrame]) -> pd.Series:
    return pd.Series(
        {name: float(frame.max().max()) for name, frame in weights_history.items()},
        name="max_single_asset_weight",
    )


def _format_ablation_frame(
    step_name: str,
    summary: pd.DataFrame,
    weights_history: dict[str, pd.DataFrame],
    daily_returns: pd.DataFrame,
    cash_returns: pd.Series,
) -> pd.DataFrame:
    df = summary.copy()
    df["max_single_asset_weight"] = _max_single_asset_weights(weights_history).reindex(df.index)
    df["raw_geometric_sharpe"] = [
        backtest.sharpe_ratio(daily_returns[s].dropna()) for s in df.index
    ]
    df["dated_cash_excess_sharpe"] = [
        backtest.cash_excess_sharpe(daily_returns[s].dropna(), cash_returns=cash_returns)
        for s in df.index
    ]
    df = df.reset_index()
    df.insert(0, "step", step_name)
    return df


def compare_legacy_to_saved(
    reproduced: pd.DataFrame,
    saved_path: Path,
) -> pd.DataFrame:
    saved = pd.read_csv(saved_path, index_col=0)
    shared_cols = [c for c in saved.columns if c in reproduced.columns]
    shared_strats = [s for s in saved.index if s in reproduced.index]

    rows: list[dict[str, Any]] = []
    for strat in shared_strats:
        s_saved = pd.to_numeric(saved.loc[strat, shared_cols], errors="coerce")
        s_repro = pd.to_numeric(reproduced.loc[strat, shared_cols], errors="coerce")
        both_na = s_saved.isna() & s_repro.isna()
        diff = (s_saved - s_repro).abs().mask(both_na, 0.0)
        worst_metric = str(diff.idxmax())
        max_diff = float(diff.max())
        ann_ret_diff = float(abs(saved.loc[strat, "annualized_return"] - reproduced.loc[strat, "annualized_return"]))
        sharpe_diff = float(abs(saved.loc[strat, "sharpe_ratio"] - reproduced.loc[strat, "sharpe_ratio"]))
        mdd_diff = float(abs(saved.loc[strat, "max_drawdown"] - reproduced.loc[strat, "max_drawdown"]))
        skip_diff = float(abs(saved.loc[strat, "trade_skip_fraction"] - reproduced.loc[strat, "trade_skip_fraction"]))
        rows.append(
            {
                "strategy": strat,
                "ann_return_saved": float(saved.loc[strat, "annualized_return"]),
                "ann_return_reproduced": float(reproduced.loc[strat, "annualized_return"]),
                "ann_return_abs_diff": ann_ret_diff,
                "sharpe_saved": float(saved.loc[strat, "sharpe_ratio"]),
                "sharpe_reproduced": float(reproduced.loc[strat, "sharpe_ratio"]),
                "sharpe_abs_diff": sharpe_diff,
                "max_drawdown_saved": float(saved.loc[strat, "max_drawdown"]),
                "max_drawdown_reproduced": float(reproduced.loc[strat, "max_drawdown"]),
                "max_drawdown_abs_diff": mdd_diff,
                "trade_skip_saved": float(saved.loc[strat, "trade_skip_fraction"]),
                "trade_skip_reproduced": float(reproduced.loc[strat, "trade_skip_fraction"]),
                "trade_skip_abs_diff": skip_diff,
                "max_abs_diff": max_diff,
                "worst_metric": worst_metric,
                "all_metrics_within_1e4": bool(max_diff < 1e-4),
                "core_return_dd_within_1e4": bool(ann_ret_diff < 1e-4 and mdd_diff < 1e-4),
            }
        )
    return pd.DataFrame(rows).sort_values("max_abs_diff", ascending=False).reset_index(drop=True)


def run_phase1_audit() -> dict[str, Any]:
    audit_dir = PROJECT_ROOT / "results" / "phase1_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    legacy_cfg = BacktestConfig.from_yaml(PROJECT_ROOT / "configs" / "legacy_2016_2025.yaml")
    audited_cfg = BacktestConfig.from_yaml(PROJECT_ROOT / "configs" / "audited_2016_2025.yaml")

    raw_prices_path = PROJECT_ROOT / legacy_cfg.raw_data_path
    universe = data.DEFAULT_UNIVERSE[: legacy_cfg.target_universe_size]
    prices_raw = data.load_or_download_price_data(
        tickers=universe,
        start=legacy_cfg.start_date,
        end=legacy_cfg.end_date,
        raw_data_path=raw_prices_path,
        auto_adjust=True,
        progress=False,
        refresh=False,
    )
    prices = data.clean_price_panel(prices_raw, max_missing_frac=0.05, forward_fill_limit=3)
    bundle = data.compute_returns(prices)
    dq = data.build_data_quality_report(prices, bundle.simple_returns, top_n_moves=10)

    # Load or download dated 2012-2025 T-bill series
    tbill_path = PROJECT_ROOT / (audited_cfg.cash_data_path or "data/tbill_2012_2025.parquet")
    tbill_yields, tbill_source = ensure_tbill_cache(
        tbill_path=tbill_path,
        start="2011-12-01",
        end="2025-12-31",
    )
    cash_returns = data.convert_tbill_discount_to_daily_return(
        tbill_yields,
        trading_dates=bundle.simple_returns.index,
    )

    # Optional cross-check of BIL ETF total return vs T-bill proxy over 2016-2025
    bil_crosscheck: dict[str, Any] = {}
    try:
        bil_prices = data._download_yahoo_v8_chart_prices(
            tickers=["BIL"],
            start="2015-12-20",
            end="2025-12-31",
            auto_adjust=True,
            timeout=15,
            max_retries=2,
        )
        bil_ret = bil_prices["BIL"].pct_change().dropna()
        common_bil = bil_ret.index.intersection(cash_returns.loc["2016-01-08":"2025-12-30"].index)
        bil_cagr = backtest.annualized_return(bil_ret.loc[common_bil])
        tbill_cagr_matched = backtest.annualized_return(cash_returns.loc[common_bil])
        bil_crosscheck = {
            "matched_days": int(len(common_bil)),
            "bil_etf_ann_return": float(bil_cagr),
            "tbill_proxy_ann_return": float(tbill_cagr_matched),
            "spread_bps_per_year": float((tbill_cagr_matched - bil_cagr) * 10_000.0),
        }
    except Exception as exc:
        bil_crosscheck = {"error": f"{type(exc).__name__}: {exc}"}

    strategies = run_backtest.build_default_strategies()

    # ------------------------------------------------------------------
    # Step 0: Exact Legacy Reproduction
    # ------------------------------------------------------------------
    print("[Phase 1] Running Step 0: exact legacy reproduction (12 strategies)...", flush=True)
    legacy_artifacts = backtest.run_rolling_backtest(
        bundle.simple_returns,
        strategies,
        legacy_cfg,
        cash_returns=None,
    )
    legacy_summary = backtest.summarize_backtest(
        daily_returns=legacy_artifacts["daily_returns"],
        gross_daily_returns=legacy_artifacts["gross_daily_returns"],
        weights_history=legacy_artifacts["weights_history"],
        rebalance_results=legacy_artifacts["rebalance_results"],
        cash_returns=None,
    )
    legacy_summary.to_csv(audit_dir / "legacy_reproduced_summary.csv")

    saved_summary_path = PROJECT_ROOT / "outputs" / "cli_run" / "summary.csv"
    diff_table = compare_legacy_to_saved(legacy_summary, saved_summary_path)
    diff_table.to_csv(audit_dir / "legacy_reproduction_diff.csv", index=False)
    max_legacy_diff = float(diff_table["max_abs_diff"].max())
    non_hmm_mask = ~diff_table["strategy"].str.endswith("_hmm")
    max_non_hmm_diff = float(diff_table.loc[non_hmm_mask, "max_abs_diff"].max())
    max_ann_ret_diff = float(diff_table["ann_return_abs_diff"].max())
    max_mdd_diff = float(diff_table["max_drawdown_abs_diff"].max())
    print(
        f"[Phase 1] Legacy diff summary: non-HMM max={max_non_hmm_diff:.3e}, "
        f"all-12 ann_ret max={max_ann_ret_diff:.3e}, mdd max={max_mdd_diff:.3e}, "
        f"overall max (HMM 1/120 threshold flip)={max_legacy_diff:.3e}",
        flush=True,
    )
    if max_non_hmm_diff >= 1e-4 or max_ann_ret_diff >= 1e-4 or max_mdd_diff >= 1e-4:
        raise RuntimeError(
            f"Legacy reproduction diverged unexpectedly. Diffs:\n{diff_table.to_string(index=False)}"
        )

    # Check saved sample_mean_variance weights
    saved_mv_w = pd.read_csv(PROJECT_ROOT / "outputs" / "cli_run" / "weights_sample_mean_variance.csv", index_col=0)
    saved_mv_w.index = pd.to_datetime(saved_mv_w.index)
    repro_mv_w = legacy_artifacts["weights_history"]["sample_mean_variance"][saved_mv_w.columns]
    mv_weight_max_diff = float((saved_mv_w - repro_mv_w).abs().max().max())
    mv_unique_rows = int(repro_mv_w.round(8).drop_duplicates().shape[0])

    # ------------------------------------------------------------------
    # Step 1: Unified 25% Cap Only (Legacy Engine)
    # ------------------------------------------------------------------
    print("[Phase 1] Running Step 1: unified 25% cap on sample_mean_variance & inverse_vol (legacy engine)...", flush=True)
    step1_cfg = replace(legacy_cfg, sample_mv_upper_bound=0.25, cap_inverse_vol=True)
    changed_strats = {
        "sample_mean_variance": strategies["sample_mean_variance"],
        "inverse_vol": strategies["inverse_vol"],
    }
    step1_changed = backtest.run_rolling_backtest(
        bundle.simple_returns,
        changed_strats,
        step1_cfg,
        cash_returns=None,
    )
    step1_daily = legacy_artifacts["daily_returns"].copy()
    step1_gross = legacy_artifacts["gross_daily_returns"].copy()
    step1_weights = dict(legacy_artifacts["weights_history"])
    step1_rb = legacy_artifacts["rebalance_results"].copy()
    step1_rb = step1_rb[~step1_rb["strategy"].isin(changed_strats.keys())]
    step1_rb = pd.concat([step1_rb, step1_changed["rebalance_results"]], axis=0).sort_index()
    for name in changed_strats:
        step1_daily[name] = step1_changed["daily_returns"][name]
        step1_gross[name] = step1_changed["gross_daily_returns"][name]
        step1_weights[name] = step1_changed["weights_history"][name]
    step1_summary = backtest.summarize_backtest(
        daily_returns=step1_daily,
        gross_daily_returns=step1_gross,
        weights_history=step1_weights,
        rebalance_results=step1_rb,
        cash_returns=None,
    )

    # ------------------------------------------------------------------
    # Step 2: Realistic Drifted Weights + 1-Day Lag + Old No-Trade Band ON (0.05 / 0.20)
    # ------------------------------------------------------------------
    print("[Phase 1] Running Step 2: drifted realistic engine with no_trade_band_l1=0.05 ON (12 strategies)...", flush=True)
    step2_cfg = replace(
        audited_cfg,
        no_trade_band_l1=0.05,
        full_rebalance_band_l1=0.20,
    )
    step2_artifacts = backtest.run_rolling_backtest(
        bundle.simple_returns,
        strategies,
        step2_cfg,
        cash_returns=cash_returns,
    )
    step2_summary_raw = backtest.summarize_backtest(
        daily_returns=step2_artifacts["daily_returns"],
        gross_daily_returns=step2_artifacts["gross_daily_returns"],
        weights_history=step2_artifacts["weights_history"],
        rebalance_results=step2_artifacts["rebalance_results"],
        cash_returns=None,
    )
    step2_summary_cash = backtest.summarize_backtest(
        daily_returns=step2_artifacts["daily_returns"],
        gross_daily_returns=step2_artifacts["gross_daily_returns"],
        weights_history=step2_artifacts["weights_history"],
        rebalance_results=step2_artifacts["rebalance_results"],
        cash_returns=cash_returns,
    )
    step2_summary_cash["max_single_asset_weight"] = _max_single_asset_weights(
        step2_artifacts["weights_history"]
    ).reindex(step2_summary_cash.index)
    step2_summary_cash.to_csv(audit_dir / "audited_equal_footing_band_on_summary.csv")

    # ------------------------------------------------------------------
    # Step 3 & Step 4: Full Realistic Audited Equal-Footing (Band OFF + Cash-Excess Sharpe)
    # ------------------------------------------------------------------
    print("[Phase 1] Running Step 3 & 4: full audited equal-footing realistic engine (band OFF, 12 strategies)...", flush=True)
    audited_artifacts = backtest.run_rolling_backtest(
        bundle.simple_returns,
        strategies,
        audited_cfg,
        cash_returns=cash_returns,
    )
    max_cash_w = float(audited_artifacts["rebalance_results"]["cash_weight"].max())
    if max_cash_w > 1e-8:
        raise RuntimeError(f"Expected 0 cash weight for fully invested baseline suite, got {max_cash_w:.3e}")

    step3_summary_raw = backtest.summarize_backtest(
        daily_returns=audited_artifacts["daily_returns"],
        gross_daily_returns=audited_artifacts["gross_daily_returns"],
        weights_history=audited_artifacts["weights_history"],
        rebalance_results=audited_artifacts["rebalance_results"],
        cash_returns=None,
    )
    audited_summary = backtest.summarize_backtest(
        daily_returns=audited_artifacts["daily_returns"],
        gross_daily_returns=audited_artifacts["gross_daily_returns"],
        weights_history=audited_artifacts["weights_history"],
        rebalance_results=audited_artifacts["rebalance_results"],
        cash_returns=cash_returns,
    )
    audited_summary["max_single_asset_weight"] = _max_single_asset_weights(
        audited_artifacts["weights_history"]
    ).reindex(audited_summary.index)
    audited_summary.to_csv(audit_dir / "audited_equal_footing_summary.csv")

    # Assemble 5-step ablation CSV
    ablation_df = pd.concat(
        [
            _format_ablation_frame(
                "step0_legacy",
                legacy_summary,
                legacy_artifacts["weights_history"],
                legacy_artifacts["daily_returns"],
                cash_returns,
            ),
            _format_ablation_frame(
                "step1_unified_25pct_cap",
                step1_summary,
                step1_weights,
                step1_daily,
                cash_returns,
            ),
            _format_ablation_frame(
                "step2_drifted_band_on",
                step2_summary_raw,
                step2_artifacts["weights_history"],
                step2_artifacts["daily_returns"],
                cash_returns,
            ),
            _format_ablation_frame(
                "step3_drifted_band_off",
                step3_summary_raw,
                audited_artifacts["weights_history"],
                audited_artifacts["daily_returns"],
                cash_returns,
            ),
            _format_ablation_frame(
                "step4_full_realistic_1d_lag_cash_sharpe",
                audited_summary,
                audited_artifacts["weights_history"],
                audited_artifacts["daily_returns"],
                cash_returns,
            ),
        ],
        ignore_index=True,
    )
    ablation_df.to_csv(audit_dir / "ablation_no_trade_band_and_cap.csv", index=False)

    # ------------------------------------------------------------------
    # Static SPY/QQQ Exposure Benchmark Comparison (Legacy vs Audited)
    # ------------------------------------------------------------------
    print("[Phase 1] Running static SPY/QQQ exposure benchmark comparison...", flush=True)
    static_strategies = {
        "static_35spy_35qqq_15vnq_15tlt": _make_static_strategy(
            {"SPY": 0.35, "QQQ": 0.35, "VNQ": 0.15, "TLT": 0.15}
        ),
        "static_35spy_35qqq_30ief": _make_static_strategy(
            {"SPY": 0.35, "QQQ": 0.35, "IEF": 0.30}
        ),
        "static_60spy_40ief": _make_static_strategy({"SPY": 0.60, "IEF": 0.40}),
        "static_100spy": _make_static_strategy({"SPY": 1.00}),
        "static_tbill_cash": _make_static_strategy({}),
    }

    static_legacy_strats = {
        "sample_mean_variance_legacy_35pct": strategies["sample_mean_variance"],
        "static_35spy_35qqq_15vnq_15tlt": static_strategies["static_35spy_35qqq_15vnq_15tlt"],
        "static_35spy_35qqq_30ief": static_strategies["static_35spy_35qqq_30ief"],
        "static_60spy_40ief": static_strategies["static_60spy_40ief"],
        "static_100spy": static_strategies["static_100spy"],
    }
    static_legacy_art = backtest.run_rolling_backtest(
        bundle.simple_returns,
        static_legacy_strats,
        legacy_cfg,
        cash_returns=None,
    )
    static_legacy_sum = backtest.summarize_backtest(
        daily_returns=static_legacy_art["daily_returns"],
        gross_daily_returns=static_legacy_art["gross_daily_returns"],
        weights_history=static_legacy_art["weights_history"],
        rebalance_results=static_legacy_art["rebalance_results"],
        cash_returns=None,
    )

    static_audited_strats = {
        "sample_mean_variance_audited_25pct": strategies["sample_mean_variance"],
        "static_35spy_35qqq_15vnq_15tlt": static_strategies["static_35spy_35qqq_15vnq_15tlt"],
        "static_35spy_35qqq_30ief": static_strategies["static_35spy_35qqq_30ief"],
        "static_60spy_40ief": static_strategies["static_60spy_40ief"],
        "static_100spy": static_strategies["static_100spy"],
        "static_tbill_cash": static_strategies["static_tbill_cash"],
    }
    static_audited_art = backtest.run_rolling_backtest(
        bundle.simple_returns,
        static_audited_strats,
        audited_cfg,
        cash_returns=cash_returns,
    )
    static_audited_sum = backtest.summarize_backtest(
        daily_returns=static_audited_art["daily_returns"],
        gross_daily_returns=static_audited_art["gross_daily_returns"],
        weights_history=static_audited_art["weights_history"],
        rebalance_results=static_audited_art["rebalance_results"],
        cash_returns=cash_returns,
    )

    # Also run sample_mean_variance at 35% cap under audited realistic mechanics to isolate cap vs drift/band
    audited_35_cfg = replace(audited_cfg, sample_mv_upper_bound=0.35)
    mv_35_realistic_art = backtest.run_rolling_backtest(
        bundle.simple_returns,
        {"sample_mean_variance_realistic_35pct": strategies["sample_mean_variance"]},
        audited_35_cfg,
        cash_returns=cash_returns,
    )
    mv_35_realistic_sum = backtest.summarize_backtest(
        daily_returns=mv_35_realistic_art["daily_returns"],
        gross_daily_returns=mv_35_realistic_art["gross_daily_returns"],
        weights_history=mv_35_realistic_art["weights_history"],
        rebalance_results=mv_35_realistic_art["rebalance_results"],
        cash_returns=cash_returns,
    )

    def _pack_static_rows(mode_label: str, summary_df: pd.DataFrame, daily_df: pd.DataFrame, rb_df: pd.DataFrame, w_hist: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
        out = []
        for pname in summary_df.index:
            r = daily_df[pname].dropna()
            w_df = w_hist[pname]
            spy_qqq_share = float((w_df.get("SPY", 0.0) + w_df.get("QQQ", 0.0)).mean())
            dd_info = backtest.max_drawdown_recovery_info(r)
            out.append(
                {
                    "mode": mode_label,
                    "portfolio": pname,
                    "start_date": str(r.index.min().date()),
                    "end_date": str(r.index.max().date()),
                    "trading_days": int(len(r)),
                    "avg_spy_qqq_weight": spy_qqq_share,
                    "max_single_asset_weight": float(w_df.max().max()),
                    "annualized_return": float(summary_df.loc[pname, "annualized_return"]),
                    "annualized_volatility": float(summary_df.loc[pname, "annualized_volatility"]),
                    "raw_geometric_sharpe": float(backtest.sharpe_ratio(r)),
                    "cash_excess_sharpe": float(backtest.cash_excess_sharpe(r, cash_returns=cash_returns)),
                    "max_drawdown": float(summary_df.loc[pname, "max_drawdown"]),
                    "max_drawdown_recovery_days": float(dd_info["recovery_days"]) if pd.notna(dd_info["recovery_days"]) else np.nan,
                    "cvar_5pct": float(summary_df.loc[pname, "cvar_5pct"]),
                    "average_turnover": float(summary_df.loc[pname, "average_turnover"]),
                    "trade_skip_fraction": float(summary_df.loc[pname, "trade_skip_fraction"]),
                    "annualized_return_cost_drag": float(summary_df.loc[pname, "annualized_return_cost_drag"]),
                }
            )
        return out

    static_rows = (
        _pack_static_rows(
            "legacy",
            static_legacy_sum,
            static_legacy_art["daily_returns"],
            static_legacy_art["rebalance_results"],
            static_legacy_art["weights_history"],
        )
        + _pack_static_rows(
            "audited_realistic",
            static_audited_sum,
            static_audited_art["daily_returns"],
            static_audited_art["rebalance_results"],
            static_audited_art["weights_history"],
        )
        + _pack_static_rows(
            "audited_realistic",
            mv_35_realistic_sum,
            mv_35_realistic_art["daily_returns"],
            mv_35_realistic_art["rebalance_results"],
            mv_35_realistic_art["weights_history"],
        )
    )
    static_cmp_df = pd.DataFrame(static_rows)
    static_cmp_df.to_csv(audit_dir / "static_spy_qqq_benchmark_comparison.csv", index=False)

    # ------------------------------------------------------------------
    # Evaluation Module Audit: Cash-Excess Alpha vs Raw Alpha, Paired Bootstrap, Rebuild Cost Check
    # ------------------------------------------------------------------
    print("[Phase 1] Running evaluation module audit (excess alpha, JKM, paired bootstrap, cost rebuild)...", flush=True)
    eval_daily = audited_artifacts["daily_returns"].copy()
    for col in ["static_35spy_35qqq_15vnq_15tlt", "static_60spy_40ief", "static_100spy", "static_tbill_cash"]:
        eval_daily[col] = static_audited_art["daily_returns"][col]

    # Compare raw vs excess Newey-West alpha against SPY (shows (1 - beta)*r_f inflation!)
    alpha_raw = evaluation.alpha_table(
        eval_daily,
        candidates=[
            "drmv_regularized_min_var",
            "equal_weight",
            "inverse_vol",
            "sample_mean_variance",
            "static_60spy_40ief",
            "static_tbill_cash",
        ],
        benchmark="static_100spy",
        lags=21,
        cash_returns=None,
    ).add_prefix("raw_")
    alpha_excess = evaluation.alpha_table(
        eval_daily,
        candidates=list(alpha_raw.index),
        benchmark="static_100spy",
        lags=21,
        cash_returns=cash_returns,
    ).add_prefix("excess_")
    alpha_audit = pd.concat([alpha_raw, alpha_excess], axis=1)
    alpha_audit["alpha_bias_raw_minus_excess"] = (
        alpha_audit["raw_alpha_annualized"] - alpha_audit["excess_alpha_annualized"]
    )
    alpha_audit.to_csv(audit_dir / "evaluation_alpha_audit.csv")

    # Paired bootstrap & JKM comparing key audited strategies vs static_60spy_40ief and equal_weight
    paired_boot = evaluation.paired_bootstrap_metrics_test(
        eval_daily,
        candidates=["drmv_regularized_min_var", "sample_mean_variance", "inverse_vol", "shrinkage_min_var"],
        benchmarks=["equal_weight", "static_60spy_40ief", "static_35spy_35qqq_15vnq_15tlt"],
        cash_returns=cash_returns,
        n_boot=2000,
        avg_block=21.0,
        seed=7,
    )
    jkm_rows = []
    for _, row in paired_boot.iterrows():
        jkm = evaluation.jobson_korkie_memmel_test(
            eval_daily[row["candidate"]],
            eval_daily[row["benchmark"]],
            cash_returns=cash_returns,
        )
        jkm_rows.append({"jkm_z": jkm["z_stat"], "jkm_p_value": jkm["p_value"]})
    paired_audit = pd.concat([paired_boot, pd.DataFrame(jkm_rows)], axis=1)
    paired_audit.to_csv(audit_dir / "evaluation_paired_bootstrap_audit.csv", index=False)

    # Verify rebuild_net_returns matches audited engine net returns at 5 bps
    rebuilt_5bps = evaluation.rebuild_net_returns(
        audited_artifacts["gross_daily_returns"],
        audited_artifacts["rebalance_results"],
        cost_bps=5.0,
    )
    rebuild_max_diff = float((rebuilt_5bps - audited_artifacts["daily_returns"]).abs().max().max())

    # Subperiod T-bill returns
    oos_cash = cash_returns.loc[audited_artifacts["daily_returns"].index]
    tbill_2016_2025_cagr = backtest.annualized_return(oos_cash)
    tbill_2016_2021_cagr = backtest.annualized_return(oos_cash.loc["2016-01-01":"2021-12-31"])
    tbill_2022_2025_cagr = backtest.annualized_return(oos_cash.loc["2022-01-01":"2025-12-31"])

    # Legacy sample_mean_variance vs static_35spy_35qqq_15vnq_15tlt correlation & tracking error
    leg_mv_ret = legacy_artifacts["daily_returns"]["sample_mean_variance"]
    leg_static_ret = static_legacy_art["daily_returns"]["static_35spy_35qqq_15vnq_15tlt"]
    leg_mv_vs_static_corr = float(leg_mv_ret.corr(leg_static_ret))
    leg_mv_vs_static_te = float((leg_mv_ret - leg_static_ret).std() * np.sqrt(252))

    # Audited sample_mean_variance average asset weights (to explain what changes when cap=25% & band=off)
    aud_mv_mean_w = audited_artifacts["weights_history"]["sample_mean_variance"].mean().sort_values(ascending=False)
    aud_mv_max_w = audited_artifacts["weights_history"]["sample_mean_variance"].max().sort_values(ascending=False)
    leg_iv_max_w = legacy_artifacts["weights_history"]["inverse_vol"].max().sort_values(ascending=False)
    aud_iv_max_w = audited_artifacts["weights_history"]["inverse_vol"].max().sort_values(ascending=False)

    provenance = {
        "raw_prices_path": str(legacy_cfg.raw_data_path),
        "raw_prices_sha256": sha256_file(raw_prices_path),
        "raw_prices_bytes": int(raw_prices_path.stat().st_size),
        "raw_prices_shape": [int(prices_raw.shape[0]), int(prices_raw.shape[1])],
        "raw_prices_start": str(prices_raw.index.min().date()),
        "raw_prices_end": str(prices_raw.index.max().date()),
        "raw_prices_missing_total": int(prices_raw.isna().sum().sum()),
        "jump_flags_ge_25pct": int(len(dq["jump_flags"])),
        "legacy_oos_start": str(legacy_artifacts["daily_returns"].index.min().date()),
        "legacy_oos_end": str(legacy_artifacts["daily_returns"].index.max().date()),
        "legacy_oos_days": int(len(legacy_artifacts["daily_returns"])),
        "legacy_rebalances": int(
            (legacy_artifacts["rebalance_results"]["strategy"] == "equal_weight").sum()
        ),
        "audited_oos_start": str(audited_artifacts["daily_returns"].index.min().date()),
        "audited_oos_end": str(audited_artifacts["daily_returns"].index.max().date()),
        "audited_oos_days": int(len(audited_artifacts["daily_returns"])),
        "audited_rebalances": int(
            (audited_artifacts["rebalance_results"]["strategy"] == "equal_weight").sum()
        ),
        "tbill_path": str(tbill_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "tbill_sha256": sha256_file(tbill_path),
        "tbill_source": tbill_source,
        "tbill_observations": int(len(tbill_yields)),
        "tbill_start": str(tbill_yields.index.min().date()),
        "tbill_end": str(tbill_yields.index.max().date()),
        "tbill_2016_2025_cagr": float(tbill_2016_2025_cagr),
        "tbill_2016_2021_cagr": float(tbill_2016_2021_cagr),
        "tbill_2022_2025_cagr": float(tbill_2022_2025_cagr),
        "bil_crosscheck": bil_crosscheck,
        "legacy_reproduction_max_abs_diff": max_legacy_diff,
        "legacy_reproduction_non_hmm_max_abs_diff": max_non_hmm_diff,
        "legacy_reproduction_all12_ann_return_max_abs_diff": max_ann_ret_diff,
        "legacy_reproduction_all12_mdd_max_abs_diff": max_mdd_diff,
        "legacy_mv_weights_max_abs_diff": mv_weight_max_diff,
        "legacy_mv_unique_weight_rows": mv_unique_rows,
        "legacy_mv_vs_static_35_35_15_15_corr": leg_mv_vs_static_corr,
        "legacy_mv_vs_static_35_35_15_15_te_ann": leg_mv_vs_static_te,
        "rebuild_net_returns_5bps_max_abs_diff": rebuild_max_diff,
        "audited_mv_mean_weights": {k: float(v) for k, v in aud_mv_mean_w.items()},
        "audited_mv_max_weights": {k: float(v) for k, v in aud_mv_max_w.items()},
        "legacy_iv_max_weights": {k: float(v) for k, v in leg_iv_max_w.items()},
        "audited_iv_max_weights": {k: float(v) for k, v in aud_iv_max_w.items()},
    }
    (audit_dir / "data_provenance.json").write_text(
        json.dumps(provenance, indent=2),
        encoding="utf-8",
    )

    print("[Phase 1] Audit artifacts written to results/phase1_audit/")
    print(json.dumps(provenance, indent=2))
    return provenance


if __name__ == "__main__":
    run_phase1_audit()
