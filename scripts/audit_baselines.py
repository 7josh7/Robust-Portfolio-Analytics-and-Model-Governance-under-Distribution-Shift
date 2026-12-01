from __future__ import annotations

import json
import sys
import warnings
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from scripts import run_backtest as rb  # noqa: E402
from src import backtest, baselines, data  # noqa: E402
from src.config import BacktestConfig  # noqa: E402

warnings.filterwarnings(
    "ignore",
    message=".*You specified your problem should be solved by ECOS.*",
    category=FutureWarning,
)


def _sample_mv_35_legacy(train_returns, val_returns, previous_weights, config):
    return baselines.fit_sample_mean_variance(
        train_returns=train_returns,
        bounds=(tuple(config["bounds"])[0], 0.35),
        previous_weights=previous_weights,
        turnover_penalty=config["turnover_penalty"],
        risk_aversion=4.0,
    )


def _build_strategies(legacy_mv_35: bool = False) -> dict:
    return {
        "equal_weight": rb.equal_weight_strategy,
        "inverse_vol": rb.inverse_vol_strategy,
        "sample_min_var": rb.sample_min_var_strategy,
        "shrinkage_min_var": rb.shrinkage_min_var_strategy,
        "sample_mean_variance": _sample_mv_35_legacy if legacy_mv_35 else rb.sample_mean_variance_strategy,
        "wasserstein_proxy_min_var": rb.wasserstein_proxy_strategy,
        "drmv_regularized_min_var": rb.drmv_regularized_strategy,
        "drmv_paper_reference_min_var": rb.drmv_paper_reference_strategy,
        "drmv_regime_conditioned_min_var": rb.drmv_regime_conditioned_strategy,
        "drmv_regime_covariance_min_var_mixture": rb.drmv_regime_covariance_strategy,
        "drmv_regime_covariance_min_var_hmm": rb.drmv_regime_covariance_hmm_strategy,
        "drmv_regime_conditioned_min_var_hmm": rb.drmv_regime_conditioned_hmm_strategy,
    }


def _static_strategy_factory(target_map: dict[str, float]):
    def _strategy(train_returns, val_returns, previous_weights, config):
        w = pd.Series(0.0, index=train_returns.columns, dtype=float)
        for ticker, weight in target_map.items():
            if ticker in w.index:
                w.loc[ticker] = float(weight)
        return {"weights": w}

    return _strategy


def main() -> None:
    out_dir = PROJECT_ROOT / "outputs" / "phase1_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_config = BacktestConfig.from_yaml(PROJECT_ROOT / "configs" / "base.yaml")
    universe = data.DEFAULT_UNIVERSE[: base_config.target_universe_size]
    prices_raw = data.load_or_download_price_data(
        tickers=universe,
        start=base_config.start_date,
        end=base_config.end_date,
        raw_data_path=PROJECT_ROOT / base_config.raw_data_path,
        auto_adjust=True,
        progress=False,
        refresh=False,
    )
    prices = data.clean_price_panel(prices_raw, max_missing_frac=0.05, forward_fill_limit=3)
    bundle = data.compute_returns(prices)

    raw_cash = data.load_or_download_cash_returns(
        start=base_config.start_date,
        end=base_config.end_date,
        raw_data_path=PROJECT_ROOT / base_config.cash_data_path,
        source=base_config.cash_source,
        refresh=False,
    )
    cash_returns = data.align_cash_returns(raw_cash, bundle.simple_returns.index)

    metadata = {
        "tickers": list(bundle.prices.columns),
        "n_tickers": int(bundle.prices.shape[1]),
        "price_start": str(bundle.prices.index.min().date()),
        "price_end": str(bundle.prices.index.max().date()),
        "n_price_days": int(len(bundle.prices)),
        "return_start": str(bundle.simple_returns.index.min().date()),
        "return_end": str(bundle.simple_returns.index.max().date()),
        "n_return_days": int(len(bundle.simple_returns)),
        "missing_values_after_clean": int(bundle.prices.isna().sum().sum()),
        "train_window": int(base_config.train_window),
        "val_window": int(base_config.val_window),
        "rebalance_freq": int(base_config.rebalance_freq),
        "transaction_cost_bps": float(base_config.transaction_cost_bps),
        "bounds": list(base_config.bounds),
        "no_trade_band_l1": float(base_config.no_trade_band_l1),
        "full_rebalance_band_l1": float(base_config.full_rebalance_band_l1),
        "cash_source": base_config.cash_source,
        "cash_mean_ann_return": float((1.0 + cash_returns.mean()) ** 252 - 1.0),
    }

    # 1. Reproduce legacy run (with legacy 35% cap on sample_mean_variance)
    legacy_cfg = deepcopy(base_config)
    legacy_cfg.execution_mode = "legacy"
    legacy_cfg.drift_weights = False
    legacy_cfg.execution_lag_days = 0
    legacy_cfg.allow_cash = False
    legacy_art = backtest.run_rolling_backtest(
        bundle.simple_returns, _build_strategies(legacy_mv_35=True), legacy_cfg, cash_returns=None
    )
    legacy_summary = backtest.summarize_backtest(
        daily_returns=legacy_art["daily_returns"],
        gross_daily_returns=legacy_art["gross_daily_returns"],
        weights_history=legacy_art["weights_history"],
        rebalance_results=legacy_art["rebalance_results"],
        cash_returns=None,
    )
    legacy_summary.to_csv(out_dir / "summary_legacy.csv")

    eval_start = str(legacy_art["daily_returns"].index.min().date())
    eval_end = str(legacy_art["daily_returns"].index.max().date())
    metadata["eval_start"] = eval_start
    metadata["eval_end"] = eval_end
    metadata["eval_days"] = int(len(legacy_art["daily_returns"]))
    metadata["n_rebalances"] = int(
        legacy_art["rebalance_results"][legacy_art["rebalance_results"]["strategy"] == "equal_weight"].shape[0]
    )
    metadata["cash_eval_ann_return"] = float(
        backtest.annualized_return(cash_returns.reindex(legacy_art["daily_returns"].index).fillna(0.0))
    )
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 2. Corrected realistic run (25% cap, drifted holdings, 1-day lag, cash-excess Sharpe, no_trade_band_l1=0.05)
    real_cfg = deepcopy(base_config)
    real_cfg.execution_mode = "realistic"
    real_art = backtest.run_rolling_backtest(
        bundle.simple_returns, _build_strategies(legacy_mv_35=False), real_cfg, cash_returns=cash_returns
    )
    real_summary = backtest.summarize_backtest(
        daily_returns=real_art["daily_returns"],
        gross_daily_returns=real_art["gross_daily_returns"],
        weights_history=real_art["weights_history"],
        rebalance_results=real_art["rebalance_results"],
        cash_returns=cash_returns,
    )
    real_summary.to_csv(out_dir / "summary_realistic_band005.csv")

    # 3. Corrected realistic run with no_trade_band_l1 = 0.0 (no trade skipping)
    noband_cfg = deepcopy(real_cfg)
    noband_cfg.no_trade_band_l1 = 0.0
    noband_cfg.full_rebalance_band_l1 = 0.0
    noband_art = backtest.run_rolling_backtest(
        bundle.simple_returns, _build_strategies(legacy_mv_35=False), noband_cfg, cash_returns=cash_returns
    )
    noband_summary = backtest.summarize_backtest(
        daily_returns=noband_art["daily_returns"],
        gross_daily_returns=noband_art["gross_daily_returns"],
        weights_history=noband_art["weights_history"],
        rebalance_results=noband_art["rebalance_results"],
        cash_returns=cash_returns,
    )
    noband_summary.to_csv(out_dir / "summary_realistic_noband.csv")

    # 4. Static exposure benchmarks + sample_mean_variance 35% vs 25% comparison under realistic mode
    bench_cfg = deepcopy(real_cfg)
    bench_cfg.no_trade_band_l1 = 0.0
    bench_cfg.full_rebalance_band_l1 = 0.0
    bench_strategies = {
        "sample_mv_35cap_noband": _sample_mv_35_legacy,
        "sample_mv_25cap_noband": rb.sample_mean_variance_strategy,
        "static_35spy_35qqq_15tlt_15vnq": _static_strategy_factory(
            {"SPY": 0.35, "QQQ": 0.35, "TLT": 0.15, "VNQ": 0.15}
        ),
        "static_25spy_25qqq_25tlt_25vnq": _static_strategy_factory(
            {"SPY": 0.25, "QQQ": 0.25, "TLT": 0.25, "VNQ": 0.25}
        ),
        "static_25spy_25qqq_15tlt_15vnq_20cash": _static_strategy_factory(
            {"SPY": 0.25, "QQQ": 0.25, "TLT": 0.15, "VNQ": 0.15}
        ),
        "cash_tbill_only": _static_strategy_factory({}),
    }
    bench_art = backtest.run_rolling_backtest(
        bundle.simple_returns, bench_strategies, bench_cfg, cash_returns=cash_returns
    )
    bench_summary = backtest.summarize_backtest(
        daily_returns=bench_art["daily_returns"],
        gross_daily_returns=bench_art["gross_daily_returns"],
        weights_history=bench_art["weights_history"],
        rebalance_results=bench_art["rebalance_results"],
        cash_returns=cash_returns,
    )
    bench_summary.to_csv(out_dir / "summary_benchmarks.csv")

    print("Audit complete. Saved outputs to", out_dir)


if __name__ == "__main__":
    main()
