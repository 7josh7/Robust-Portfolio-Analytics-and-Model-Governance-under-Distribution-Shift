from __future__ import annotations

from src.config import BacktestConfig


def test_frozen_2x2_config_loads_and_enforces_core_rules() -> None:
    cfg = BacktestConfig.from_yaml("configs/frozen_2x2.yaml")

    assert cfg.bounds == (0.0, 0.25)
    assert cfg.no_trade_band_l1 == 0.0
    assert cfg.full_rebalance_band_l1 == 0.0
    assert cfg.execution_lag_days == 1
    assert cfg.execution_mode == "realistic"
    assert cfg.drift_weights is True
    assert cfg.allow_cash is True
    assert cfg.cash_source == "fred_dtb3"
    assert cfg.raw_data_path == "data/prices_2007_2025.parquet"
    assert cfg.cash_data_path == "data/cash_returns_2007_2025.parquet"
    assert cfg.trend_lookback_days == 252
    assert cfg.trend_skip_days == 0
    assert cfg.trend_threshold == 0.0
    assert not hasattr(cfg, "trend_vol_lookback_days")
    assert cfg.experiment_spec["development_window"] == {
        "start": "2016-01-07",
        "end": "2025-12-30",
    }
    assert cfg.experiment_spec["stress_check_window"] == {
        "start": "2011-04-14",
        "end": "2015-12-31",
        "note": "Out-of-regime historical stress check; 2007-04-11 to 2011-04-13 provides the initial 756d train + 252d val warmup, or 2008-04-11+ for 252d trend-only strategies.",
    }
