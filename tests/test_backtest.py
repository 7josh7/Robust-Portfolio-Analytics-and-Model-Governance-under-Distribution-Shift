from __future__ import annotations

import numpy as np
import pandas as pd

from src import backtest, config as config_mod, data as data_mod


def _equal_weight_strategy(train_returns, val_returns, previous_weights, config):
    weights = pd.Series(1.0 / train_returns.shape[1], index=train_returns.columns, name="weight")
    return {"weights": weights, "forecast_vol": 0.10}


def test_summarize_backtest_window_uses_window_specific_rebalances() -> None:
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    daily_returns = pd.DataFrame(
        {
            "strategy_a": [0.01, 0.00, -0.01, 0.01, 0.00, 0.01],
            "strategy_b": [0.00, 0.01, 0.01, -0.01, 0.02, 0.00],
        },
        index=dates,
    )
    gross_daily_returns = daily_returns + 0.001
    weights_history = {
        "strategy_a": pd.DataFrame({"asset_1": [0.6, 0.7, 0.8], "asset_2": [0.4, 0.3, 0.2]}, index=dates[[0, 2, 4]]),
        "strategy_b": pd.DataFrame({"asset_1": [0.5, 0.5, 0.4], "asset_2": [0.5, 0.5, 0.6]}, index=dates[[0, 2, 4]]),
    }
    rebalance_results = pd.DataFrame(
        {
            "strategy": ["strategy_a", "strategy_a", "strategy_a", "strategy_b", "strategy_b", "strategy_b"],
            "turnover": [0.10, 0.20, 0.90, 0.30, 0.40, 0.50],
            "concentration": [0.52, 0.58, 0.68, 0.50, 0.50, 0.52],
            "top_3_weight_share": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "realized_vol": [0.12, 0.13, 0.14, 0.11, 0.10, 0.13],
            "forecast_vol": [0.11, 0.12, 0.12, 0.09, 0.09, 0.10],
            "slack_used": [0.00, 0.00, 0.10, 0.00, 0.01, 0.02],
            "chosen_epsilon": [0.001, 0.001, 0.010, 0.001, 0.005, 0.005],
            "objective_value": np.arange(6, dtype=float),
            "status": ["optimal"] * 6,
        },
        index=dates[[0, 2, 4, 0, 2, 4]],
    ).sort_index()

    window_summary = backtest.summarize_backtest_window(
        daily_returns_window=daily_returns,
        gross_daily_returns_window=gross_daily_returns,
        weights_history=weights_history,
        rebalance_results=rebalance_results,
        start_date="2024-01-02",
        end_date="2024-01-05",
    )

    expected_turnover = 0.55
    actual_turnover = float(window_summary.loc["strategy_a", "average_turnover"])
    assert np.isclose(actual_turnover, expected_turnover)


def test_apply_execution_controls_skips_small_trade() -> None:
    previous = pd.Series({"asset_1": 0.60, "asset_2": 0.40})
    proposed = pd.Series({"asset_1": 0.62, "asset_2": 0.38})

    execution = backtest.apply_execution_controls(
        proposed_weights=proposed,
        previous_weights=previous,
        no_trade_band_l1=0.05,
        full_rebalance_band_l1=0.20,
    )

    assert bool(execution["trade_skipped"])
    assert float(execution["execution_eta"]) == 0.0
    pd.testing.assert_series_equal(execution["weights"], previous.rename("weight"))


def test_apply_execution_controls_partially_blends_medium_trade() -> None:
    previous = pd.Series({"asset_1": 0.60, "asset_2": 0.40})
    proposed = pd.Series({"asset_1": 0.70, "asset_2": 0.30})

    execution = backtest.apply_execution_controls(
        proposed_weights=proposed,
        previous_weights=previous,
        no_trade_band_l1=0.05,
        full_rebalance_band_l1=0.25,
    )

    assert not bool(execution["trade_skipped"])
    assert 0.0 < float(execution["execution_eta"]) < 1.0
    assert float(execution["executed_turnover"]) < float(execution["proposed_turnover"])


def test_run_sensitivity_scenarios_parallel_matches_serial() -> None:
    dates = pd.date_range("2023-01-01", periods=220, freq="B")
    rng = np.random.default_rng(11)
    simple_returns = pd.DataFrame(rng.normal(0.0002, 0.01, size=(len(dates), 3)), index=dates, columns=["A", "B", "C"])
    config = {
        "train_window": 120,
        "val_window": 21,
        "scenario_parallel_jobs": 2,
        "scenario_parallel_backend": "loky",
    }
    perturbations = {
        "shift": lambda frame: frame + 0.001,
        "scale": lambda frame: frame * 1.05,
    }
    rebalance_dates = [dates[-20], dates[-10]]

    serial = backtest.run_sensitivity_scenarios(
        simple_returns=simple_returns,
        strategies={"toy": _equal_weight_strategy},
        config=config,
        rebalance_dates=rebalance_dates,
        perturbations=perturbations,
        n_jobs=1,
    ).sort_values(["rebalance_date", "strategy", "perturbation"]).reset_index(drop=True)
    parallel = backtest.run_sensitivity_scenarios(
        simple_returns=simple_returns,
        strategies={"toy": _equal_weight_strategy},
        config=config,
        rebalance_dates=rebalance_dates,
        perturbations=perturbations,
        n_jobs=2,
    ).sort_values(["rebalance_date", "strategy", "perturbation"]).reset_index(drop=True)

    pd.testing.assert_frame_equal(serial, parallel)


def test_run_corruption_stress_parallel_matches_serial() -> None:
    dates = pd.date_range("2023-01-01", periods=220, freq="B")
    rng = np.random.default_rng(19)
    simple_returns = pd.DataFrame(rng.normal(0.0001, 0.01, size=(len(dates), 3)), index=dates, columns=["A", "B", "C"])
    config = {
        "train_window": 120,
        "val_window": 21,
        "rebalance_freq": 21,
        "transaction_cost_bps": 0.0,
        "bounds": (0.0, 1.0),
        "scenario_parallel_jobs": 2,
        "scenario_parallel_backend": "loky",
    }
    corruption_scenarios = {
        "clean": simple_returns,
        "shifted": simple_returns + 0.0005,
    }

    serial = backtest.run_corruption_stress(
        simple_returns=simple_returns,
        strategies={"toy": _equal_weight_strategy},
        corruption_scenarios=corruption_scenarios,
        config=config,
        n_jobs=1,
    ).sort_values(["corruption", "strategy"]).reset_index(drop=True)
    parallel = backtest.run_corruption_stress(
        simple_returns=simple_returns,
        strategies={"toy": _equal_weight_strategy},
        corruption_scenarios=corruption_scenarios,
        config=config,
        n_jobs=2,
    ).sort_values(["corruption", "strategy"]).reset_index(drop=True)

    pd.testing.assert_frame_equal(serial, parallel)


def test_corruption_degradation_summary_adds_relative_columns() -> None:
    summary = pd.DataFrame(
        {
            "corruption": ["clean", "shock", "clean", "shock"],
            "strategy": ["a", "a", "b", "b"],
            "sharpe_ratio": [1.0, 0.8, 0.9, 0.6],
            "average_turnover": [0.10, 0.15, 0.12, 0.20],
            "forecast_realized_risk_gap": [0.02, 0.03, 0.04, 0.06],
            "annualized_return_cost_drag": [0.01, 0.02, 0.015, 0.025],
        }
    )

    degraded = backtest.summarize_corruption_degradation(summary)

    assert {"sharpe_drop_vs_clean", "turnover_increase_vs_clean", "risk_gap_increase_vs_clean"} <= set(degraded.columns)
    shock_a = degraded[(degraded["corruption"] == "shock") & (degraded["strategy"] == "a")].iloc[0]
    assert np.isclose(float(shock_a["sharpe_drop_vs_clean"]), 0.2)


def test_summary_keeps_chosen_epsilon_and_delta_columns_separate() -> None:
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    daily_returns = pd.DataFrame(
        {
            "proxy": [0.001, 0.0, 0.002, -0.001],
            "drmv": [0.0005, -0.0002, 0.001, 0.0003],
        },
        index=dates,
    )
    weights_history = {
        "proxy": pd.DataFrame({"asset_1": [0.6, 0.7], "asset_2": [0.4, 0.3]}, index=dates[[0, 2]]),
        "drmv": pd.DataFrame({"asset_1": [0.5, 0.45], "asset_2": [0.5, 0.55]}, index=dates[[0, 2]]),
    }
    rebalance_results = pd.DataFrame(
        {
            "strategy": ["proxy", "proxy", "drmv", "drmv"],
            "turnover": [0.1, 0.2, 0.15, 0.1],
            "concentration": [0.52, 0.58, 0.50, 0.51],
            "top_3_weight_share": [1.0, 1.0, 1.0, 1.0],
            "realized_vol": [0.11, 0.12, 0.09, 0.10],
            "forecast_vol": [0.10, 0.11, 0.08, 0.09],
            "slack_used": [0.0, 0.0, 0.0, 0.0],
            "chosen_epsilon": [0.001, 0.002, np.nan, np.nan],
            "chosen_delta": [np.nan, np.nan, 0.01, 0.02],
            "objective_value": [1.0, 1.1, 0.8, 0.9],
            "status": ["optimal"] * 4,
        },
        index=dates[[0, 2, 0, 2]],
    ).sort_index()

    summary = backtest.summarize_backtest(
        daily_returns=daily_returns,
        weights_history=weights_history,
        rebalance_results=rebalance_results,
    )

    assert np.isclose(float(summary.loc["proxy", "average_chosen_epsilon"]), 0.0015)
    assert pd.isna(summary.loc["proxy", "average_chosen_delta"])
    assert pd.isna(summary.loc["drmv", "average_chosen_epsilon"])
    assert np.isclose(float(summary.loc["drmv", "average_chosen_delta"]), 0.015)


def test_backtest_config_realistic_defaults_and_yaml_compatibility() -> None:
    cfg = config_mod.BacktestConfig()
    assert cfg.execution_mode == "realistic"
    assert cfg.drift_weights is True
    assert cfg.execution_lag_days == 1
    assert cfg.allow_cash_sleeve is True
    assert cfg.cash_data_path is None
    assert cfg.point_in_time_universe is False
    assert cfg.min_asset_history_days == 504

    loaded = config_mod.BacktestConfig.from_yaml("configs/base.yaml")
    assert loaded.execution_mode == "realistic"
    assert loaded.execution_lag_days == 1


def test_clean_price_panel_preserves_pre_inception_nans() -> None:
    dates = pd.date_range("2020-01-01", periods=10, freq="B")
    prices = pd.DataFrame(
        {
            "OLD": [100.0, 101.0, np.nan, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0],
            "NEW": [np.nan, np.nan, np.nan, np.nan, np.nan, 50.0, 51.0, 52.0, 53.0, 54.0],
        },
        index=dates,
    )

    # Legacy mode drops NEW because 50% of all rows are NaN
    legacy_clean = data_mod.clean_price_panel(prices, max_missing_frac=0.20, forward_fill_limit=3)
    assert list(legacy_clean.columns) == ["OLD"]

    # Point-in-time mode evaluates missingness post-inception and keeps leading NaNs
    pit_clean = data_mod.clean_price_panel(
        prices,
        max_missing_frac=0.20,
        forward_fill_limit=3,
        preserve_pre_inception=True,
    )
    assert list(pit_clean.columns) == ["OLD", "NEW"]
    assert pit_clean["NEW"].iloc[:5].isna().all()
    assert pit_clean["NEW"].iloc[5:].notna().all()
    assert np.isclose(float(pit_clean["OLD"].iloc[2]), 101.0)


def test_convert_tbill_discount_to_daily_return_exact_convention_and_lag() -> None:
    # Fri, Mon (3 calendar days), Tue (1 calendar day)
    trading_dates = pd.DatetimeIndex(["2024-01-05", "2024-01-08", "2024-01-09"])
    # Quote changes from 5.00% on Fri to 10.00% on Mon (must NOT leak into Mon's return!)
    discount_yield_pct = pd.Series(
        [5.00, 10.00, 10.00],
        index=trading_dates,
        name="DTB3",
    )

    daily_ret = data_mod.convert_tbill_discount_to_daily_return(
        discount_yield_pct=discount_yield_pct,
        trading_dates=trading_dates,
        maturity_days=91,
        year_basis=360,
    )

    # Independent hand calculation:
    # Row 0 (2024-01-05): backfilled yield d = 5.00%, delta_tau = 365.25 / 252.0
    p_5 = 1.0 - (5.0 / 100.0) * (91.0 / 360.0)
    r91_5 = (1.0 - p_5) / p_5
    exp_day0 = (1.0 + r91_5) ** ((365.25 / 252.0) / 91.0) - 1.0
    # Row 1 (2024-01-08): lagged yield from 2024-01-05 (still 5.00%, zero look-ahead!), delta_tau = 3 days
    exp_day1 = (1.0 + r91_5) ** (3.0 / 91.0) - 1.0
    # Row 2 (2024-01-09): lagged yield from 2024-01-08 (10.00%), delta_tau = 1 day
    p_10 = 1.0 - (10.0 / 100.0) * (91.0 / 360.0)
    r91_10 = (1.0 - p_10) / p_10
    exp_day2 = (1.0 + r91_10) ** (1.0 / 91.0) - 1.0

    assert list(daily_ret.index) == list(trading_dates)
    assert np.isclose(float(daily_ret.iloc[0]), exp_day0, rtol=1e-12, atol=1e-15)
    assert np.isclose(float(daily_ret.iloc[1]), exp_day1, rtol=1e-12, atol=1e-15)
    assert np.isclose(float(daily_ret.iloc[2]), exp_day2, rtol=1e-12, atol=1e-15)


def test_download_price_data_yahoo_v8_fallback_adjclose_and_close(monkeypatch) -> None:
    import builtins
    import requests

    real_import = builtins.__import__

    def _no_yfinance(name, *args, **kwargs):
        if name == "yfinance":
            raise ModuleNotFoundError("No module named 'yfinance'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_yfinance)

    # 2024-01-02 14:30 UTC (09:30 ET) and 2024-01-03 14:30 UTC (09:30 ET)
    ts = [int(pd.Timestamp("2024-01-02 14:30:00", tz="UTC").timestamp()), int(pd.Timestamp("2024-01-03 14:30:00", tz="UTC").timestamp())]
    payloads = {
        "SPY": {
            "chart": {
                "result": [
                    {
                        "timestamp": ts,
                        "indicators": {
                            "quote": [{"close": [470.0, 472.0]}],
                            "adjclose": [{"adjclose": [465.0, 467.0]}],
                        },
                    }
                ],
                "error": None,
            }
        },
        "TLT": {
            "chart": {
                "result": [
                    {
                        "timestamp": ts,
                        "indicators": {
                            "quote": [{"close": [98.0, 99.0]}],
                            "adjclose": [{"adjclose": [95.0, 96.0]}],
                        },
                    }
                ],
                "error": None,
            }
        },
    }

    class _FakeResp:
        def __init__(self, data):
            self._data = data
            self.status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return self._data

    def _fake_get(url, headers=None, timeout=None):
        assert headers and "User-Agent" in headers
        for ticker, payload in payloads.items():
            if f"/chart/{ticker}" in url:
                return _FakeResp(payload)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(requests, "get", _fake_get)

    adj_prices = data_mod.download_price_data(["SPY", "TLT"], start="2024-01-01", end="2024-01-05", auto_adjust=True)
    raw_prices = data_mod.download_price_data(["SPY", "TLT"], start="2024-01-01", end="2024-01-05", auto_adjust=False)

    assert list(adj_prices.columns) == ["SPY", "TLT"]
    assert np.allclose(adj_prices["SPY"].to_numpy(), [465.0, 467.0])
    assert np.allclose(adj_prices["TLT"].to_numpy(), [95.0, 96.0])
    assert np.allclose(raw_prices["SPY"].to_numpy(), [470.0, 472.0])
    assert np.allclose(raw_prices["TLT"].to_numpy(), [98.0, 99.0])


def test_download_and_cache_fred_series_retries_and_parses_dots(monkeypatch, tmp_path) -> None:
    import requests

    calls = {"count": 0}
    csv_body = "observation_date,DTB3\n2024-01-02,5.20\n2024-01-03,.\n2024-01-04,5.25\n"

    class _FakeResp:
        text = csv_body
        status_code = 200

        def raise_for_status(self):
            return None

    def _flaky_get(url, headers=None, timeout=None):
        calls["count"] += 1
        if calls["count"] == 1:
            raise requests.Timeout("transient FRED timeout")
        return _FakeResp()

    monkeypatch.setattr(requests, "get", _flaky_get)

    cache_path = tmp_path / "dtb3.parquet"
    series = data_mod.load_or_download_tbill_series(
        cash_data_path=cache_path,
        series_id="DTB3",
        start="2024-01-01",
        end="2024-01-05",
        timeout=5,
    )
    assert calls["count"] == 2
    assert cache_path.exists()
    assert series.name == "DTB3"
    assert np.isclose(float(series.loc[pd.Timestamp("2024-01-02")]), 5.20)
    assert pd.isna(series.loc[pd.Timestamp("2024-01-03")])
    assert np.isclose(float(series.loc[pd.Timestamp("2024-01-04")]), 5.25)

    # Second load hits cache without calling requests.get again
    cached = data_mod.load_or_download_tbill_series(
        cash_data_path=cache_path,
        series_id="DTB3",
        start="2024-01-01",
        end="2024-01-05",
    )
    assert calls["count"] == 2
    pd.testing.assert_series_equal(series, cached)


def test_apply_execution_controls_allows_partial_and_full_cash_without_rescaling() -> None:
    previous = pd.Series({"asset_1": 0.40, "asset_2": 0.20})
    proposed_partial = pd.Series({"asset_1": 0.20, "asset_2": 0.10})  # 70% cash

    exec_partial = backtest.apply_execution_controls(
        proposed_weights=proposed_partial,
        previous_weights=previous,
        no_trade_band_l1=0.0,
        allow_cash=True,
    )
    assert np.isclose(float(exec_partial["weights"].sum()), 0.30)
    pd.testing.assert_series_equal(exec_partial["weights"], proposed_partial.rename("weight"))
    assert np.isclose(float(exec_partial["executed_turnover"]), 0.30)

    # 100% cash exit must produce all zeros with zero NaNs
    proposed_cash = pd.Series({"asset_1": 0.0, "asset_2": 0.0})
    exec_cash = backtest.apply_execution_controls(
        proposed_weights=proposed_cash,
        previous_weights=previous,
        no_trade_band_l1=0.0,
        allow_cash=True,
    )
    assert exec_cash["weights"].notna().all()
    assert np.isclose(float(exec_cash["weights"].sum()), 0.0)
    assert np.isclose(float(exec_cash["executed_turnover"]), 0.60)

    # Initial rebalance from cash into partial risky allocation
    exec_init = backtest.apply_execution_controls(
        proposed_weights=proposed_partial,
        previous_weights=None,
        no_trade_band_l1=0.0,
        allow_cash=True,
    )
    assert np.isclose(float(exec_init["weights"].sum()), 0.30)
    assert np.isclose(float(exec_init["executed_turnover"]), 0.30)

    # Over-100% risky sum gets normalized down to 1.0
    proposed_over = pd.Series({"asset_1": 0.80, "asset_2": 0.40})
    exec_over = backtest.apply_execution_controls(
        proposed_weights=proposed_over,
        previous_weights=previous,
        no_trade_band_l1=0.0,
        allow_cash=True,
    )
    assert np.isclose(float(exec_over["weights"].sum()), 1.0)
    assert np.isclose(float(exec_over["weights"]["asset_1"]), 2.0 / 3.0)


def test_run_rolling_backtest_realistic_drift_lag_cash_and_zero_lookahead() -> None:
    dates = pd.bdate_range("2024-01-02", periods=14)
    returns = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
    cash = pd.Series(0.0, index=dates, name="cash_return")

    # Day 7 (first_return_date of Reb 0), Day 10 (lag day of Reb 1), Day 11 (first_return_date of Reb 1)
    returns.iloc[7, 0] = 0.20
    cash.iloc[7] = 0.02
    returns.iloc[10, 0] = -0.20
    returns.iloc[11, 0] = 0.10
    cash.iloc[11] = 0.01

    observed_prev_weights: list[pd.Series | None] = []

    def _half_cash_strategy(train_r, val_r, prev_w, cfg):
        observed_prev_weights.append(None if prev_w is None else prev_w.copy())
        return {"weights": pd.Series({"A": 0.50, "B": 0.00}), "forecast_vol": 0.10}

    cfg = {
        "train_window": 4,
        "val_window": 2,
        "rebalance_freq": 4,
        "transaction_cost_bps": 10.0,
        "no_trade_band_l1": 0.0,
        "execution_mode": "realistic",
        "drift_weights": True,
        "execution_lag_days": 1,
        "allow_cash_sleeve": True,
    }
    artifacts = backtest.run_rolling_backtest(
        simple_returns=returns,
        strategies={"half_cash": _half_cash_strategy},
        config=cfg,
        cash_returns=cash,
    )

    rb = artifacts["rebalance_results"]
    net = artifacts["daily_returns"]["half_cash"]
    gross = artifacts["gross_daily_returns"]["half_cash"]
    daily_w = artifacts["daily_weights_history"]["half_cash"]

    assert len(rb) == 2
    assert list(rb["signal_date"]) == [dates[5], dates[9]]
    assert list(rb["execution_date"]) == [dates[6], dates[10]]
    assert list(rb["first_return_date"]) == [dates[7], dates[11]]

    # Zero look-ahead: strategy at Reb 1 must see day-9 drifted weights (0.60/1.11), NOT day-10!
    assert observed_prev_weights[0] is None
    assert np.isclose(float(observed_prev_weights[1]["A"]), 0.60 / 1.11, rtol=1e-12)

    # Exact gross & net returns on day 7 (first_return_date of Reb 0)
    assert np.isclose(float(gross.loc[dates[7]]), 0.11, rtol=1e-12)
    assert np.isclose(float(net.loc[dates[7]]), 0.11 - 0.50 * 10.0 / 10_000.0, rtol=1e-12)

    # Lag day 10 earns OLD drifted weight return
    assert np.isclose(float(gross.loc[dates[10]]), (0.60 / 1.11) * (-0.20), rtol=1e-12)

    # Pre-trade drift at day 10 close: w_A_pre = 0.48 / 0.99, cash_pre = 0.51 / 0.99
    # Turnover to return to (0.50 risky, 0.50 cash) = 0.015 / 0.99 on both legs
    expected_drift = abs(0.48 / 0.99 - 0.50)
    expected_pre_cash = 0.51 / 0.99
    expected_cash_turn = abs(0.50 - expected_pre_cash)
    assert np.isclose(float(rb.iloc[1]["pre_trade_drift_l1"]), expected_drift, rtol=1e-12)
    assert np.isclose(float(rb.iloc[1]["turnover"]), expected_drift, rtol=1e-12)
    assert np.isclose(float(rb.iloc[1]["cash_weight"]), 0.50, rtol=1e-12)
    assert np.isclose(float(rb.iloc[1]["pre_trade_cash_weight"]), expected_pre_cash, rtol=1e-12)
    assert np.isclose(float(rb.iloc[1]["cash_turnover"]), expected_cash_turn, rtol=1e-12)
    assert np.isclose(float(rb.iloc[0]["cash_turnover"]), 0.50, rtol=1e-12)

    # Day 11 (first_return_date of Reb 1) earns new weights minus Reb 1 cost
    expected_cost_1 = expected_drift * 10.0 / 10_000.0
    assert np.isclose(float(gross.loc[dates[11]]), 0.055, rtol=1e-12)
    assert np.isclose(float(net.loc[dates[11]]), 0.055 - expected_cost_1, rtol=1e-12)

    # Daily weights history includes CASH, sums to 1.0, and reproduces gross returns exactly
    assert "CASH" in daily_w.columns
    assert np.allclose(daily_w.sum(axis=1).to_numpy(), 1.0, atol=1e-12)
    reconstructed_gross = (
        (daily_w[["A", "B"]] * returns.loc[daily_w.index]).sum(axis=1)
        + daily_w["CASH"] * cash.loc[daily_w.index]
    )
    assert np.allclose(reconstructed_gross.to_numpy(), gross.to_numpy(), atol=1e-12)


def test_run_rolling_backtest_realistic_rejects_zero_lag() -> None:
    import pytest

    dates = pd.bdate_range("2024-01-02", periods=20)
    returns = pd.DataFrame(0.001, index=dates, columns=["A", "B"])
    cfg = {
        "train_window": 6,
        "val_window": 4,
        "rebalance_freq": 5,
        "execution_mode": "realistic",
        "execution_lag_days": 0,
    }
    with pytest.raises(ValueError, match="execution_lag_days"):
        backtest.run_rolling_backtest(returns, {"ew": _equal_weight_strategy}, cfg)


def test_run_rolling_backtest_legacy_mode_reproduces_fixed_weight_zero_lag() -> None:
    dates = pd.bdate_range("2024-01-02", periods=16)
    returns = pd.DataFrame({"A": 0.05, "B": -0.02}, index=dates)
    cfg = {
        "train_window": 4,
        "val_window": 2,
        "rebalance_freq": 5,
        "transaction_cost_bps": 10.0,
        "no_trade_band_l1": 0.05,
        "execution_mode": "legacy",
    }
    artifacts = backtest.run_rolling_backtest(returns, {"ew": _equal_weight_strategy}, cfg)
    rb = artifacts["rebalance_results"]
    gross = artifacts["gross_daily_returns"]["ew"]

    # Legacy mode starts earning on index 6 (0-day lag), holds static 50/50 weights every day
    assert gross.index[0] == dates[6]
    assert np.allclose(gross.to_numpy(), 0.5 * 0.05 + 0.5 * (-0.02), atol=1e-12)
    # Undrifted previous_weights causes rebalance 1 to be skipped
    assert not bool(rb.iloc[0]["trade_skipped"])
    assert bool(rb.iloc[1]["trade_skipped"])


def test_run_rolling_backtest_point_in_time_universe_masks_pre_inception_assets() -> None:
    dates = pd.bdate_range("2024-01-02", periods=24)
    returns = pd.DataFrame({"EARLY": 0.002, "LATE": 0.005}, index=dates)
    returns.loc[dates[:8], "LATE"] = np.nan

    seen_columns: list[list[str]] = []

    def _recording_ew(train_r, val_r, prev_w, cfg):
        seen_columns.append(list(train_r.columns))
        w = pd.Series(1.0 / train_r.shape[1], index=train_r.columns, name="weight")
        return {"weights": w, "forecast_vol": 0.10}

    cfg = {
        "train_window": 6,
        "val_window": 4,
        "rebalance_freq": 6,
        "transaction_cost_bps": 0.0,
        "no_trade_band_l1": 0.0,
        "execution_mode": "realistic",
        "execution_lag_days": 1,
        "point_in_time_universe": True,
        "min_asset_history_days": 6,
    }
    artifacts = backtest.run_rolling_backtest(returns, {"ew": _recording_ew}, cfg)
    w_hist = artifacts["weights_history"]["ew"]

    # Reb 0 at idx=10: history [4:10] has NaNs in LATE -> only EARLY is active
    assert seen_columns[0] == ["EARLY"]
    assert np.isclose(float(w_hist.iloc[0]["EARLY"]), 1.0)
    assert np.isclose(float(w_hist.iloc[0]["LATE"]), 0.0)

    # Reb 1 at idx=16: history [10:16] has 0 NaNs in both -> both EARLY and LATE active
    assert seen_columns[1] == ["EARLY", "LATE"]
    assert np.isclose(float(w_hist.iloc[1]["EARLY"]), 0.5)
    assert np.isclose(float(w_hist.iloc[1]["LATE"]), 0.5)


def test_cash_excess_sharpe_exact_and_zero_for_cash_benchmark() -> None:
    dates = pd.bdate_range("2024-01-02", periods=6)
    rf = pd.Series([0.0002] * 6, index=dates, name="rf")
    r = pd.Series([0.0012, -0.0008, 0.0022, 0.0002, 0.0032, -0.0008], index=dates, name="p")

    # D = [0.001, -0.001, 0.002, 0.0, 0.003, -0.001] -> mean = 0.004/6, std = ddof=1
    d = np.array([0.001, -0.001, 0.002, 0.0, 0.003, -0.001])
    expected = float(np.sqrt(252.0) * d.mean() / d.std(ddof=1))

    assert np.isclose(backtest.cash_excess_sharpe(r, cash_returns=rf), expected, rtol=1e-12)
    assert backtest.cash_excess_sharpe(rf, cash_returns=rf) == 0.0


def test_max_drawdown_recovery_info_recovered_unrecovered_and_monotonic() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4)
    recovered_s = pd.Series([0.10, -0.20, 0.10, 0.15], index=dates)
    info = backtest.max_drawdown_recovery_info(recovered_s)
    assert np.isclose(float(info["max_drawdown"]), -0.20, atol=1e-12)
    assert info["peak_date"] == dates[0]
    assert info["trough_date"] == dates[1]
    assert info["recovery_date"] == dates[3]
    assert info["recovery_days"] == 2
    assert info["peak_to_recovery_days"] == 3
    assert info["recovered"] is True

    unrecovered_s = pd.Series([0.10, -0.20, 0.05], index=dates[:3])
    info_unrec = backtest.max_drawdown_recovery_info(unrecovered_s)
    assert info_unrec["recovered"] is False
    assert pd.isna(info_unrec["recovery_days"])
    assert pd.isna(info_unrec["recovery_date"])

    mono_s = pd.Series([0.01, 0.01, 0.01], index=dates[:3])
    info_mono = backtest.max_drawdown_recovery_info(mono_s)
    assert np.isclose(float(info_mono["max_drawdown"]), 0.0)
    assert info_mono["recovery_days"] == 0
    assert info_mono["recovered"] is True


def test_summarize_backtest_with_and_without_cash_returns() -> None:
    dates = pd.bdate_range("2024-01-02", periods=5)
    rf = pd.Series([0.0002, 0.0002, 0.0002, 0.0002, 0.0002], index=dates)
    daily_returns = pd.DataFrame(
        {
            "risky": [0.02, -0.01, 0.015, 0.005, 0.01],
            "tbill": rf.to_numpy(),
        },
        index=dates,
    )
    weights_history = {
        "risky": pd.DataFrame({"A": [0.6, 0.6], "B": [0.2, 0.2]}, index=dates[[0, 3]]),
        "tbill": pd.DataFrame({"A": [0.0, 0.0], "B": [0.0, 0.0]}, index=dates[[0, 3]]),
    }
    rebalance_results = pd.DataFrame(
        {
            "strategy": ["risky", "risky", "tbill", "tbill"],
            "turnover": [0.8, 0.05, 0.0, 0.0],
            "concentration": [0.4, 0.4, 0.0, 0.0],
            "top_3_weight_share": [0.8, 0.8, 0.0, 0.0],
            "realized_vol": [0.15, 0.14, 0.0, 0.0],
            "forecast_vol": [0.14, 0.14, 0.0, 0.0],
            "cash_weight": [0.2, 0.2, 1.0, 1.0],
        },
        index=dates[[0, 3, 0, 3]],
    )

    summary_with_rf = backtest.summarize_backtest(
        daily_returns=daily_returns,
        weights_history=weights_history,
        rebalance_results=rebalance_results,
        cash_returns=rf,
    )
    assert np.isclose(
        float(summary_with_rf.loc["risky", "sharpe_ratio"]),
        float(summary_with_rf.loc["risky", "cash_excess_sharpe"]),
        rtol=1e-12,
    )
    assert np.isclose(float(summary_with_rf.loc["tbill", "cash_excess_sharpe"]), 0.0)
    assert np.isclose(float(summary_with_rf.loc["risky", "average_cash_weight"]), 0.2)
    assert np.isclose(float(summary_with_rf.loc["tbill", "average_cash_weight"]), 1.0)
    assert summary_with_rf.loc["risky", "max_drawdown_recovery_days"] == 1

    summary_legacy = backtest.summarize_backtest(
        daily_returns=daily_returns,
        weights_history=weights_history,
        rebalance_results=rebalance_results,
    )
    assert np.isclose(
        float(summary_legacy.loc["risky", "sharpe_ratio"]),
        backtest.sharpe_ratio(daily_returns["risky"]),
        rtol=1e-12,
    )

    window_with_rf = backtest.summarize_backtest_window(
        daily_returns_window=daily_returns,
        weights_history=weights_history,
        rebalance_results=rebalance_results,
        start_date=dates[1],
        end_date=dates[4],
        cash_returns=rf,
    )
    expected_window_sr = backtest.cash_excess_sharpe(daily_returns.loc[dates[1]:dates[4], "risky"], cash_returns=rf)
    assert np.isclose(float(window_with_rf.loc["risky", "sharpe_ratio"]), expected_window_sr, rtol=1e-12)
    assert np.isclose(float(window_with_rf.loc["tbill", "cash_excess_sharpe"]), 0.0)


def test_load_or_download_tbill_series_falls_back_to_yahoo_irx_on_fred_timeout(monkeypatch, tmp_path) -> None:
    import requests

    fred_calls: list[tuple[str, int | None]] = []
    yahoo_calls: list[str] = []
    ts = [
        int(pd.Timestamp("2024-01-02 14:30:00", tz="UTC").timestamp()),
        int(pd.Timestamp("2024-01-03 14:30:00", tz="UTC").timestamp()),
    ]
    irx_payload = {
        "chart": {
            "result": [
                {
                    "timestamp": ts,
                    "indicators": {
                        "quote": [{"close": [5.22, 5.24]}],
                        "adjclose": [{"adjclose": [5.22, 5.24]}],
                    },
                }
            ],
            "error": None,
        }
    }

    class _FakeResp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return irx_payload

    def _fake_get(url, headers=None, timeout=None):
        if "fred.stlouisfed.org" in url:
            fred_calls.append((url, timeout))
            raise requests.Timeout("FRED timed out")
        if "finance.yahoo.com" in url and ("%5EIRX" in url or "^IRX" in url):
            yahoo_calls.append(url)
            return _FakeResp()
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(requests, "get", _fake_get)
    monkeypatch.setattr(data_mod.time, "sleep", lambda _s: None)

    cache_path = tmp_path / "tbill_fallback.parquet"
    series = data_mod.load_or_download_tbill_series(
        cash_data_path=cache_path,
        series_id="DTB3",
        start="2024-01-01",
        end="2024-01-05",
    )

    assert len(fred_calls) == 2
    assert all(timeout == 15 for _, timeout in fred_calls)
    assert len(yahoo_calls) == 1
    assert cache_path.exists()
    assert series.name == "DTB3"
    assert np.isclose(float(series.loc[pd.Timestamp("2024-01-02")]), 5.22)
    assert np.isclose(float(series.loc[pd.Timestamp("2024-01-03")]), 5.24)


def test_public_sha256_file_and_download_yahoo_v8_prices(monkeypatch, tmp_path) -> None:
    import requests

    sample_file = tmp_path / "sample.bin"
    sample_file.write_bytes(b"jean-mandate-spec")
    # Independent known SHA-256 of b"jean-mandate-spec"
    import hashlib

    expected_hex = hashlib.sha256(b"jean-mandate-spec").hexdigest()
    assert data_mod.sha256_file(sample_file) == expected_hex
    assert data_mod.sha256_file(str(sample_file)) == expected_hex

    ts = [int(pd.Timestamp("2024-01-02 14:30:00", tz="UTC").timestamp())]
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": ts,
                    "indicators": {
                        "quote": [{"close": [91.50]}],
                        "adjclose": [{"adjclose": [91.42]}],
                    },
                }
            ],
            "error": None,
        }
    }

    class _FakeResp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return payload

    monkeypatch.setattr(requests, "get", lambda *a, **kw: _FakeResp())
    df = data_mod.download_yahoo_v8_prices(["BIL"], start="2024-01-01", end="2024-01-05", auto_adjust=True)
    assert list(df.columns) == ["BIL"]
    assert np.allclose(df["BIL"].to_numpy(), [91.42])


