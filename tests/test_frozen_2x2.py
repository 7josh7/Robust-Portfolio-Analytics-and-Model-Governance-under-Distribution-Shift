from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import baselines, evaluation, selection, trend


def test_capped_inverse_volatility_weight_enforces_cap_and_redistributes():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2020-01-01", periods=100, freq="B")
    # Asset A has tiny vol (would exceed 25% uncapped), B/C/D/E have higher vol
    returns = pd.DataFrame(
        {
            "A": rng.normal(0.0, 0.001, size=100),
            "B": rng.normal(0.0, 0.010, size=100),
            "C": rng.normal(0.0, 0.015, size=100),
            "D": rng.normal(0.0, 0.020, size=100),
            "E": rng.normal(0.0, 0.025, size=100),
        },
        index=dates,
    )

    weights = baselines.capped_inverse_volatility_weight(returns, lower_bound=0.0, upper_bound=0.25)

    assert np.isclose(weights.sum(), 1.0, atol=1e-9)
    assert (weights >= -1e-12).all()
    assert (weights <= 0.25 + 1e-9).all()
    # A and B should be capped at 0.25
    assert np.isclose(weights["A"], 0.25, atol=1e-6)
    assert np.isclose(weights["B"], 0.25, atol=1e-6)
    # Uncapped assets C and D should preserve their inverse-vol ratio
    vol = returns.std()
    expected_ratio = (1.0 / vol["C"]) / (1.0 / vol["D"])
    assert np.isclose(weights["C"] / weights["D"], expected_ratio, rtol=1e-6)


def test_tune_drmv_respects_target_budget_and_total_portfolio_cap():
    rng = np.random.default_rng(11)
    dates = pd.date_range("2020-01-01", periods=180, freq="B")
    returns = pd.DataFrame(
        rng.normal(0.0004, 0.01, size=(180, 3)),
        index=dates,
        columns=["SPY", "IEF", "GLD"],
    )
    train = returns.iloc[:120]
    val = returns.iloc[120:]

    result = selection.tune_drmv_regularized_min_variance(
        train_returns=train,
        val_returns=val,
        delta_grid=[1e-4, 1e-3],
        alpha_bar_scale_grid=[0.5, 1.0],
        covariance_methods=["ledoit_wolf"],
        bounds=(0.0, 0.25),
        target_budget=0.45,
    )

    weights = result["weights"]
    assert np.isclose(weights.sum(), 0.45, atol=1e-5)
    assert (weights >= -1e-9).all()
    assert (weights <= 0.25 + 1e-6).all()


def test_trend_12m_inverse_vol_moves_ineligible_budget_to_cash():
    dates = pd.date_range("2020-01-01", periods=252, freq="B")
    # 5 assets: A, B trending up; C, D, E trending down
    returns = pd.DataFrame(
        {
            "A": np.full(252, 0.001),
            "B": np.full(252, 0.0005),
            "C": np.full(252, -0.001),
            "D": np.full(252, -0.001),
            "E": np.full(252, -0.001),
        },
        index=dates,
    )
    # Add tiny noise so std > 0
    rng = np.random.default_rng(7)
    returns = returns + rng.normal(0.0, 0.002, size=returns.shape)
    cfg = {
        "bounds": (0.0, 0.25),
        "trend_lookback_days": 252,
        "trend_skip_days": 0,
        "trend_threshold": 0.0,
    }
    ref = baselines.capped_inverse_volatility_weight(returns, lower_bound=0.0, upper_bound=0.25)
    res = trend.trend_12m_inverse_vol_strategy(pd.DataFrame(columns=returns.columns), returns, None, cfg)
    w = res["weights"]

    assert np.isclose(w["A"], ref["A"], atol=1e-9)
    assert np.isclose(w["B"], ref["B"], atol=1e-9)
    assert np.allclose(w[["C", "D", "E"]], 0.0)
    assert np.isclose(w.sum(), ref[["A", "B"]].sum(), atol=1e-9)
    assert w.sum() < 0.6


def test_trend_12m_drmv_handles_zero_one_and_multiple_eligible_assets():
    rng = np.random.default_rng(21)
    dates = pd.date_range("2019-01-01", periods=300, freq="B")
    base_cfg = {
        "bounds": (0.0, 0.25),
        "trend_lookback_days": 252,
        "trend_skip_days": 0,
        "trend_threshold": 0.0,
        "drmv_delta_grid": [1e-4, 1e-3],
        "drmv_alpha_bar_scale_grid": [0.5],
        "drmv_covariance_methods": ["ledoit_wolf"],
        "turnover_penalty": 0.001,
        "drmv_p_norm": 2,
        "drmv_target_method": "benchmark_fraction",
        "drmv_target_scale": 0.50,
        "target_return_quantile": 0.40,
        "fixed_target_return": 0.0002,
        "drmv_alpha_bar_rule": "delta_adjusted",
        "selection_turnover_penalty_weight": 1.0,
        "selection_risk_gap_penalty_weight": 2.0,
        "selection_constraint_penalty_weight": 1.0,
        "selection_fallback_penalty_weight": 10.0,
        "selection_sensitivity_penalty_weight": 0.0,
        "selection_corruption_penalty_weight": 0.0,
        "selection_stress_penalty_weight": 0.0,
        "selection_concentration_penalty_weight": 0.0,
        "selection_drawdown_penalty_weight": 0.0,
        "selection_mean_perturbation_scale": 0.25,
        "selection_covariance_perturbation_scale": 0.20,
        "selection_corruption_noise_scale": 0.15,
        "selection_stress_quantile": 0.25,
        "selection_sensitivity_top_k": 5,
        "robust_validation_metric": "composite",
        "drmv_calibration_mode": "practical",
        "drmv_objective_mode": "production",
    }

    # Case 1: 0 eligible assets -> 100% cash
    down = pd.DataFrame(rng.normal(-0.002, 0.005, size=(300, 5)), index=dates, columns=["A", "B", "C", "D", "E"])
    res0 = trend.trend_12m_drmv_regularized_strategy(down.iloc[:150], down.iloc[150:], None, base_cfg)
    assert np.allclose(res0["weights"], 0.0)

    # Case 2: 1 eligible asset -> min(w_ref[A], 0.25)
    one_up = down.copy()
    one_up["A"] = rng.normal(0.002, 0.005, size=300)
    ref1 = baselines.capped_inverse_volatility_weight(one_up.tail(252), lower_bound=0.0, upper_bound=0.25)
    res1 = trend.trend_12m_drmv_regularized_strategy(one_up.iloc[:150], one_up.iloc[150:], None, base_cfg)
    assert np.isclose(res1["weights"]["A"], min(ref1["A"], 0.25), atol=1e-6)
    assert np.allclose(res1["weights"][["B", "C", "D", "E"]], 0.0)

    # Case 3: 3 eligible assets -> sum <= 0.75, matches eligible budget B_t
    three_up = one_up.copy()
    three_up["B"] = rng.normal(0.002, 0.005, size=300)
    three_up["C"] = rng.normal(0.002, 0.005, size=300)
    res3 = trend.trend_12m_drmv_regularized_strategy(three_up.iloc[:150], three_up.iloc[150:], None, base_cfg)
    w3 = res3["weights"]
    assert (w3 >= -1e-9).all()
    assert (w3 <= 0.25 + 1e-6).all()
    assert np.allclose(w3[["D", "E"]], 0.0)
    assert 0.4 < w3.sum() <= 0.75 + 1e-6


def test_drawdown_recovery_and_rolling_3y_and_betas():
    dates = pd.date_range("2020-01-01", periods=10, freq="B")
    # Peak at idx 1 (1.10), drop to idx 3 (0.88), recover at idx 6 (1.10+)
    r = pd.Series([0.0, 0.10, -0.10, -0.111111111, 0.10, 0.10, 0.05, 0.01, 0.0, 0.0], index=dates)
    stats = evaluation.drawdown_recovery_stats(r)
    assert stats["recovered"] is True
    assert stats["recovery_days"] == 5  # idx 6 - idx 1 = 5 trading days

    # Rolling 3-day annualized return check
    roll = evaluation.rolling_annualized_returns(r, window=3, periods_per_year=252).dropna()
    expected_first = ((1.0 + r.iloc[:3]).prod() ** (252.0 / 3.0)) - 1.0
    assert np.isclose(roll.iloc[0], expected_first, rtol=1e-9)

    # Factor betas: 0.6 * SPY + 0.4 * TLT
    rng = np.random.default_rng(7)
    d2 = pd.date_range("2020-01-01", periods=100, freq="B")
    factors = pd.DataFrame({"SPY": rng.normal(0.0, 0.01, 100), "TLT": rng.normal(0.0, 0.01, 100)}, index=d2)
    strat = 0.6 * factors["SPY"] + 0.4 * factors["TLT"]
    betas = evaluation.compute_factor_betas(strat, factors)
    assert np.isclose(betas["SPY"], 0.6, atol=1e-6)
    assert np.isclose(betas["TLT"], 0.4, atol=1e-6)


def test_frozen_2x2_trial_log_schema_and_strategy_map():
    from scripts import run_frozen_2x2

    strategies = run_frozen_2x2.build_core_and_benchmark_strategies()
    assert set(strategies.keys()) == {
        "always_eligible_inverse_vol",
        "always_eligible_drmv_regularized",
        "trend_12m_inverse_vol",
        "trend_12m_drmv_regularized",
        "cash_tbill_only",
        "equal_weight",
        "shrinkage_min_var",
        "static_60_40_spy_ief",
    }
    expected_cols = [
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
    assert run_frozen_2x2.TRIAL_LOG_COLUMNS == expected_cols
