from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import backtest, baselines, strategies_2x2


def _make_synthetic_panel(
    n_days: int = 320,
    asset_daily_drifts: dict[str, float] | None = None,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    if asset_daily_drifts is None:
        asset_daily_drifts = {
            "SPY": 0.0006,
            "QQQ": 0.0008,
            "IWM": 0.0004,
            "EFA": 0.0003,
            "EEM": -0.0004,
            "TLT": -0.0005,
            "IEF": 0.0002,
            "LQD": 0.0002,
            "HYG": 0.0003,
            "GLD": 0.0005,
            "DBC": -0.0006,
            "VNQ": -0.0003,
        }
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    data = {}
    for col, drift in asset_daily_drifts.items():
        noise = rng.normal(0.0, 0.005, size=n_days)
        data[col] = drift + noise
    panel = pd.DataFrame(data, index=dates)
    train = panel.iloc[:68]
    val = panel.iloc[68:]
    return train, val


def test_trend_budget_and_total_portfolio_cap_across_eligibility_counts() -> None:
    """Total-portfolio 25% cap holds strictly for 0, 1, 2, 3, and 12 eligible ETFs."""
    tickers = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "HYG", "GLD", "DBC", "VNQ"]
    dates = pd.bdate_range("2019-01-02", periods=400)

    for k_pos in (0, 1, 2, 3, 12):
        rng = np.random.default_rng(100 + k_pos)
        panel = pd.DataFrame(index=dates, columns=tickers, dtype=float)
        for idx, col in enumerate(tickers):
            # Force exact trailing 252d compounded sign: positive for first k_pos, negative for rest
            drift = 0.0015 if idx < k_pos else -0.0015
            panel[col] = drift + rng.normal(0.0, 0.002, size=len(dates))

        train_r = panel.iloc[:148]
        val_r = panel.iloc[148:]  # exact 252 rows
        assert len(val_r) == 252

        info = strategies_2x2.compute_trend_eligibility_and_budget(
            train_returns=train_r,
            val_returns=val_r,
            upper_bound=0.25,
            trend_lookback_days=252,
            trend_skip_days=0,
            budget_reference="equal_weight",
        )
        assert info["eligible_count"] == k_pos
        expected_budget = min(k_pos / 12.0, 0.25 * k_pos)
        assert np.isclose(info["effective_budget"], expected_budget, atol=1e-12)
        assert np.isclose(info["cash_weight"], 1.0 - expected_budget, atol=1e-12)

        cfg = {
            "bounds": (0.0, 0.25),
            "cap_inverse_vol": True,
            "turnover_penalty": 0.001,
        }
        res_iv = strategies_2x2.trend_12m_capped_iv_strategy(train_r, val_r, None, cfg)
        w_iv = res_iv["weights"]

        assert list(w_iv.index) == tickers
        assert float(w_iv.min()) >= -1e-12
        assert float(w_iv.max()) <= 0.25 + 1e-9
        assert np.isclose(float(w_iv.sum()), expected_budget, atol=1e-9)
        if k_pos == 0:
            assert res_iv["status"] == "trend_all_cash"
        elif k_pos == 1:
            assert res_iv["status"] == "trend_single_asset"
            assert np.isclose(float(w_iv[tickers[0]]), expected_budget, atol=1e-12)
        else:
            # Ineligible ETFs must receive strictly 0.0 weight
            for col in tickers[k_pos:]:
                assert float(w_iv[col]) == 0.0


def test_trend_cap_binds_when_small_universe_or_capped_iv_reference() -> None:
    """When reference budget exceeds 0.25 * |E_t|, effective budget clips at 0.25 * |E_t|."""
    dates = pd.bdate_range("2020-01-02", periods=320)
    # 3 active assets, 1 passes trend -> equal_weight B_t = 1/3 = 0.3333 > 0.25 * 1
    panel = pd.DataFrame(
        {
            "SPY": np.full(320, 0.001),
            "IEF": np.full(320, -0.001),
            "GLD": np.full(320, -0.001),
        },
        index=dates,
    )
    train_r, val_r = panel.iloc[:68], panel.iloc[68:]
    info = strategies_2x2.compute_trend_eligibility_and_budget(
        train_returns=train_r,
        val_returns=val_r,
        upper_bound=0.25,
        budget_reference="equal_weight",
    )
    assert info["eligible_count"] == 1
    assert np.isclose(info["gross_budget"], 1.0 / 3.0, atol=1e-12)
    assert np.isclose(info["effective_budget"], 0.25, atol=1e-12)
    assert np.isclose(info["cash_weight"], 0.75, atol=1e-12)

    res = strategies_2x2.trend_12m_capped_iv_strategy(train_r, val_r, None, {"bounds": (0.0, 0.25)})
    assert float(res["weights"].max()) <= 0.25 + 1e-9
    assert np.isclose(float(res["weights"]["SPY"]), 0.25, atol=1e-12)
    assert np.isclose(float(res["weights"].sum()), 0.25, atol=1e-12)


def test_cash_tbill_and_static_60_40_benchmarks_in_rolling_backtest() -> None:
    """cash_tbill earns exact T-bill return with 0 turnover and 0 trade skips; static_60_40 holds 60/40."""
    dates = pd.bdate_range("2020-01-02", periods=40)
    rng = np.random.default_rng(7)
    returns = pd.DataFrame(
        {
            "SPY": rng.normal(0.0005, 0.01, size=40),
            "IEF": rng.normal(0.0002, 0.004, size=40),
            "GLD": rng.normal(0.0003, 0.007, size=40),
            "TLT": rng.normal(0.0001, 0.008, size=40),
        },
        index=dates,
    )
    cash = pd.Series(0.00015, index=dates, name="cash_return")
    cfg = {
        "train_window": 10,
        "val_window": 5,
        "rebalance_freq": 5,
        "transaction_cost_bps": 5.0,
        "no_trade_band_l1": 0.0,
        "full_rebalance_band_l1": 0.0,
        "bounds": (0.0, 0.25),
        "execution_mode": "realistic",
        "drift_weights": True,
        "execution_lag_days": 1,
        "allow_cash_sleeve": True,
    }
    strats = {
        "cash_tbill": strategies_2x2.cash_tbill_strategy,
        "static_60_40": strategies_2x2.static_60_40_strategy,
        "equal_weight": strategies_2x2.equal_weight_strategy,
    }
    art = backtest.run_rolling_backtest(returns, strats, cfg, cash_returns=cash)
    rb = art["rebalance_results"]

    cash_rb = rb[rb["strategy"] == "cash_tbill"]
    assert np.allclose(cash_rb["turnover"].to_numpy(), 0.0, atol=1e-12)
    assert np.allclose(cash_rb["cash_weight"].to_numpy(), 1.0, atol=1e-12)
    assert not cash_rb["trade_skipped"].any()
    cash_net = art["daily_returns"]["cash_tbill"]
    assert np.allclose(cash_net.to_numpy(), cash.loc[cash_net.index].to_numpy(), atol=1e-12)

    s6040_w = art["weights_history"]["static_60_40"]
    assert np.allclose(s6040_w["SPY"].to_numpy(), 0.60, atol=1e-12)
    assert np.allclose(s6040_w["IEF"].to_numpy(), 0.40, atol=1e-12)
    assert np.allclose(s6040_w["GLD"].to_numpy(), 0.0, atol=1e-12)
    assert np.allclose(s6040_w["TLT"].to_numpy(), 0.0, atol=1e-12)


def _fast_drmv_config() -> dict:
    from src.config import BacktestConfig

    cfg = BacktestConfig.from_yaml("configs/frozen_2x2_2016_2025.yaml").to_dict()
    cfg["drmv_delta_grid"] = [1e-4, 1e-3]
    cfg["drmv_alpha_bar_scale_grid"] = [0.5]
    cfg["drmv_covariance_methods"] = ["ledoit_wolf"]
    cfg["selection_sensitivity_top_k"] = 2
    return cfg


def test_trend_12m_drmv_and_capped_iv_share_identical_budget_and_25pct_cap() -> None:
    """trend_12m_drmv and trend_12m_capped_iv receive identical bar_B_t & cash share and obey <= 25% cap."""
    tickers = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "HYG", "GLD", "DBC", "VNQ"]
    dates = pd.bdate_range("2019-01-02", periods=400)
    cfg = _fast_drmv_config()

    for k_pos in (0, 1, 2, 3, 12):
        rng = np.random.default_rng(200 + k_pos)
        panel = pd.DataFrame(index=dates, columns=tickers, dtype=float)
        for idx, col in enumerate(tickers):
            drift = 0.0018 if idx < k_pos else -0.0018
            vol = 0.004 if idx % 2 == 0 else 0.012
            panel[col] = drift + rng.normal(0.0, vol, size=len(dates))

        train_r = panel.iloc[:148]
        val_r = panel.iloc[148:]
        prev_w = pd.Series(1.0 / 12.0, index=tickers, name="weight")

        res_iv = strategies_2x2.trend_12m_capped_iv_strategy(train_r, val_r, prev_w, cfg)
        res_drmv = strategies_2x2.trend_12m_drmv_strategy(train_r, val_r, prev_w, cfg)

        w_iv = res_iv["weights"]
        w_drmv = res_drmv["weights"]

        expected_budget = min(k_pos / 12.0, 0.25 * k_pos)
        assert np.isclose(float(w_iv.sum()), expected_budget, atol=1e-9)
        assert np.isclose(float(w_drmv.sum()), expected_budget, atol=1e-9)
        assert np.isclose(float(w_iv.sum()), float(w_drmv.sum()), atol=1e-9)
        assert float(w_iv.max()) <= 0.25 + 1e-9
        assert float(w_drmv.max()) <= 0.25 + 1e-9
        assert float(w_drmv.min()) >= -1e-12

        if k_pos == 0:
            assert res_drmv["status"] == "trend_all_cash"
        elif k_pos == 1:
            assert res_drmv["status"] == "trend_single_asset"
            pd.testing.assert_series_equal(w_iv, w_drmv, atol=1e-12)
        else:
            for col in tickers[k_pos:]:
                assert float(w_drmv[col]) == 0.0


def test_build_2x2_strategies_supports_sensitivity_overrides_and_truncation_invariance() -> None:
    """build_2x2_strategies supports lookback/skip/budget overrides and passes Chan Ex 3.6 truncation invariance."""
    train_r, val_r = _make_synthetic_panel(n_days=420, seed=42)
    full_returns = pd.concat([train_r, val_r], axis=0)
    cash = pd.Series(0.0001, index=full_returns.index, name="cash_return")

    # Verify lookback > len(val_r) and skip_days > 0 work seamlessly
    ret_13m = strategies_2x2.compute_trailing_trend_returns(train_r, val_r, lookback_days=273, skip_days=0)
    ret_skip = strategies_2x2.compute_trailing_trend_returns(train_r, val_r, lookback_days=231, skip_days=21)
    assert ret_13m.notna().all()
    assert ret_skip.notna().all()

    # Verify capped_iv reference budget differs cleanly from equal_weight when vols differ
    info_iv_ref = strategies_2x2.compute_trend_eligibility_and_budget(
        train_r, val_r, upper_bound=0.25, budget_reference="capped_iv"
    )
    assert 0.0 <= info_iv_ref["effective_budget"] <= 1.0

    # Chan (2021) Example 3.6 truncation invariance: truncating the final 60 days must leave prefix identical
    cfg = _fast_drmv_config()
    cfg.update(
        {
            "train_window": 120,
            "val_window": 120,
            "rebalance_freq": 21,
            "transaction_cost_bps": 5.0,
            "no_trade_band_l1": 0.0,
            "full_rebalance_band_l1": 0.0,
            "execution_mode": "realistic",
            "drift_weights": True,
            "execution_lag_days": 1,
            "allow_cash_sleeve": True,
            "point_in_time_universe": False,
        }
    )
    strats = strategies_2x2.build_2x2_strategies(
        include_benchmarks=True,
        trend_lookback_days=120,
    )
    art_full = backtest.run_rolling_backtest(full_returns, strats, cfg, cash_returns=cash)
    art_trunc = backtest.run_rolling_backtest(full_returns.iloc[:-60], strats, cfg, cash_returns=cash.iloc[:-60])

    common_dates = art_trunc["daily_returns"].index
    assert len(common_dates) > 0
    pd.testing.assert_frame_equal(
        art_full["daily_returns"].loc[common_dates],
        art_trunc["daily_returns"].loc[common_dates],
        atol=1e-12,
        rtol=1e-12,
    )
    for name in strategies_2x2.ALL_STRATEGIES:
        trunc_w = art_trunc["weights_history"][name]
        pd.testing.assert_frame_equal(
            art_full["weights_history"][name].loc[trunc_w.index],
            trunc_w,
            atol=1e-12,
            rtol=1e-12,
        )
        if name != "static_60_40":
            assert float(art_full["weights_history"][name].max().max()) <= 0.25 + 1e-9


def test_trial_log_schema_config_hash_save_append_and_phase1_backfill(tmp_path) -> None:
    """trial_log enforces the exact 19-column spec schema, hashes configs deterministically, and backfills Phase 1."""
    from pathlib import Path

    from src import trial_log

    expected_cols = [
        "trial_id",
        "timestamp_utc",
        "ticket",
        "phase",
        "window",
        "strategy_id",
        "category",
        "config_hash",
        "cost_bps",
        "execution_lag_days",
        "no_trade_band_l1",
        "parameter_notes",
        "net_cagr",
        "ann_vol",
        "cash_excess_sharpe",
        "daily_sharpe_excess",
        "max_drawdown",
        "cvar_5pct",
        "avg_turnover",
    ]
    assert list(trial_log.TRIAL_LOG_COLUMNS) == expected_cols

    h1 = trial_log.compute_config_hash({"b": 2, "a": (0.0, 0.25)})
    h2 = trial_log.compute_config_hash({"a": [0.0, 0.25], "b": 2})
    assert len(h1) == 16
    assert h1 == h2

    with pytest.raises(ValueError, match="category"):
        trial_log.validate_trial_record(
            {
                "trial_id": "T-1",
                "timestamp_utc": "2026-12-01T22:00:00Z",
                "ticket": "#6",
                "phase": "phase3_2x2",
                "window": "2016_2025",
                "strategy_id": "trend_12m_drmv",
                "category": "invalid_cat",
                "config_hash": h1,
                "cost_bps": 5.0,
                "execution_lag_days": 1,
                "no_trade_band_l1": 0.0,
                "parameter_notes": "base",
                "net_cagr": 0.08,
                "ann_vol": 0.08,
                "cash_excess_sharpe": 0.70,
                "daily_sharpe_excess": 0.70 / np.sqrt(252.0),
                "max_drawdown": -0.12,
                "cvar_5pct": -0.011,
                "avg_turnover": 0.15,
            }
        )

    phase1_df = trial_log.backfill_phase1_audit_trials(Path("results/phase1_audit"))
    assert list(phase1_df.columns) == expected_cols
    assert len(phase1_df) >= 20
    assert (phase1_df["phase"] == "phase1_audit").all()
    assert set(phase1_df["category"]).issubset(trial_log.ALLOWED_CATEGORIES)
    assert phase1_df["trial_id"].is_unique

    csv_path = tmp_path / "trial_log.csv"
    jsonl_path = tmp_path / "trial_log.jsonl"
    trial_log.save_trial_log(phase1_df, csv_path=csv_path, jsonl_path=jsonl_path)

    extra = trial_log.build_trial_record(
        trial_id="P3-2016_2025-0001",
        ticket="#6",
        phase="phase3_2x2",
        window="2016_2025",
        strategy_id="trend_12m_drmv",
        category="core_2x2",
        config_hash=h1,
        cost_bps=5.0,
        execution_lag_days=1,
        no_trade_band_l1=0.0,
        parameter_notes="base",
        net_cagr=0.08,
        ann_vol=0.08,
        cash_excess_sharpe=0.70,
        daily_sharpe_excess=0.70 / np.sqrt(252.0),
        max_drawdown=-0.12,
        cvar_5pct=-0.011,
        avg_turnover=0.15,
    )
    combined = trial_log.append_trial_log([extra], csv_path=csv_path, jsonl_path=jsonl_path)
    assert len(combined) == len(phase1_df) + 1
    reloaded = pd.read_csv(csv_path)
    assert list(reloaded.columns) == expected_cols
    assert len(reloaded) == len(combined)
    assert len(jsonl_path.read_text(encoding="utf-8").strip().splitlines()) == len(combined)


def test_run_frozen_2x2_analytics_helpers_and_manifest_verification() -> None:
    """Manifest verification, rolling 3y CAGR, 21d CVaR, and SPY/IEF factor betas match independent formulas."""
    from pathlib import Path

    from scripts import run_frozen_2x2

    manifest = run_frozen_2x2.verify_frozen_manifest(Path("data/frozen_2007_2025/manifest.json"))
    assert "files" in manifest

    # Constant daily return r_d such that (1 + r_d)^252 - 1 == 0.10 -> exact 3y rolling CAGR == 0.10
    r_const = (1.10 ** (1.0 / 252.0)) - 1.0
    dates = pd.bdate_range("2020-01-02", periods=800)
    df_ret = pd.DataFrame({"const10": np.full(800, r_const)}, index=dates)
    r3y = run_frozen_2x2.compute_rolling_3y_cagr(df_ret, window_days=756)
    valid_r3y = r3y["const10"].dropna()
    assert len(valid_r3y) == 800 - 756 + 1
    assert np.allclose(valid_r3y.to_numpy(), 0.10, atol=1e-12)

    # 21-day CVaR on constant -1% daily return -> exact (0.99^21 - 1)
    r_neg = pd.Series(np.full(100, -0.01), index=dates[:100])
    expected_21d = (0.99 ** 21) - 1.0
    assert np.isclose(run_frozen_2x2.compute_cvar_horizon(r_neg, horizon_days=21), expected_21d, atol=1e-12)

    # Multivariate SPY/IEF factor attribution recovers exact 0.60 / 0.40 betas and ~0 alpha
    rng = np.random.default_rng(7)
    spy = pd.Series(rng.normal(0.0004, 0.012, size=300), index=dates[:300], name="SPY")
    ief = pd.Series(rng.normal(0.0001, 0.005, size=300), index=dates[:300], name="IEF")
    rf = pd.Series(0.00005, index=dates[:300], name="cash_return")
    port = 0.60 * spy + 0.40 * ief
    attr = run_frozen_2x2.compute_factor_attribution(port, spy, ief, rf, nw_lags=5)
    assert np.isclose(attr["spy_beta"], 0.60, atol=1e-10)
    assert np.isclose(attr["ief_beta"], 0.40, atol=1e-10)
    assert np.isclose(attr["nw_alpha_annualized"], 0.0, atol=1e-10)
    assert np.isclose(attr["factor_r_squared"], 1.0, atol=1e-10)


def test_exported_phase3_2x2_artifacts_constraints_and_trial_log() -> None:
    """Exported results/phase3_2x2 artifacts cover all 8 strategies across both windows and obey all frozen constraints."""
    import json
    from pathlib import Path

    from src import trial_log

    out_dir = Path("results/phase3_2x2")
    required_files = [
        "summary_2016_2025.csv",
        "summary_2007_2015.csv",
        "summary_2007_2015_full.csv",
        "summary_2011_2015_balanced12.csv",
        "daily_returns_net_2016_2025.csv",
        "daily_returns_gross_2016_2025.csv",
        "rebalance_results_2016_2025.csv",
        "rolling_3y_cagr_2016_2025.csv",
        "exposure_summary_2016_2025.csv",
        "daily_returns_net_2007_2015.csv",
        "daily_returns_gross_2007_2015.csv",
        "rebalance_results_2007_2015.csv",
        "rolling_3y_cagr_2007_2015.csv",
        "exposure_summary_2007_2015.csv",
        "trial_log.csv",
        "trial_log.jsonl",
        "run_metadata.json",
    ]
    for fname in required_files:
        assert (out_dir / fname).exists(), f"Missing exported Phase 3 artifact: {out_dir / fname}"

    required_summary_cols = {
        "net_cagr",
        "annualized_return",
        "max_drawdown",
        "max_drawdown_recovery_days",
        "annualized_volatility",
        "cash_excess_sharpe",
        "cvar_5pct_daily",
        "cvar_5pct_21d",
        "average_concentration",
        "average_top_3_weight_share",
        "average_cash_weight",
        "avg_equity_exposure",
        "avg_duration_exposure",
        "avg_credit_exposure",
        "avg_real_assets_exposure",
        "spy_beta",
        "ief_beta",
        "average_turnover",
        "annualized_turnover",
        "trade_skip_fraction",
        "rolling_3y_cagr_min",
        "rolling_3y_cagr_median",
        "rolling_3y_cagr_max",
    }

    expected_strats = list(strategies_2x2.ALL_STRATEGIES)
    capped_strats = [s for s in expected_strats if s != "static_60_40"]

    for summary_name in ("summary_2016_2025.csv", "summary_2007_2015.csv", "summary_2011_2015_balanced12.csv"):
        df = pd.read_csv(out_dir / summary_name, index_col="strategy")
        assert list(df.index) == expected_strats
        missing_cols = required_summary_cols - set(df.columns)
        assert not missing_cols, f"{summary_name} missing required columns: {missing_cols}"
        # Zero trade skips (no_trade_band_l1 == 0.0)
        assert np.allclose(df["trade_skip_fraction"].to_numpy(), 0.0, atol=1e-12)
        # Strict 25% cap for all capped strategies
        assert float(df.loc[capped_strats, "max_single_asset_weight"].max()) <= 0.25 + 1e-9
        # Common cash budget across the trend-filtered pair
        assert np.isclose(
            float(df.loc["trend_12m_capped_iv", "average_cash_weight"]),
            float(df.loc["trend_12m_drmv", "average_cash_weight"]),
            atol=1e-12,
        )
        # cash_tbill invariants
        assert np.isclose(float(df.loc["cash_tbill", "average_turnover"]), 0.0, atol=1e-12)
        assert np.isclose(float(df.loc["cash_tbill", "average_cash_weight"]), 1.0, atol=1e-12)
        assert np.isclose(float(df.loc["cash_tbill", "cash_excess_sharpe"]), 0.0, atol=1e-12)

    # Per-rebalance verification across both windows
    for rb_name in ("rebalance_results_2016_2025.csv", "rebalance_results_2007_2015.csv"):
        rb = pd.read_csv(out_dir / rb_name, index_col=0, parse_dates=True)
        assert set(rb["strategy"].unique()) == set(expected_strats)
        assert not rb["trade_skipped"].astype(bool).any(), f"Unexpected skipped trades in {rb_name}"
        capped_rb = rb[rb["strategy"].isin(capped_strats)]
        assert float(capped_rb["max_single_asset_weight"].max()) <= 0.25 + 1e-9

        iv_cash = rb[rb["strategy"] == "trend_12m_capped_iv"]["cash_weight"].sort_index()
        drmv_cash = rb[rb["strategy"] == "trend_12m_drmv"]["cash_weight"].sort_index()
        pd.testing.assert_series_equal(iv_cash, drmv_cash, atol=1e-12, rtol=1e-12)

    # Trial log exact 19-column schema & completeness
    tlog = pd.read_csv(out_dir / "trial_log.csv")
    assert list(tlog.columns) == list(trial_log.TRIAL_LOG_COLUMNS)
    assert tlog["trial_id"].is_unique
    assert set(tlog["category"]).issubset(trial_log.ALLOWED_CATEGORIES)
    assert (tlog["phase"] == "phase1_audit").any()
    p3 = tlog[tlog["phase"] == "phase3_2x2"]
    assert {"2016_2025", "2007_2015_apr", "2007_2015_full", "2011_2015_balanced"} <= set(p3["window"])
    assert np.allclose(p3["no_trade_band_l1"].to_numpy(), 0.0, atol=1e-12)
    assert (p3["execution_lag_days"] == 1).all()

    meta = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["truncation_invariance_check"]["passed"] is True
    assert meta["configs"]["2007_2015_apr"]["first_rebalance_date"] == "2007-04-09"
    assert meta["configs"]["2007_2015_apr"]["oos_start"] == "2007-04-10"


def test_baselines_project_capped_simplex_worked_examples_and_overshoot_cleanup() -> None:
    """Shared baselines.project_capped_simplex matches water-filling worked examples and clips solver overshoot."""
    raw = pd.Series({"A0": 1000.0, "A1": 100.0, "A2": 50.0, "A3": 50.0, "A4": 25.0}, name="weight")
    proj = baselines.project_capped_simplex(raw, upper_bound=0.30, total_budget=1.0)
    expected = pd.Series({"A0": 0.30, "A1": 0.30, "A2": 0.16, "A3": 0.16, "A4": 0.08}, name="weight")
    pd.testing.assert_series_equal(proj, expected, atol=1e-12, rtol=1e-12)

    # Solver numerical overshoot above 0.25 gets redistributed cleanly
    overshoot = pd.Series({"A": 0.25008, "B": 0.24996, "C": 0.24996, "D": 0.25000})
    cleaned = baselines.project_capped_simplex(overshoot, upper_bound=0.25, total_budget=1.0)
    assert float(cleaned.max()) <= 0.25 + 1e-12
    assert np.isclose(float(cleaned.sum()), 1.0, atol=1e-12)

    # Partial budget & cap saturation
    partial = baselines.project_capped_simplex(pd.Series({"X": 0.9, "Y": 0.1}), upper_bound=0.25, total_budget=0.80)
    pd.testing.assert_series_equal(partial, pd.Series({"X": 0.25, "Y": 0.25}, name="weight"), atol=1e-12)

    # strategies_2x2 re-uses baselines.project_capped_simplex
    assert strategies_2x2.project_capped_simplex is baselines.project_capped_simplex


def test_passive_30_20_50_strategy_exact_weights_and_cash_sleeve() -> None:
    """passive_30_20_50 holds 30% SPY, 20% IEF, and 50% T-bill cash under realistic execution."""
    dates = pd.bdate_range("2020-01-02", periods=30)
    rng = np.random.default_rng(13)
    returns = pd.DataFrame(
        {
            "SPY": rng.normal(0.0005, 0.012, size=30),
            "IEF": rng.normal(0.0002, 0.004, size=30),
            "GLD": rng.normal(0.0003, 0.007, size=30),
        },
        index=dates,
    )
    cash = pd.Series(0.00015, index=dates, name="cash_return")
    cfg = {
        "train_window": 8,
        "val_window": 4,
        "rebalance_freq": 5,
        "transaction_cost_bps": 5.0,
        "no_trade_band_l1": 0.0,
        "full_rebalance_band_l1": 0.0,
        "execution_mode": "realistic",
        "drift_weights": True,
        "execution_lag_days": 1,
        "allow_cash_sleeve": True,
    }
    art = backtest.run_rolling_backtest(
        returns,
        {"passive_30_20_50": strategies_2x2.passive_30_20_50_strategy},
        cfg,
        cash_returns=cash,
    )
    w_hist = art["weights_history"]["passive_30_20_50"]
    rb = art["rebalance_results"]
    assert np.allclose(w_hist["SPY"].to_numpy(), 0.30, atol=1e-12)
    assert np.allclose(w_hist["IEF"].to_numpy(), 0.20, atol=1e-12)
    assert np.allclose(w_hist["GLD"].to_numpy(), 0.00, atol=1e-12)
    assert np.allclose(rb["cash_weight"].to_numpy(), 0.50, atol=1e-12)


def test_trial_record_dataclass_slots_schema_and_dataframe_roundtrip() -> None:
    """TrialRecord is a slotted dataclass matching the 19-column schema and round-trips through records_to_dataframe."""
    from dataclasses import fields, is_dataclass

    from src import trial_log

    assert is_dataclass(trial_log.TrialRecord)
    assert hasattr(trial_log.TrialRecord, "__slots__")
    assert tuple(f.name for f in fields(trial_log.TrialRecord)) == trial_log.TRIAL_LOG_COLUMNS

    rec = trial_log.TrialRecord(
        trial_id="P3-2016_2025-0001",
        timestamp_utc="2026-12-01T22:00:00Z",
        ticket="#6",
        phase="phase3_2x2",
        window="2016_2025",
        strategy_id="trend_12m_drmv",
        category="core_2x2",
        config_hash="0123456789abcdef",
        cost_bps=5.0,
        execution_lag_days=1,
        no_trade_band_l1=0.0,
        parameter_notes="base",
        net_cagr=0.0485,
        ann_vol=0.0478,
        cash_excess_sharpe=0.554,
        daily_sharpe_excess=0.554 / np.sqrt(252.0),
        max_drawdown=-0.1075,
        cvar_5pct=-0.0073,
        avg_turnover=0.159,
    )
    as_dict = rec.to_dict()
    assert tuple(as_dict.keys()) == trial_log.TRIAL_LOG_COLUMNS
    frame = trial_log.records_to_dataframe([rec])
    assert list(frame.columns) == list(trial_log.TRIAL_LOG_COLUMNS)
    assert frame.iloc[0]["trial_id"] == "P3-2016_2025-0001"

    with pytest.raises(ValueError, match="category"):
        trial_log.TrialRecord(**{**as_dict, "category": "bogus"})


def test_experiment_io_shared_helpers_and_reexports() -> None:
    """Shared manifest/data/window/CVaR helpers live in src.experiment_io and are re-exported by run_frozen_2x2."""
    from pathlib import Path

    from scripts import run_frozen_2x2
    from src import experiment_io

    manifest = experiment_io.verify_frozen_manifest(Path("data/frozen_2007_2025/manifest.json"))
    assert "files" in manifest

    dates = pd.bdate_range("2020-01-02", periods=60)
    r_neg = pd.Series(np.full(60, -0.01), index=dates)
    assert np.isclose(experiment_io.compute_cvar_horizon(r_neg, horizon_days=21), (0.99**21) - 1.0, atol=1e-12)

    assert run_frozen_2x2.verify_frozen_manifest is experiment_io.verify_frozen_manifest
    assert run_frozen_2x2.load_window_market_data is experiment_io.load_window_market_data
    assert run_frozen_2x2.compute_cvar_horizon is experiment_io.compute_cvar_horizon
    assert run_frozen_2x2.slice_window_artifacts is experiment_io.slice_window_artifacts
    assert run_frozen_2x2.enrich_rebalance_results is experiment_io.enrich_rebalance_results







