from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import evaluation, reporting


def test_audit_full_log_dsr_monotonically_penalizes_larger_trial_pools():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-01", periods=500)
    cash = pd.Series(0.0001, index=dates, name="cash_tbill_only")
    daily_returns = pd.DataFrame(
        {
            "trend_12m_drmv_regularized": 0.00045 + rng.normal(0.0, 0.004, len(dates)),
            "always_eligible_drmv_regularized": 0.00040 + rng.normal(0.0, 0.005, len(dates)),
            "equal_weight": 0.00038 + rng.normal(0.0, 0.006, len(dates)),
            "cash_tbill_only": cash.values,
        },
        index=dates,
    )

    # Construct a synthetic trial log with 8 core trials (2 windows) + extra sensitivity trials
    rows = []
    tid = 1
    for w_name, n_extra in [("development_2016_2025", 10), ("stress_2011_2015", 12)]:
        for strat, is_core, is_bench, sr in [
            ("trend_12m_drmv_regularized", True, False, 0.66),
            ("always_eligible_drmv_regularized", True, False, 0.63),
            ("equal_weight", False, True, 0.63),
            ("cash_tbill_only", False, True, np.nan),
        ]:
            rows.append(
                {
                    "trial_id": tid,
                    "window_name": w_name,
                    "strategy_name": strat,
                    "is_core_2x2": is_core,
                    "is_benchmark": is_bench,
                    "cash_excess_sharpe": sr,
                    "notes": "base_frozen_spec",
                }
            )
            tid += 1
        for k in range(n_extra):
            rows.append(
                {
                    "trial_id": tid,
                    "window_name": w_name,
                    "strategy_name": "trend_12m_drmv_regularized",
                    "is_core_2x2": False,
                    "is_benchmark": False,
                    "cash_excess_sharpe": 0.50 + 0.02 * (k % 5),
                    "notes": f"sens_{k}",
                }
            )
            tid += 1

    trial_log = pd.DataFrame(rows)
    out = reporting.audit_full_log_dsr(
        trial_log=trial_log,
        daily_returns=daily_returns,
        cash_returns=cash,
        window_name="development_2016_2025",
    )

    assert "trend_12m_drmv_regularized" in out.index
    assert "cash_tbill_only" not in out.index
    row = out.loc["trend_12m_drmv_regularized"]
    assert row["n_core"] == 3
    assert row["n_dev_noncash"] == 13
    assert row["n_full_noncash"] == 28
    assert row["n_full_total"] == len(trial_log)
    # Larger N with positive variance should yield lower (more penalized) DSR
    assert row["dsr_core"] >= row["dsr_dev_noncash"] >= row["dsr_full_total"]
    # Independent check against evaluation.expected_max_sharpe for N=len(trial_log)
    all_daily_sr = trial_log["cash_excess_sharpe"].dropna() / np.sqrt(252)
    sr0_expected = evaluation.expected_max_sharpe(len(trial_log), float(np.var(all_daily_sr, ddof=1)))
    psr_expected = evaluation.probabilistic_sharpe_ratio(
        daily_returns["trend_12m_drmv_regularized"],
        sr_benchmark_daily=sr0_expected,
        cash_returns=cash,
    )
    assert np.isclose(row["dsr_full_total"], psr_expected, atol=1e-12)


def test_plot_return_drawdown_frontier_creates_nonempty_png(tmp_path: Path):
    summary_dev = pd.DataFrame(
        {
            "strategy_name": [
                "always_eligible_inverse_vol",
                "always_eligible_drmv_regularized",
                "trend_12m_inverse_vol",
                "trend_12m_drmv_regularized",
                "equal_weight",
                "static_60_40_spy_ief",
                "cash_tbill_only",
            ],
            "net_cagr": [0.0684, 0.0714, 0.0495, 0.0589, 0.0875, 0.0967, 0.0224],
            "max_drawdown": [-0.2099, -0.1989, -0.1418, -0.1090, -0.2215, -0.2117, 0.0],
        }
    ).set_index("strategy_name")

    out_png = tmp_path / "return_drawdown_frontier.png"
    result_path = reporting.plot_return_drawdown_frontier(
        summary_dev=summary_dev,
        output_path=out_png,
        reference_points=[
            {"label": "sample_mv (legacy 35% cap)", "net_cagr": 0.1348, "max_drawdown": -0.3002},
        ],
    )
    assert result_path == out_png
    assert out_png.exists()
    assert out_png.stat().st_size > 10_000


def test_plot_stress_and_sensitivity_creates_nonempty_png(tmp_path: Path):
    stress = pd.DataFrame(
        {
            "subwindow": ["covid_2020", "covid_2020", "inflation_rate_hike_2022", "inflation_rate_hike_2022"],
            "strategy": [
                "trend_12m_drmv_regularized",
                "always_eligible_drmv_regularized",
                "trend_12m_drmv_regularized",
                "always_eligible_drmv_regularized",
            ],
            "cum_return": [-0.0152, -0.0325, 0.0088, -0.1871],
            "max_drawdown": [-0.1090, -0.1549, -0.0271, -0.1823],
        }
    )
    costs = pd.DataFrame(
        {
            "window_name": ["development_2016_2025"] * 4,
            "cost_bps": [0.0, 5.0, 15.0, 25.0],
            "strategy": ["trend_12m_drmv_regularized"] * 4,
            "net_cagr": [0.0598, 0.0589, 0.0571, 0.0554],
            "cash_excess_sharpe": [0.673, 0.658, 0.627, 0.597],
        }
    )
    lookback = pd.DataFrame(
        {
            "window_name": ["development_2016_2025"] * 2,
            "trend_lookback_days": [189, 315],
            "strategy": ["trend_12m_drmv_regularized"] * 2,
            "net_cagr": [0.0518, 0.0656],
            "cash_excess_sharpe": [0.579, 0.755],
        }
    )
    out_png = tmp_path / "stress_and_sensitivity.png"
    res = reporting.plot_stress_and_sensitivity(
        stress_subwindows=stress,
        sensitivity_costs=costs,
        sensitivity_lookback=lookback,
        output_path=out_png,
    )
    assert res == out_png
    assert out_png.exists()
    assert out_png.stat().st_size > 10_000
