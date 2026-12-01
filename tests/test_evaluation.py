from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import evaluation


def test_jobson_korkie_memmel_matches_independent_formula_and_zero_variance_for_identical_series() -> None:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=500, freq="B")
    ra = pd.Series(rng.normal(0.0005, 0.01, size=len(dates)), index=dates, name="A")
    rb = pd.Series(rng.normal(0.0002, 0.01, size=len(dates)), index=dates, name="B")

    # Identical series: SR_a == SR_b and rho == 1 -> theta == 0 -> z_stat is NaN (not negative-theta bug)
    same = evaluation.jobson_korkie_memmel_test(ra, ra)
    assert np.isclose(same["sr_diff_annualized"], 0.0)
    assert np.isnan(same["z_stat"])

    # Independent check of Memmel (2003) Eq. (3):
    # theta = (1/n) * (2*(1 - rho) + 0.5*(sr_a^2 + sr_b^2 - 2*sr_a*sr_b*rho^2))
    res = evaluation.jobson_korkie_memmel_test(ra, rb)
    sra = float(ra.mean() / ra.std(ddof=1))
    srb = float(rb.mean() / rb.std(ddof=1))
    rho = float(ra.corr(rb))
    expected_theta = (1.0 / len(dates)) * (
        2.0 * (1.0 - rho) + 0.5 * (sra**2 + srb**2 - 2.0 * sra * srb * rho**2)
    )
    expected_z = (sra - srb) / np.sqrt(expected_theta)
    assert np.isclose(res["z_stat"], expected_z, rtol=1e-10)
    assert 0.0 <= res["p_value"] <= 1.0


def test_probabilistic_and_deflated_sharpe_ratio_with_and_without_cash() -> None:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=500, freq="B")
    r = pd.Series(rng.normal(0.0015, 0.01, size=len(dates)), index=dates, name="strat")
    rf = pd.Series(0.0002, index=dates, name="cash")

    psr_total = evaluation.probabilistic_sharpe_ratio(r, sr_benchmark_daily=0.0)
    psr_excess = evaluation.probabilistic_sharpe_ratio(r, sr_benchmark_daily=0.0, cash_returns=rf)
    assert 0.5 < psr_excess < psr_total < 1.0

    # Single-trial edge case in deflated_sharpe_ratio should not produce NaN sr0
    dsr_single = evaluation.deflated_sharpe_ratio(r, pd.Series([0.08]))
    assert dsr_single["sr0_daily"] == 0.0
    assert np.isclose(dsr_single["dsr"], psr_total)

    # Multiple trials lowers DSR relative to single-trial PSR
    dsr_multi = evaluation.deflated_sharpe_ratio(
        r, pd.Series([0.02, 0.05, 0.08, 0.10, 0.12]), cash_returns=rf
    )
    assert dsr_multi["sr0_daily"] > 0.0
    assert dsr_multi["dsr"] < psr_excess


def test_bootstrap_summary_and_pairwise_sharpe_tests_support_cash_excess() -> None:
    rng = np.random.default_rng(123)
    dates = pd.date_range("2021-01-01", periods=300, freq="B")
    rf = pd.Series(0.00015, index=dates, name="cash")
    base = rng.normal(0.0004, 0.01, size=len(dates))
    df = pd.DataFrame(
        {
            "winner": base + 0.0015,
            "baseline": base,
        },
        index=dates,
    )

    summary = evaluation.bootstrap_summary_table(df, n_boot=300, avg_block=10.0, seed=7, cash_returns=rf)
    assert {"cash_excess_sharpe", "cash_excess_sharpe_lo", "cash_excess_sharpe_hi"} <= set(summary.columns)
    for strat in df.columns:
        row = summary.loc[strat]
        assert row["sharpe_lo"] <= row["sharpe"] <= row["sharpe_hi"]
        assert row["cash_excess_sharpe_lo"] <= row["cash_excess_sharpe"] <= row["cash_excess_sharpe_hi"]
        assert row["cash_excess_sharpe"] < row["sharpe"]

    pairwise = evaluation.pairwise_sharpe_tests(
        df, candidates=["winner"], benchmarks=["baseline"], n_boot=300, avg_block=10.0, seed=7, cash_returns=rf
    )
    assert len(pairwise) == 1
    assert float(pairwise.iloc[0]["sr_diff_annualized"]) > 0.0
    assert float(pairwise.iloc[0]["boot_p_value"]) < 0.05
    assert float(pairwise.iloc[0]["jkm_p_value"]) < 0.05


def test_newey_west_alpha_recovers_planted_capm_alpha_and_beta() -> None:
    rng = np.random.default_rng(99)
    dates = pd.date_range("2020-01-01", periods=400, freq="B")
    rf = pd.Series(0.0001, index=dates, name="cash")
    bench_excess = pd.Series(rng.normal(0.0003, 0.01, size=len(dates)), index=dates)
    noise = pd.Series(rng.normal(0.0, 0.002, size=len(dates)), index=dates)
    planted_daily_alpha = 0.0002
    planted_beta = 0.8
    strat_excess = planted_daily_alpha + planted_beta * bench_excess + noise

    bench = bench_excess + rf
    strat = strat_excess + rf

    res = evaluation.newey_west_alpha(strat, bench, lags=5, cash_returns=rf)
    assert np.isclose(res["alpha_annualized"], planted_daily_alpha * 252, atol=0.03)
    assert np.isclose(res["beta"], planted_beta, atol=0.05)

    tbl = evaluation.alpha_table(
        pd.DataFrame({"strat": strat, "bench": bench}),
        candidates=["strat"],
        benchmark="bench",
        lags=5,
        cash_returns=rf,
    )
    assert np.isclose(float(tbl.loc["strat", "beta"]), res["beta"])


def test_cost_sensitivity_and_conditional_tables_monotonic_with_cash_excess_sharpe() -> None:
    dates = pd.date_range("2023-01-01", periods=100, freq="B")
    rng = np.random.default_rng(5)
    gross = pd.DataFrame(
        {"s1": rng.normal(0.0006, 0.008, size=len(dates))},
        index=dates,
    )
    rf = pd.Series(0.0001, index=dates, name="cash")
    rb_dates = dates[::20]
    rebalance_results = pd.DataFrame(
        {
            "strategy": ["s1"] * len(rb_dates),
            "turnover": [0.5] * len(rb_dates),
        },
        index=rb_dates,
    )

    cost_tbl = evaluation.cost_sensitivity_table(
        gross, rebalance_results, bps_grid=(0.0, 10.0, 50.0), cash_returns=rf
    )
    assert "cash_excess_sharpe" in cost_tbl.columns
    assert cost_tbl["ann_return"].is_monotonic_decreasing
    assert cost_tbl["cash_excess_sharpe"].is_monotonic_decreasing

    regimes = evaluation.build_volatility_regimes(gross["s1"], lookback=20)
    cond_tbl = evaluation.conditional_performance_table(gross, regimes, cash_returns=rf)
    assert "cash_excess_sharpe" in cond_tbl.columns

    win_tbl = evaluation.window_performance_table(
        gross, {"full": (str(dates[0].date()), str(dates[-1].date()))}, cash_returns=rf
    )
    assert "cash_excess_sharpe" in win_tbl.columns
