from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sstats

from src import evaluation as eval_mod


def test_jobson_korkie_memmel_uses_exact_memmel_2003_variance_and_cash_returns() -> None:
    rng = np.random.default_rng(42)
    n = 252
    dates = pd.bdate_range("2023-01-02", periods=n)

    # Strongly correlated positive-Sharpe series where buggy -(1 + rho^2) yields negative theta!
    base = rng.normal(0.0020, 0.0050, size=n)
    ra = pd.Series(base, index=dates, name="a")
    rb = pd.Series(base + rng.normal(-0.0002, 0.0003, size=n), index=dates, name="b")

    res = eval_mod.jobson_korkie_memmel_test(ra, rb)

    sra = float(ra.mean() / ra.std(ddof=1))
    srb = float(rb.mean() / rb.std(ddof=1))
    rho = float(ra.corr(rb))
    # Memmel (2003) Eq. (1): theta = (1/n) * [2(1 - rho) + 0.5*(sra^2 + srb^2) - sra*srb*rho^2]
    expected_theta = (1.0 / n) * (2.0 * (1.0 - rho) + 0.5 * (sra**2 + srb**2) - sra * srb * (rho**2))
    expected_z = (sra - srb) / np.sqrt(expected_theta)
    expected_p = float(2.0 * (1.0 - sstats.norm.cdf(abs(expected_z))))

    assert np.isfinite(res["z_stat"])
    assert np.isclose(res["sr_diff_annualized"], (sra - srb) * np.sqrt(252.0), rtol=1e-12)
    assert np.isclose(res["z_stat"], expected_z, rtol=1e-12)
    assert np.isclose(res["p_value"], expected_p, rtol=1e-12)

    # Shift-invariance with dated cash_returns: adding rf to both ra and rb and passing cash_returns=rf
    # must reproduce the exact same excess-return test statistic.
    rf = pd.Series(np.linspace(0.0001, 0.0003, n), index=dates, name="rf")
    res_excess = eval_mod.jobson_korkie_memmel_test(ra + rf, rb + rf, cash_returns=rf)
    assert np.isclose(res_excess["sr_diff_annualized"], res["sr_diff_annualized"], rtol=1e-12)
    assert np.isclose(res_excess["z_stat"], res["z_stat"], rtol=1e-12)
    assert np.isclose(res_excess["p_value"], res["p_value"], rtol=1e-12)


def test_pairwise_and_bootstrap_sharpe_difference_support_cash_returns() -> None:
    rng = np.random.default_rng(123)
    n = 300
    dates = pd.bdate_range("2023-01-02", periods=n)
    rf = pd.Series(np.linspace(0.00005, 0.00025, n), index=dates, name="rf")

    excess_a = pd.Series(rng.normal(0.0012, 0.008, size=n), index=dates)
    excess_b = pd.Series(rng.normal(0.0001, 0.008, size=n), index=dates)

    boot_raw = eval_mod.bootstrap_sharpe_difference_test(excess_a, excess_b, n_boot=400, avg_block=10.0, seed=7)
    boot_rf = eval_mod.bootstrap_sharpe_difference_test(
        excess_a + rf, excess_b + rf, n_boot=400, avg_block=10.0, seed=7, cash_returns=rf
    )
    assert np.isclose(boot_rf["sr_diff_annualized"], boot_raw["sr_diff_annualized"], rtol=1e-12)
    assert np.isclose(boot_rf["boot_se_annualized"], boot_raw["boot_se_annualized"], rtol=1e-12)
    assert np.isclose(boot_rf["p_value"], boot_raw["p_value"], rtol=1e-12)
    assert boot_rf["ci_lo_annualized"] < boot_rf["sr_diff_annualized"] < boot_rf["ci_hi_annualized"]

    # Comparing a strategy directly against a cash benchmark should not fail with NaN
    daily_returns = pd.DataFrame({"strat_a": excess_a + rf, "cash": rf}, index=dates)
    table = eval_mod.pairwise_sharpe_tests(
        daily_returns=daily_returns,
        candidates=["strat_a"],
        benchmarks=["cash"],
        n_boot=300,
        avg_block=10.0,
        seed=7,
        cash_returns=rf,
    )
    expected_sr_a = float(excess_a.mean() / excess_a.std(ddof=1) * np.sqrt(252.0))
    assert len(table) == 1
    assert np.isclose(float(table.iloc[0]["sr_diff_annualized"]), expected_sr_a, rtol=1e-12)
    assert np.isfinite(float(table.iloc[0]["boot_p_value"]))


def test_psr_and_dsr_support_cash_returns_and_explicit_n_trials() -> None:
    rng = np.random.default_rng(17)
    n = 400
    dates = pd.bdate_range("2022-01-03", periods=n)
    rf = pd.Series(np.linspace(0.00005, 0.00025, n), index=dates, name="rf")
    excess = pd.Series(rng.normal(0.0006, 0.009, size=n), index=dates, name="strat")

    psr_raw = eval_mod.probabilistic_sharpe_ratio(excess, sr_benchmark_daily=0.0)
    psr_rf = eval_mod.probabilistic_sharpe_ratio(excess + rf, sr_benchmark_daily=0.0, cash_returns=rf)
    assert 0.5 < psr_raw < 1.0
    assert np.isclose(psr_rf, psr_raw, rtol=1e-12)

    candidate_srs = pd.Series([0.02, 0.04, 0.05, 0.07])
    dsr_default = eval_mod.deflated_sharpe_ratio(excess + rf, candidate_srs, cash_returns=rf)
    dsr_many = eval_mod.deflated_sharpe_ratio(excess + rf, candidate_srs, n_trials=100, cash_returns=rf)

    assert dsr_many["sr0_daily"] > dsr_default["sr0_daily"] > 0.0
    assert dsr_many["sr0_annualized"] == dsr_many["sr0_daily"] * np.sqrt(252.0)
    assert dsr_many["dsr"] < dsr_default["dsr"]
    assert 0.0 <= dsr_many["dsr"] <= 1.0


def test_bootstrap_summary_table_with_and_without_cash_returns() -> None:
    from src import backtest

    rng = np.random.default_rng(99)
    n = 260
    dates = pd.bdate_range("2023-01-02", periods=n)
    rf = pd.Series(0.0002, index=dates, name="rf")
    risky = pd.Series(rng.normal(0.0007, 0.008, size=n), index=dates, name="risky")
    daily = pd.DataFrame({"risky": risky, "tbill": rf}, index=dates)

    tbl_rf = eval_mod.bootstrap_summary_table(daily, n_boot=400, avg_block=10.0, seed=7, cash_returns=rf)
    expected_sr = backtest.cash_excess_sharpe(risky, cash_returns=rf)
    assert np.isclose(float(tbl_rf.loc["risky", "sharpe"]), expected_sr, rtol=1e-12)
    assert float(tbl_rf.loc["risky", "sharpe_lo"]) < expected_sr < float(tbl_rf.loc["risky", "sharpe_hi"])
    assert np.isclose(float(tbl_rf.loc["tbill", "sharpe"]), 0.0)
    assert np.isclose(float(tbl_rf.loc["tbill", "sharpe_lo"]), 0.0)
    assert np.isclose(float(tbl_rf.loc["tbill", "sharpe_hi"]), 0.0)
    assert np.isclose(float(tbl_rf.loc["tbill", "ann_return"]), backtest.annualized_return(rf), rtol=1e-12)

    tbl_legacy = eval_mod.bootstrap_summary_table(daily[["risky"]], n_boot=200, avg_block=10.0, seed=7)
    assert np.isclose(float(tbl_legacy.loc["risky", "sharpe"]), backtest.sharpe_ratio(risky), rtol=1e-12)


def test_newey_west_alpha_and_alpha_table_regress_excess_returns() -> None:
    rng = np.random.default_rng(31)
    n = 300
    dates = pd.bdate_range("2023-01-02", periods=n)
    rf = pd.Series(0.0002, index=dates, name="rf")
    bench_excess = pd.Series(rng.normal(0.0004, 0.01, size=n), index=dates)
    bench = bench_excess + rf

    # Pure beta=0.4 strategy with exact zero excess alpha: R_s = R_f + 0.4 * (R_b - R_f)
    zero_alpha_strat = rf + 0.4 * bench_excess
    res_excess = eval_mod.newey_west_alpha(zero_alpha_strat, bench, lags=5, cash_returns=rf)
    res_raw = eval_mod.newey_west_alpha(zero_alpha_strat, bench, lags=5)

    assert np.isclose(res_excess["beta"], 0.4, atol=1e-12)
    assert np.isclose(res_excess["alpha_annualized"], 0.0, atol=1e-12)
    # Raw alpha is inflated by (1 - beta) * rf * 252 = 0.6 * 0.0002 * 252 = 0.03024
    assert np.isclose(res_raw["alpha_annualized"], 0.6 * 0.0002 * 252.0, atol=1e-12)

    daily = pd.DataFrame(
        {
            "zero_alpha": zero_alpha_strat,
            "pos_alpha": rf + 0.0001 + 0.4 * bench_excess,
            "bench": bench,
        },
        index=dates,
    )
    tbl = eval_mod.alpha_table(daily, candidates=["zero_alpha", "pos_alpha"], benchmark="bench", lags=5, cash_returns=rf)
    assert np.isclose(float(tbl.loc["zero_alpha", "alpha_annualized"]), 0.0, atol=1e-12)
    assert np.isclose(float(tbl.loc["pos_alpha", "alpha_annualized"]), 0.0001 * 252.0, atol=1e-12)


def test_conditional_and_window_performance_tables_support_cash_returns() -> None:
    from src import backtest

    dates = pd.bdate_range("2023-01-02", periods=20)
    rf = pd.Series(0.0002, index=dates, name="rf")
    risky = pd.Series(
        [0.01, -0.005, 0.008, 0.002, -0.003, 0.009, 0.004, -0.002, 0.007, 0.001]
        + [-0.015, 0.012, -0.010, 0.005, -0.008, 0.014, -0.006, 0.003, -0.011, 0.006],
        index=dates,
    )
    daily = pd.DataFrame({"risky": risky, "tbill": rf}, index=dates)
    regimes = pd.Series(["calm"] * 10 + ["stressed"] * 10, index=dates, name="vol_regime")

    cond_rf = eval_mod.conditional_performance_table(daily, regimes, cash_returns=rf)
    calm_risky = cond_rf[(cond_rf["strategy"] == "risky") & (cond_rf["regime"] == "calm")].iloc[0]
    calm_tbill = cond_rf[(cond_rf["strategy"] == "tbill") & (cond_rf["regime"] == "calm")].iloc[0]
    assert np.isclose(
        float(calm_risky["sharpe"]),
        backtest.cash_excess_sharpe(risky.iloc[:10], cash_returns=rf.iloc[:10]),
        rtol=1e-12,
    )
    assert np.isclose(float(calm_tbill["sharpe"]), 0.0)

    windows = {"first_half": ("2023-01-02", str(dates[9].date())), "second_half": (str(dates[10].date()), str(dates[-1].date()))}
    win_rf = eval_mod.window_performance_table(daily, windows, cash_returns=rf)
    w1_risky = win_rf[(win_rf["window"] == "first_half") & (win_rf["strategy"] == "risky")].iloc[0]
    w1_tbill = win_rf[(win_rf["window"] == "first_half") & (win_rf["strategy"] == "tbill")].iloc[0]
    assert np.isclose(
        float(w1_risky["sharpe"]),
        backtest.cash_excess_sharpe(risky.iloc[:10], cash_returns=rf.iloc[:10]),
        rtol=1e-12,
    )
    assert np.isclose(float(w1_tbill["sharpe"]), 0.0)


def test_rebuild_net_returns_matches_realistic_lag_and_cost_sensitivity_uses_cash_returns() -> None:
    from src import backtest

    dates = pd.bdate_range("2024-01-02", periods=25)
    rng = np.random.default_rng(5)
    asset_returns = pd.DataFrame(rng.normal(0.001, 0.015, size=(len(dates), 2)), index=dates, columns=["A", "B"])
    rf = pd.Series(0.0002, index=dates, name="rf")

    def _ew(train_r, val_r, prev_w, cfg):
        return {"weights": pd.Series({"A": 0.5, "B": 0.5}, name="weight"), "forecast_vol": 0.10}

    cfg = {
        "train_window": 6,
        "val_window": 4,
        "rebalance_freq": 5,
        "transaction_cost_bps": 12.0,
        "no_trade_band_l1": 0.0,
        "execution_mode": "realistic",
        "drift_weights": True,
        "execution_lag_days": 1,
        "allow_cash_sleeve": True,
    }
    artifacts = backtest.run_rolling_backtest(asset_returns, {"ew": _ew}, cfg, cash_returns=rf)

    rebuilt = eval_mod.rebuild_net_returns(
        artifacts["gross_daily_returns"],
        artifacts["rebalance_results"],
        cost_bps=12.0,
    )
    pd.testing.assert_frame_equal(rebuilt, artifacts["daily_returns"], atol=1e-15, rtol=1e-15)

    # Also survives CSV string-date serialization of rebalance_results
    rb_str = artifacts["rebalance_results"].copy()
    rb_str.index = rb_str.index.astype(str)
    rb_str["first_return_date"] = rb_str["first_return_date"].astype(str)
    rebuilt_from_str = eval_mod.rebuild_net_returns(artifacts["gross_daily_returns"], rb_str, cost_bps=12.0)
    pd.testing.assert_frame_equal(rebuilt_from_str, artifacts["daily_returns"], atol=1e-15, rtol=1e-15)

    # Cost sensitivity with cash_returns
    sens = eval_mod.cost_sensitivity_table(
        artifacts["gross_daily_returns"],
        artifacts["rebalance_results"],
        bps_grid=(0.0, 12.0, 50.0),
        cash_returns=rf,
    )
    row_12 = sens[sens["cost_bps"] == 12.0].iloc[0]
    expected_sr_12 = backtest.cash_excess_sharpe(artifacts["daily_returns"]["ew"], cash_returns=rf)
    assert np.isclose(float(row_12["sharpe"]), expected_sr_12, rtol=1e-12)
    ann_returns = sens.sort_values("cost_bps")["ann_return"].to_numpy()
    assert ann_returns[0] > ann_returns[1] > ann_returns[2]


def test_paired_bootstrap_metrics_test_matched_dates_cis_and_pvalues() -> None:
    from src import backtest, features

    rng = np.random.default_rng(2025)
    n = 300
    dates = pd.bdate_range("2022-01-03", periods=n)
    rf = pd.Series(0.00015, index=dates, name="rf")

    bench = pd.Series(rng.normal(0.0001, 0.012, size=n), index=dates, name="bench")
    # Candidate has leading NaNs (missing first 20 days), higher drift, and lower volatility
    cand = pd.Series(0.5 * bench.to_numpy() + rng.normal(0.0012, 0.004, size=n), index=dates, name="cand")
    cand.iloc[:20] = np.nan

    daily = pd.DataFrame({"cand": cand, "bench": bench, "same": bench.copy()}, index=dates)
    res = eval_mod.paired_bootstrap_metrics_test(
        daily_returns=daily,
        candidates=["cand", "same"],
        benchmarks=["bench"],
        cash_returns=rf,
        n_boot=500,
        avg_block=10.0,
        seed=7,
    )

    assert len(res) == 2
    row_cand = res[res["candidate"] == "cand"].iloc[0]
    row_same = res[res["candidate"] == "same"].iloc[0]

    # Matched-date check: 280 common non-NaN dates for cand vs bench
    assert int(row_cand["matched_days"]) == 280
    matched_c = cand.iloc[20:]
    matched_b = bench.iloc[20:]
    matched_rf = rf.iloc[20:]

    exp_cagr_diff = backtest.annualized_return(matched_c) - backtest.annualized_return(matched_b)
    exp_mdd_diff = features.max_drawdown(matched_c) - features.max_drawdown(matched_b)
    exp_sr_diff = backtest.cash_excess_sharpe(matched_c, cash_returns=matched_rf) - backtest.cash_excess_sharpe(
        matched_b, cash_returns=matched_rf
    )

    assert np.isclose(float(row_cand["cagr_diff"]), exp_cagr_diff, rtol=1e-12)
    assert np.isclose(float(row_cand["mdd_diff"]), exp_mdd_diff, rtol=1e-12)
    assert np.isclose(float(row_cand["sharpe_diff"]), exp_sr_diff, rtol=1e-12)

    assert float(row_cand["cagr_diff_ci_lo"]) <= exp_cagr_diff <= float(row_cand["cagr_diff_ci_hi"])
    assert float(row_cand["sharpe_diff_ci_lo"]) <= exp_sr_diff <= float(row_cand["sharpe_diff_ci_hi"])
    assert float(row_cand["mdd_diff_ci_lo"]) <= float(row_cand["mdd_diff_ci_hi"])
    for p_col in ("cagr_diff_p_value", "mdd_diff_p_value", "sharpe_diff_p_value"):
        assert 0.0 <= float(row_cand[p_col]) <= 1.0
    assert float(row_cand["sharpe_diff_p_value"]) < 0.05

    # Identical series comparison produces exact zero diffs and p=1.0
    assert int(row_same["matched_days"]) == 300
    assert np.isclose(float(row_same["cagr_diff"]), 0.0)
    assert np.isclose(float(row_same["mdd_diff"]), 0.0)
    assert np.isclose(float(row_same["sharpe_diff"]), 0.0)
    assert np.isclose(float(row_same["cagr_diff_p_value"]), 1.0)
    assert np.isclose(float(row_same["mdd_diff_p_value"]), 1.0)
    assert np.isclose(float(row_same["sharpe_diff_p_value"]), 1.0)


def test_build_volatility_regimes_splits_calm_and_stressed() -> None:
    dates = pd.bdate_range("2023-01-02", periods=60)
    calm_seg = np.tile([0.001, -0.001], 20)
    stress_seg = np.tile([0.03, -0.03], 10)
    mkt = pd.Series(np.concatenate([calm_seg, stress_seg]), index=dates)

    regimes = eval_mod.build_volatility_regimes(mkt, lookback=10, stressed_quantile=2 / 3)
    assert regimes.iloc[:9].isna().all()
    assert set(regimes.dropna().unique()) == {"calm", "stressed"}
    assert regimes.iloc[-1] == "stressed"
    assert regimes.iloc[15] == "calm"


def test_public_excess_returns_and_sharpe_daily() -> None:
    dates = pd.bdate_range("2024-01-02", periods=6)
    rf = pd.Series([0.0002] * 6, index=dates, name="rf")
    r = pd.Series([0.0012, -0.0008, 0.0022, 0.0002, 0.0032, -0.0008], index=dates, name="p")

    ex = eval_mod.excess_returns(r, cash_returns=rf)
    expected_ex = pd.Series([0.001, -0.001, 0.002, 0.0, 0.003, -0.001], index=dates, name="p")
    pd.testing.assert_series_equal(ex, expected_ex, atol=1e-12)

    expected_sr_d = float(expected_ex.mean() / expected_ex.std(ddof=1))
    assert np.isclose(eval_mod.sharpe_daily(r, cash_returns=rf), expected_sr_d, rtol=1e-12)
    assert eval_mod.sharpe_daily(rf, cash_returns=rf) == 0.0
    # Backward-compatible private aliases preserved
    assert eval_mod._excess_returns is eval_mod.excess_returns
    assert eval_mod._sharpe_daily is eval_mod.sharpe_daily


def test_rebuild_net_returns_charges_optional_cash_leg_cost() -> None:
    dates = pd.bdate_range("2024-01-02", periods=6)
    gross = pd.DataFrame({"trend": [0.01, 0.02, -0.01, 0.005, 0.003, 0.002]}, index=dates)
    rebal = pd.DataFrame(
        {
            "strategy": ["trend", "trend"],
            "first_return_date": [dates[0], dates[3]],
            "turnover": [0.40, 0.20],
            "cash_turnover": [0.60, 0.15],
        },
        index=[dates[0], dates[2]],
    )

    net = eval_mod.rebuild_net_returns(
        gross,
        rebal,
        cost_bps=5.0,
        cash_leg_cost_bps=10.0,
        cash_turnover_col="cash_turnover",
    )
    expected = gross.copy()
    expected.iloc[0, 0] -= (0.40 * 5.0 + 0.60 * 10.0) / 10_000.0
    expected.iloc[3, 0] -= (0.20 * 5.0 + 0.15 * 10.0) / 10_000.0
    pd.testing.assert_frame_equal(net, expected, atol=1e-15, rtol=1e-15)


def test_paired_bootstrap_metrics_mdd_and_cagr_pvalues_consistent_with_95pct_ci() -> None:
    """Percentile-consistent p-values for mdd_diff and cagr_diff never contradict their 95% CIs."""
    rng = np.random.default_rng(7)
    n = 500
    dates = pd.bdate_range("2020-01-02", periods=n)
    rf = pd.Series(0.0001, index=dates, name="rf")

    # Skewed single-episode crisis where ~4% of bootstrap resamples miss the crash block,
    # making the 95% percentile CI span zero while a naive centered p-value reports p < 0.05.
    bench = pd.Series(rng.normal(0.0002, 0.005, size=n), index=dates)
    bench.iloc[240:250] = -0.028  # single localized crash episode
    cand_close = pd.Series(rng.normal(0.0002, 0.005, size=n), index=dates)
    cand_close.iloc[240:250] = -0.004  # avoids crash episode
    cand_strong = pd.Series(rng.normal(0.0003, 0.002, size=n), index=dates)

    daily = pd.DataFrame(
        {"cand_close": cand_close, "cand_strong": cand_strong, "bench": bench},
        index=dates,
    )
    res = eval_mod.paired_bootstrap_metrics_test(
        daily_returns=daily,
        candidates=["cand_close", "cand_strong"],
        benchmarks=["bench"],
        cash_returns=rf,
        n_boot=2000,
        avg_block=21.0,
        seed=7,
        ci=0.95,
    )

    row_close = res[res["candidate"] == "cand_close"].iloc[0]
    # Verify our test fixture genuinely creates a 95% CI spanning zero for mdd_diff
    assert float(row_close["mdd_diff_ci_lo"]) <= 0.0 <= float(row_close["mdd_diff_ci_hi"])

    for _, row in res.iterrows():
        for metric in ("mdd_diff", "cagr_diff"):
            lo = float(row[f"{metric}_ci_lo"])
            hi = float(row[f"{metric}_ci_hi"])
            pval = float(row[f"{metric}_p_value"])
            assert 0.0 <= pval <= 1.0
            ci_spans_zero = lo <= 0.0 <= hi
            if ci_spans_zero:
                assert pval >= 0.05 - 1e-12, (
                    f"Contradiction for {row['candidate']} {metric}: 95% CI [{lo:.4f}, {hi:.4f}] spans 0 but p={pval:.4f} < 0.05"
                )
            else:
                assert pval <= 0.05 + 1e-12, (
                    f"Contradiction for {row['candidate']} {metric}: 95% CI [{lo:.4f}, {hi:.4f}] excludes 0 but p={pval:.4f} > 0.05"
                )





