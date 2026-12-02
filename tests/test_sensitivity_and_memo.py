"""Tests for Phase 3 sensitivity battery, statistical inference, charts, and Jean's memo (Ticket #7)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SENS_DIR = REPO_ROOT / "results" / "phase3_sensitivity"
PHASE3_DIR = REPO_ROOT / "results" / "phase3_2x2"
FIG_DIR = REPO_ROOT / "docs" / "research" / "figures"
RESEARCH_DIR = REPO_ROOT / "docs" / "research"

EXPECTED_STRATEGIES = {
    "always_eligible_capped_iv",
    "always_eligible_drmv",
    "trend_12m_capped_iv",
    "trend_12m_drmv",
    "cash_tbill",
    "equal_weight",
    "shrinkage_min_var",
    "static_60_40",
}
CORE_2X2 = {
    "always_eligible_capped_iv",
    "always_eligible_drmv",
    "trend_12m_capped_iv",
    "trend_12m_drmv",
}


# ---------------------------------------------------------------------------
# Seam 1: Sensitivity battery, statistical inference & full trial log CSVs
# ---------------------------------------------------------------------------

def test_cost_slippage_sensitivity_csv_complete_and_finite() -> None:
    path = SENS_DIR / "cost_slippage_sensitivity.csv"
    assert path.exists(), f"Missing {path}"
    df = pd.read_csv(path)
    assert not df.empty

    assert set(df["window"].unique()) >= {"2016_2025", "2007_2015_apr"}
    assert set(df["strategy"].unique()) == EXPECTED_STRATEGIES

    # Standard risky-ETF cost grid (tbill_leg_cost_bps == 0)
    std = df[df["tbill_leg_cost_bps"] == 0.0]
    assert set(std["cost_bps"].unique()) >= {0.0, 5.0, 10.0, 15.0, 25.0, 50.0}

    # Explicit T-bill ETF leg trading cost check (5 bps and 10 bps, plus 15 bps per frozen spec)
    tbill_check = df[df["tbill_leg_cost_bps"] > 0.0]
    assert set(tbill_check["tbill_leg_cost_bps"].unique()) >= {5.0, 10.0}

    # All core numeric metrics finite
    for col in ("net_cagr", "ann_vol", "cash_excess_sharpe", "max_drawdown"):
        assert np.isfinite(df[col].to_numpy(dtype=float)).all(), f"Non-finite values in {col}"

    # Monotonicity: higher risky cost_bps must never increase net_cagr for strategies with positive turnover
    for (win, strat), grp in std.groupby(["window", "strategy"]):
        ordered = grp.sort_values("cost_bps")["net_cagr"].to_numpy(dtype=float)
        assert np.all(np.diff(ordered) <= 1e-12), f"Non-monotonic cost curve for {win}/{strat}"

    # Exact reconciliation of 5 bps baseline against phase3_2x2 summary_2016_2025.csv
    base_2016 = pd.read_csv(PHASE3_DIR / "summary_2016_2025.csv").set_index("strategy")
    std_5_2016 = std[(std["window"] == "2016_2025") & (std["cost_bps"] == 5.0)].set_index("strategy")
    for strat in EXPECTED_STRATEGIES:
        assert np.isclose(
            std_5_2016.loc[strat, "net_cagr"],
            base_2016.loc[strat, "net_cagr"],
            atol=1e-9,
        ), f"5 bps rebuild mismatch for {strat}"


def test_execution_overlay_no_trade_band_csv() -> None:
    path = SENS_DIR / "execution_overlay_no_trade_band.csv"
    assert path.exists(), f"Missing {path}"
    df = pd.read_csv(path)
    assert not df.empty

    assert set(df["window"].unique()) >= {"2016_2025", "2007_2015_apr"}
    assert set(df["strategy"].unique()) == CORE_2X2
    bands = set(zip(df["no_trade_band_l1"].round(4), df["full_rebalance_band_l1"].round(4)))
    assert (0.0, 0.0) in bands
    assert (0.02, 0.02) in bands
    assert (0.05, 0.20) in bands

    required_cols = {
        "net_cagr",
        "max_drawdown",
        "ann_vol",
        "cash_excess_sharpe",
        "avg_turnover",
        "trade_skip_fraction",
        "delayed_trend_exit_count",
        "max_single_asset_weight",
        "max_post_trade_weight",
        "max_daily_drifted_weight",
    }
    assert required_cols <= set(df.columns)
    for col in (
        "net_cagr",
        "max_drawdown",
        "ann_vol",
        "cash_excess_sharpe",
        "avg_turnover",
        "max_post_trade_weight",
        "max_daily_drifted_weight",
    ):
        assert np.isfinite(df[col].to_numpy(dtype=float)).all()

    # Baseline (band off) must obey <= 25% post-trade cap while reporting actual intra-month drift > 25%
    base_rows = df[(df["no_trade_band_l1"] == 0.0) & (df["full_rebalance_band_l1"] == 0.0)]
    assert len(base_rows) == 8
    assert float(base_rows["max_post_trade_weight"].max()) <= 0.25 + 1e-9
    assert (base_rows["max_daily_drifted_weight"] > base_rows["max_post_trade_weight"] + 1e-4).any(), (
        "Baseline max_daily_drifted_weight must come from actual daily_weights_history, not copied max_single_asset_weight"
    )


def test_parameter_and_lag_sensitivity_csv() -> None:
    path = SENS_DIR / "parameter_and_lag_sensitivity.csv"
    assert path.exists(), f"Missing {path}"
    df = pd.read_csv(path)
    assert not df.empty

    assert set(df["window"].unique()) >= {"2016_2025", "2007_2015_apr"}
    axes = set(df["sensitivity_axis"].unique())
    assert {"execution_lag", "trend_lookback", "rebalance_freq", "budget_reference", "drmv_target_scale"} <= axes

    lag_vals = set(df[df["sensitivity_axis"] == "execution_lag"]["execution_lag_days"].unique())
    assert {1, 2, 5} <= lag_vals

    lb_labels = set(df[df["sensitivity_axis"] == "trend_lookback"]["scenario"].unique())
    assert {"lookback_189d", "lookback_252d_base", "lookback_273d"} <= lb_labels
    assert any("skip_1m" in label for label in lb_labels)

    cadence_vals = set(df[df["sensitivity_axis"] == "rebalance_freq"]["rebalance_freq"].unique())
    assert {21, 63} <= cadence_vals

    budget_vals = set(df[df["sensitivity_axis"] == "budget_reference"]["budget_reference"].unique())
    assert {"equal_weight", "capped_iv"} <= budget_vals

    scale_vals = set(df[df["sensitivity_axis"] == "drmv_target_scale"]["drmv_target_scale"].round(2).unique())
    assert {0.35, 0.50, 0.65} <= scale_vals

    for col in ("net_cagr", "max_drawdown", "ann_vol", "cash_excess_sharpe", "avg_turnover"):
        assert np.isfinite(df[col].to_numpy(dtype=float)).all()


def test_stress_windows_summary_csv() -> None:
    path = SENS_DIR / "stress_windows_summary.csv"
    assert path.exists(), f"Missing {path}"
    df = pd.read_csv(path)
    assert not df.empty

    # Exact pre-registered stress window IDs and dates from frozen_experiment_spec.md lines 166-171
    expected_spec_windows = {
        "2008_gfc": ("2007-10-09", "2009-03-09"),
        "2011_eurozone": ("2011-05-02", "2011-10-03"),
        "2015_2016_china_oil": ("2015-05-21", "2016-02-11"),
        "2018_q4": ("2018-09-21", "2018-12-24"),
        "2020_covid": ("2020-02-19", "2020-03-23"),
        "2022_rate_shock": ("2022-01-03", "2022-10-12"),
    }
    actual_windows = set(df["stress_window"].unique())
    assert set(expected_spec_windows.keys()) <= actual_windows
    assert "2011_2015_balanced12" in actual_windows
    assert set(df["strategy"].unique()) == EXPECTED_STRATEGIES

    for win_id, (exp_start, exp_end) in expected_spec_windows.items():
        sub = df[df["stress_window"] == win_id]
        assert (sub["start_date"] == exp_start).all(), (
            f"{win_id} start_date {sub['start_date'].unique()} != spec {exp_start}"
        )
        assert (sub["end_date"] == exp_end).all(), (
            f"{win_id} end_date {sub['end_date'].unique()} != spec {exp_end}"
        )

    for col in ("cum_return", "max_drawdown", "ann_vol", "cash_excess_sharpe"):
        assert np.isfinite(df[col].to_numpy(dtype=float)).all()


def test_paired_bootstrap_inference_csv() -> None:
    path = SENS_DIR / "paired_bootstrap_inference.csv"
    assert path.exists(), f"Missing {path}"
    df = pd.read_csv(path)
    assert not df.empty

    assert set(df["window"].unique()) >= {"2016_2025", "2007_2015_apr"}

    for win in ("2016_2025", "2007_2015_apr"):
        sub = df[df["window"] == win]
        pairs = set(zip(sub["candidate"], sub["benchmark"]))
        # All 4 core strategies vs 3 risky benchmarks
        for cand in CORE_2X2:
            for bench in ("equal_weight", "static_60_40", "shrinkage_min_var"):
                assert (cand, bench) in pairs, f"Missing pair {(cand, bench)} in {win}"
        # All 4 within-2x2 contrasts
        for pair in (
            ("trend_12m_drmv", "always_eligible_drmv"),
            ("trend_12m_capped_iv", "always_eligible_capped_iv"),
            ("trend_12m_drmv", "trend_12m_capped_iv"),
            ("always_eligible_drmv", "always_eligible_capped_iv"),
            ("trend_12m_drmv", "passive_30_20_50"),
            ("trend_12m_capped_iv", "passive_30_20_50"),
        ):
            assert pair in pairs, f"Missing contrast {pair} in {win}"

    for col in (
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
        "jkm_z_stat",
        "jkm_p_value",
    ):
        assert np.isfinite(df[col].to_numpy(dtype=float)).all(), f"Non-finite in {col}"

    # 95% CI vs p-value consistency on skewed/bounded MDD & CAGR differences
    for _, row in df.iterrows():
        for metric in ("mdd_diff", "cagr_diff"):
            lo, hi, pval = float(row[f"{metric}_ci_lo"]), float(row[f"{metric}_ci_hi"]), float(row[f"{metric}_p_value"])
            if lo <= 0.0 <= hi:
                assert pval >= 0.05 - 1e-12, (
                    f"CI/p contradiction for {row['window']} {row['candidate']} vs {row['benchmark']} {metric}: "
                    f"[{lo:.4f}, {hi:.4f}] spans 0 but p={pval:.4f}"
                )
            else:
                assert pval <= 0.05 + 1e-12


def test_risk_matched_passive_benchmark_csv_and_trial_log() -> None:
    path = SENS_DIR / "risk_matched_passive_benchmark.csv"
    assert path.exists(), f"Missing {path}"
    df = pd.read_csv(path)
    assert not df.empty
    assert set(df["window"].unique()) >= {"2016_2025", "2007_2015_apr"}

    p3020 = df[df["strategy"] == "passive_30_20_50"]
    assert len(p3020) == 2
    for _, row in p3020.iterrows():
        assert 0.045 <= float(row["ann_vol"]) <= 0.065, f"Expected ~5.3-5.9% vol, got {row['ann_vol']}"
        assert np.isclose(float(row["avg_cash_weight"]), 0.50, atol=1e-6)
        assert np.isfinite(float(row["net_cagr"]))
        assert np.isfinite(float(row["max_drawdown"]))
        assert np.isfinite(float(row["cash_excess_sharpe"]))

    tlog = pd.read_csv(SENS_DIR / "full_trial_log.csv")
    p_trials = tlog[tlog["strategy_id"] == "passive_30_20_50"]
    assert set(p_trials["window"]) >= {"2016_2025", "2007_2015_apr"}
    assert (p_trials["category"] == "benchmark").all()


def test_sensitivity_script_architecture_and_drifted_cash_turnover() -> None:
    """No script-to-script or private-helper imports; BIL cash-leg turnover uses pre-trade drifted cash weights."""
    from scripts import run_phase3_sensitivity_and_inference as sens_mod
    from src import backtest

    for rel in (
        "scripts/prepare_frozen_dataset.py",
        "scripts/run_phase1_audit.py",
        "scripts/run_frozen_2x2.py",
        "scripts/run_phase3_sensitivity_and_inference.py",
    ):
        src_text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "_download_yahoo_v8_chart_prices" not in src_text, f"Private Yahoo helper call in {rel}"
        assert "evaluation._sharpe_daily" not in src_text, f"Private _sharpe_daily call in {rel}"
        assert "evaluation._excess_returns" not in src_text, f"Private _excess_returns call in {rel}"
    sens_text = (REPO_ROOT / "scripts/run_phase3_sensitivity_and_inference.py").read_text(encoding="utf-8")
    assert "from scripts import run_frozen_2x2" not in sens_text

    # Exact drifted cash turnover test on a 2-rebalance synthetic run where target cash stays 0.50
    dates = pd.bdate_range("2024-01-02", periods=14)
    returns = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
    cash = pd.Series(0.0, index=dates, name="cash_return")
    returns.iloc[7, 0] = 0.20
    cash.iloc[7] = 0.02
    returns.iloc[10, 0] = -0.20
    returns.iloc[11, 0] = 0.10
    cash.iloc[11] = 0.01

    def _half_cash(tr, vr, pw, cfg):
        return {"weights": pd.Series({"A": 0.50, "B": 0.00}), "forecast_vol": 0.10}

    cfg = {
        "train_window": 4,
        "val_window": 2,
        "rebalance_freq": 4,
        "transaction_cost_bps": 5.0,
        "no_trade_band_l1": 0.0,
        "execution_mode": "realistic",
        "drift_weights": True,
        "execution_lag_days": 1,
        "allow_cash_sleeve": True,
    }
    art = backtest.run_rolling_backtest(returns, {"half_cash": _half_cash}, cfg, cash_returns=cash)
    rb_no_cash_col = art["rebalance_results"].drop(columns=["cash_turnover", "pre_trade_cash_weight"])

    net_drifted, avg_cash_turn = sens_mod._rebuild_net_returns_with_tbill_leg(
        art["gross_daily_returns"],
        rb_no_cash_col,
        risky_cost_bps=5.0,
        tbill_leg_cost_bps=10.0,
        cash_returns=cash,
        daily_weights_history=art["daily_weights_history"],
    )
    expected_cash_turn_1 = abs(0.50 - 0.51 / 0.99)
    expected_avg = (0.50 + expected_cash_turn_1) / 2.0
    assert np.isclose(avg_cash_turn["half_cash"], expected_avg, rtol=1e-12)
    # Undrifted np.diff would have charged 0 cost on Reb 1; drifted charges expected_cash_turn_1 * 10 bps
    diff_day11 = float(art["daily_returns"]["half_cash"].loc[dates[11]] - net_drifted["half_cash"].loc[dates[11]])
    assert np.isclose(diff_day11, expected_cash_turn_1 * 10.0 / 10_000.0, rtol=1e-12)


def test_full_trial_log_and_deflated_sharpe_consistency() -> None:
    log_path = SENS_DIR / "full_trial_log.csv"
    dsr_path = SENS_DIR / "deflated_sharpe_summary.csv"
    assert log_path.exists(), f"Missing {log_path}"
    assert dsr_path.exists(), f"Missing {dsr_path}"

    trial_df = pd.read_csv(log_path)
    dsr_df = pd.read_csv(dsr_path)

    # Exact 19-column frozen schema
    assert len(trial_df.columns) == 19
    assert len(trial_df) >= 120, f"Expected >= 120 logged trials, got {len(trial_df)}"
    assert trial_df["trial_id"].is_unique
    assert {"phase1_audit", "phase3_2x2", "phase3_sensitivity"} <= set(trial_df["phase"].unique())

    # Synchronized with results/phase3_2x2/trial_log.{csv,jsonl} per frozen_experiment_spec.md:205
    p3_trial_csv = PHASE3_DIR / "trial_log.csv"
    p3_trial_jsonl = PHASE3_DIR / "trial_log.jsonl"
    assert p3_trial_csv.exists() and p3_trial_jsonl.exists()
    p3_trial_df = pd.read_csv(p3_trial_csv)
    assert len(p3_trial_df) >= 90
    pd.testing.assert_frame_equal(p3_trial_df, trial_df)
    assert p3_trial_jsonl.read_text(encoding="utf-8") == (SENS_DIR / "full_trial_log.jsonl").read_text(encoding="utf-8")

    # DSR table covers all 8 strategies across both windows and matches full trial count N
    assert set(dsr_df["window"].unique()) >= {"2016_2025", "2007_2015_apr"}
    assert set(dsr_df["strategy"].unique()) == EXPECTED_STRATEGIES
    assert (dsr_df["n_trials"] == len(trial_df)).all()
    assert (dsr_df["n_trials_window"] > 0).all()

    non_cash = dsr_df[dsr_df["strategy"] != "cash_tbill"]
    for col in ("cash_excess_sharpe", "psr_vs_zero", "sr0_annualized", "dsr", "skew", "kurtosis"):
        assert np.isfinite(non_cash[col].to_numpy(dtype=float)).all(), f"Non-finite in {col}"
    assert ((non_cash["dsr"] >= 0.0) & (non_cash["dsr"] <= 1.0)).all()
    assert ((non_cash["psr_vs_zero"] >= 0.0) & (non_cash["psr_vs_zero"] <= 1.0)).all()


# ---------------------------------------------------------------------------
# Seam 2: Publication-quality figures in docs/research/figures/
# ---------------------------------------------------------------------------

def test_phase3_figures_exist_and_are_valid_pngs() -> None:
    expected_figs = (
        "return_drawdown_frontier.png",
        "benchmark_relative_wealth_and_drawdowns.png",
        "sensitivity_costs_and_perturbations.png",
    )
    png_magic = b"\x89PNG\r\n\x1a\n"
    for fname in expected_figs:
        fpath = FIG_DIR / fname
        assert fpath.exists(), f"Missing figure: {fpath}"
        raw = fpath.read_bytes()
        assert raw[:8] == png_magic, f"Invalid PNG header in {fpath}"
        assert len(raw) > 25_000, f"Suspiciously small PNG ({len(raw)} bytes): {fpath}"


# ---------------------------------------------------------------------------
# Seam 3: Comprehensive cited research note
# ---------------------------------------------------------------------------

def test_research_note_jean_mandate_complete_and_consistent() -> None:
    note_path = RESEARCH_DIR / "research_note_jean_mandate.md"
    assert note_path.exists(), f"Missing {note_path}"
    text = note_path.read_text(encoding="utf-8")

    # Links all upstream deliverables and all 3 figures
    for ref in (
        "phase1_baseline_audit.md",
        "phase2a_literature_and_code_map.md",
        "phase2b_local_drive_reading_log.md",
        "frozen_experiment_spec.md",
        "figures/return_drawdown_frontier.png",
        "figures/benchmark_relative_wealth_and_drawdowns.png",
        "figures/sensitivity_costs_and_perturbations.png",
    ):
        assert ref in text, f"Research note missing reference to {ref}"

    # Cites verified CSV numbers & dataset provenance dynamically from tracked artifacts
    sum_dev = pd.read_csv(PHASE3_DIR / "summary_2016_2025.csv").set_index("strategy")
    sum_str = pd.read_csv(PHASE3_DIR / "summary_2007_2015.csv").set_index("strategy")
    trial_df = pd.read_csv(SENS_DIR / "full_trial_log.csv")

    t_drmv_dev_cagr = f"{sum_dev.loc['trend_12m_drmv', 'net_cagr'] * 100:.2f}%"
    t_drmv_str_cagr = f"{sum_str.loc['trend_12m_drmv', 'net_cagr'] * 100:.2f}%"
    s6040_dev_cagr = f"{sum_dev.loc['static_60_40', 'net_cagr'] * 100:.2f}%"
    n_trials_str = str(len(trial_df))

    for token in (
        t_drmv_dev_cagr,
        t_drmv_str_cagr,
        s6040_dev_cagr,
        n_trials_str,
        "7fc741fba0dc887b3694e844df926e7824c62df37af386d563e68bbfd60d7fbd",
        "987ae28b224680976e72d732f8a54ab5e3655d1bed7c7921a46faff0843420c2",
    ):
        assert token in text, f"Research note missing verified datum: {token}"

    # Covers statistical power / regime caveats, stress windows, risk-matched passive, and sensitivity findings
    lower = text.lower()
    for concept in ("bootstrap", "deflated sharpe", "no_trade_band_l1", "2008", "2022", "bil", "passive_30_20_50"):
        assert concept in lower, f"Research note missing required section/concept: {concept}"
    assert "0.371" in text and "0.755" in text, "Research note missing reconciled 50 bps Sharpe values (0.371 / 0.755)"


# ---------------------------------------------------------------------------
# Seam 4: Concise one-page decision memo for Jean
# ---------------------------------------------------------------------------

def test_jean_feasibility_memo_concise_verified_and_actionable() -> None:
    memo_path = RESEARCH_DIR / "jean_feasibility_memo.md"
    assert memo_path.exists(), f"Missing {memo_path}"
    text = memo_path.read_text(encoding="utf-8")

    # Genuinely one-page executive memo (<= 1,100 words, dense and non-trivial >= 450 words)
    words = text.split()
    assert 450 <= len(words) <= 1100, f"Expected one-page memo (450-1100 words), got {len(words)} words"

    # References frontier chart and verified CSV metrics
    assert "figures/return_drawdown_frontier.png" in text
    sum_dev = pd.read_csv(PHASE3_DIR / "summary_2016_2025.csv").set_index("strategy")
    sum_str = pd.read_csv(PHASE3_DIR / "summary_2007_2015.csv").set_index("strategy")

    for verified_num in (
        f"{sum_dev.loc['static_60_40', 'net_cagr'] * 100:.2f}%",
        f"{sum_dev.loc['trend_12m_drmv', 'net_cagr'] * 100:.2f}%",
        f"{sum_str.loc['trend_12m_drmv', 'net_cagr'] * 100:.2f}%",
        "13.48%",
        "passive_30_20_50",
        "6.05%",
    ):
        assert verified_num in text, f"Memo missing verified figure: {verified_num}"

    # Explicit verdict, binding constraint, paper-trading go/no-go, and mandate revision options
    lower = text.lower()
    assert "no-go" in lower
    assert "paper trading" in lower
    assert "binding constraint" in lower or "volatility ceiling" in lower
    assert "leverage" in lower
    assert "option a" in lower and "option b" in lower and "option c" in lower



