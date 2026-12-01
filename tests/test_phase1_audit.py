from __future__ import annotations

import numpy as np
import pandas as pd

from src import baselines


def _make_returns_with_exact_vols(vols: dict[str, float], n: int = 100) -> pd.DataFrame:
    """Construct synthetic returns with exact sample standard deviations."""
    dates = pd.bdate_range("2020-01-01", periods=n)
    # Zero-mean alternating sequence has exact sample std = sqrt(n / (n - 1))
    base = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n)], dtype=float)
    base = base / np.std(base, ddof=1)
    data = {asset: base * vol for asset, vol in vols.items()}
    return pd.DataFrame(data, index=dates)


def test_capped_inverse_volatility_water_filling_exact_worked_example() -> None:
    # Exact analytical 2-pass water-filling worked example:
    # inv_vol = [1000, 100, 50, 50, 25], upper_bound = 0.30, total_budget = 1.0
    # Pass 1 caps A0 at 0.30 -> remaining 0.70 gives A1 = 0.70*100/225 = 0.3111 > 0.30
    # Pass 2 caps A1 at 0.30 -> remaining 0.40 splits [50, 50, 25] -> [0.16, 0.16, 0.08]
    returns = _make_returns_with_exact_vols(
        {"A0": 0.001, "A1": 0.01, "A2": 0.02, "A3": 0.02, "A4": 0.04}
    )

    weights = baselines.capped_inverse_volatility_weight(
        returns, upper_bound=0.30, total_budget=1.0
    )

    expected = pd.Series(
        {"A0": 0.30, "A1": 0.30, "A2": 0.16, "A3": 0.16, "A4": 0.08},
        name="weight",
    )
    pd.testing.assert_series_equal(weights, expected, atol=1e-12, rtol=1e-12)
    assert np.isclose(weights["A2"] / weights["A4"], 2.0, rtol=1e-12)
    assert (weights >= 0.0).all()
    assert (weights <= 0.30 + 1e-12).all()


def test_capped_inverse_volatility_respects_partial_budget_and_cap_saturation() -> None:
    # Partial budget < 1.0 (cash sleeve residual)
    returns = _make_returns_with_exact_vols(
        {"A": 0.002, "B": 0.01, "C": 0.02, "D": 0.02}
    )
    # inv_vol = [500, 100, 50, 50]; total_budget = 0.60, upper_bound = 0.25
    # Pass 1 caps A at 0.25 -> remaining 0.35 across [100, 50, 50] (sum=200)
    # -> B=0.175, C=0.0875, D=0.0875
    w_partial = baselines.capped_inverse_volatility_weight(
        returns, upper_bound=0.25, total_budget=0.60
    )
    expected_partial = pd.Series(
        {"A": 0.25, "B": 0.175, "C": 0.0875, "D": 0.0875},
        name="weight",
    )
    pd.testing.assert_series_equal(w_partial, expected_partial, atol=1e-12, rtol=1e-12)
    assert np.isclose(w_partial.sum(), 0.60, atol=1e-12)

    # Cap saturation when upper_bound * n_assets < total_budget
    two_asset = _make_returns_with_exact_vols({"X": 0.01, "Y": 0.03})
    w_sat = baselines.capped_inverse_volatility_weight(
        two_asset, upper_bound=0.25, total_budget=1.0
    )
    expected_sat = pd.Series({"X": 0.25, "Y": 0.25}, name="weight")
    pd.testing.assert_series_equal(w_sat, expected_sat, atol=1e-12, rtol=1e-12)
    assert np.isclose(w_sat.sum(), 0.50, atol=1e-12)


def test_fit_capped_inverse_volatility_returns_valid_strategy_payload() -> None:
    returns = _make_returns_with_exact_vols(
        {"A": 0.001, "B": 0.01, "C": 0.02, "D": 0.02, "E": 0.02}
    )
    res = baselines.fit_capped_inverse_volatility(returns, upper_bound=0.25)

    assert res["status"] == "closed_form"
    assert (res["weights"] >= 0.0).all()
    assert (res["weights"] <= 0.25 + 1e-12).all()
    assert np.isclose(float(res["weights"].sum()), 1.0, atol=1e-12)
    assert np.isfinite(float(res["forecast_vol"]))
    assert np.isfinite(float(res["expected_return"]))


def test_run_backtest_strategy_wrappers_respect_fair_and_legacy_caps() -> None:
    from scripts import run_backtest

    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2020-01-01", periods=252)
    returns = pd.DataFrame(
        {
            "STAR_A": rng.normal(0.0040, 0.008, size=len(dates)),
            "STAR_B": rng.normal(0.0038, 0.008, size=len(dates)),
            "LOW_VOL": rng.normal(0.0001, 0.0005, size=len(dates)),
            "MID_1": rng.normal(0.0002, 0.012, size=len(dates)),
            "MID_2": rng.normal(0.0001, 0.014, size=len(dates)),
            "MID_3": rng.normal(-0.0001, 0.015, size=len(dates)),
        },
        index=dates,
    )

    fair_cfg = {"bounds": (0.0, 0.25), "turnover_penalty": 0.0, "cap_inverse_vol": True}
    legacy_cfg = {
        "bounds": (0.0, 0.25),
        "turnover_penalty": 0.0,
        "sample_mv_upper_bound": 0.35,
        "cap_inverse_vol": False,
    }

    mv_fair = run_backtest.sample_mean_variance_strategy(returns, returns, None, fair_cfg)
    mv_legacy = run_backtest.sample_mean_variance_strategy(returns, returns, None, legacy_cfg)
    assert float(mv_fair["weights"].max()) <= 0.25 + 1e-3
    assert float(mv_legacy["weights"].max()) > 0.30
    assert float(mv_legacy["weights"].max()) <= 0.35 + 1e-3

    iv_fair = run_backtest.inverse_vol_strategy(returns, returns, None, fair_cfg)
    iv_legacy = run_backtest.inverse_vol_strategy(returns, returns, None, legacy_cfg)
    assert float(iv_fair["weights"].max()) <= 0.25 + 1e-12
    assert float(iv_legacy["weights"].max()) > 0.50


def test_phase1_configs_load_with_expected_legacy_and_audited_settings() -> None:
    from src.config import BacktestConfig

    legacy = BacktestConfig.from_yaml("configs/legacy_2016_2025.yaml")
    assert legacy.execution_mode == "legacy"
    assert legacy.drift_weights is False
    assert legacy.execution_lag_days == 0
    assert legacy.allow_cash_sleeve is False
    assert legacy.sample_mv_upper_bound == 0.35
    assert legacy.cap_inverse_vol is False
    assert legacy.no_trade_band_l1 == 0.05

    audited = BacktestConfig.from_yaml("configs/audited_2016_2025.yaml")
    assert audited.execution_mode == "realistic"
    assert audited.drift_weights is True
    assert audited.execution_lag_days == 1
    assert audited.allow_cash_sleeve is True
    assert audited.bounds == (0.0, 0.25)
    assert audited.sample_mv_upper_bound in (None, 0.25)
    assert audited.cap_inverse_vol is True
    assert audited.no_trade_band_l1 == 0.0
    assert audited.full_rebalance_band_l1 == 0.0
    assert audited.cash_data_path == "data/tbill_2012_2025.parquet"


def test_phase1_audit_artifacts_and_legacy_reproduction_verified() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    tbill_path = root / "data" / "tbill_2012_2025.parquet"
    audit_dir = root / "results" / "phase1_audit"
    report_path = root / "docs" / "research" / "phase1_baseline_audit.md"

    assert tbill_path.exists(), "Tracked 2012-2025 T-bill cache must exist."
    tbill = pd.read_parquet(tbill_path)
    assert len(tbill) > 3000
    assert pd.Timestamp(tbill.index.min()) <= pd.Timestamp("2012-01-03")
    assert pd.Timestamp(tbill.index.max()) >= pd.Timestamp("2025-12-29")

    legacy_summary = pd.read_csv(audit_dir / "legacy_reproduced_summary.csv", index_col=0)
    legacy_diff = pd.read_csv(audit_dir / "legacy_reproduction_diff.csv")
    audited_summary = pd.read_csv(audit_dir / "audited_equal_footing_summary.csv", index_col=0)
    ablation = pd.read_csv(audit_dir / "ablation_no_trade_band_and_cap.csv")
    static_cmp = pd.read_csv(audit_dir / "static_spy_qqq_benchmark_comparison.csv")

    assert len(legacy_summary) == 12
    assert len(audited_summary) == 12
    non_hmm_diff = legacy_diff[~legacy_diff["strategy"].str.endswith("_hmm")]
    assert len(non_hmm_diff) == 10
    assert float(non_hmm_diff["max_abs_diff"].max()) < 1e-4
    assert float(legacy_diff["ann_return_abs_diff"].max()) < 1e-4
    assert float(legacy_diff["max_drawdown_abs_diff"].max()) < 1e-4
    assert bool(legacy_diff["core_return_dd_within_1e4"].all())

    expected_steps = {
        "step0_legacy",
        "step1_unified_25pct_cap",
        "step2_drifted_band_on",
        "step3_drifted_band_off",
        "step4_full_realistic_1d_lag_cash_sharpe",
    }
    assert set(ablation["step"].unique()) == expected_steps
    assert len(ablation) == 12 * 5

    # Audited equal-footing run has band off and valid cash-excess Sharpe
    assert audited_summary["cash_excess_sharpe"].notna().all()
    assert np.allclose(
        audited_summary["sharpe_ratio"].to_numpy(),
        audited_summary["cash_excess_sharpe"].to_numpy(),
        atol=1e-12,
    )
    assert float(audited_summary.loc["equal_weight", "trade_skip_fraction"]) == 0.0
    assert float(audited_summary.loc["sample_mean_variance", "average_concentration"]) <= 0.25 + 1e-3

    # Static benchmark comparison covers exact exposure match and 60/40 under both modes
    assert {
        "static_35spy_35qqq_15vnq_15tlt",
        "static_35spy_35qqq_30ief",
        "static_60spy_40ief",
    }.issubset(set(static_cmp["portfolio"].unique()))
    assert {"legacy", "audited_realistic"}.issubset(set(static_cmp["mode"].unique()))

    assert report_path.exists()
    report_text = report_path.read_text(encoding="utf-8")
    for required_fragment in [
        "eb11c09b5f194970c08e9d439f1192c2ebc223e02a8a2da1506862a27f9c75a6",
        "13.48%",
        "99.17%",
        "Open Mandate Questions",
    ]:
        assert required_fragment in report_text
