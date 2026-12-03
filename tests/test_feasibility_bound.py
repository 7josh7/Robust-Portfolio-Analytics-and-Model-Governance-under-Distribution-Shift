"""Tests for the B0 mandate feasibility bound (issue #12)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import feasibility_bound as fb


def _monthly_index(n: int, start: str = "2000-01-31") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="ME")


def _random_excess(n: int, vols: dict[str, float], seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {name: rng.normal(0.0, vol / np.sqrt(12.0), n) for name, vol in vols.items()}
    return pd.DataFrame(data, index=_monthly_index(n))


def test_exposure_uses_only_returns_before_the_month_it_applies_to():
    excess = _random_excess(80, {"trend": 0.12})
    baseline = fb.scale_to_target_vol(excess)

    shocked = excess.copy()
    shock_month = excess.index[50]
    shocked.loc[shock_month, "trend"] = -0.40
    rerun = fb.scale_to_target_vol(shocked)

    assert rerun.loc[shock_month, "exposure_trend"] == pytest.approx(baseline.loc[shock_month, "exposure_trend"])
    next_month = excess.index[51]
    assert rerun.loc[next_month, "exposure_trend"] < baseline.loc[next_month, "exposure_trend"]


def _orthogonal_streams(n: int, small: float, large: float) -> pd.DataFrame:
    """Alternating (+,-) and paired (+,+,-,-) patterns: zero mean, zero correlation."""

    alternating = np.array([1.0, -1.0] * (n // 2))
    paired = np.array([1.0, 1.0, -1.0, -1.0] * (n // 4))
    return pd.DataFrame({"quiet": small * alternating, "loud": large * paired}, index=_monthly_index(n))


def test_streams_get_equal_risk_and_the_combination_hits_the_target_vol():
    excess = _orthogonal_streams(40, small=0.01, large=0.04)

    scaled = fb.scale_to_target_vol(excess, target_vol=0.10, lookback=36)
    first = scaled.iloc[0]

    # Sample monthly std of +/-c over 36 months (ddof=1) is c * sqrt(36/35). Two uncorrelated
    # streams at equal risk r reach 10% annual vol when r * sqrt(2) * sqrt(12) = 0.10.
    monthly_std_quiet = 0.01 * np.sqrt(36 / 35)
    expected_quiet = 0.10 / (np.sqrt(24.0) * monthly_std_quiet)
    assert first["exposure_quiet"] == pytest.approx(expected_quiet)
    assert first["exposure_quiet"] / first["exposure_loud"] == pytest.approx(4.0)


def test_borrowing_to_lever_a_funded_core_costs_the_financing_spread():
    n = 38
    core = pd.DataFrame({"core": 0.01 * np.array([1.0, -1.0] * (n // 2))}, index=_monthly_index(n))

    scaled = fb.scale_to_target_vol(core, target_vol=0.10, funded=("core",), financing_spread=0.0075)
    first = scaled.iloc[0]

    exposure = 0.10 / (np.sqrt(12.0) * 0.01 * np.sqrt(36 / 35))  # ~2.85x: borrow ~1.85x NAV
    borrowed = exposure - 1.0
    assert first["exposure_core"] == pytest.approx(exposure)
    assert first["excess"] == pytest.approx(exposure * 0.01 - borrowed * 0.0075 / 12)


def test_unfunded_overlays_and_unlevered_cores_pay_no_spread():
    n = 38
    pattern = np.array([1.0, -1.0] * (n // 2))
    overlay = pd.DataFrame({"trend": 0.01 * pattern}, index=_monthly_index(n))
    quiet_core = pd.DataFrame({"core": 0.05 * pattern}, index=_monthly_index(n))

    levered_overlay = fb.scale_to_target_vol(overlay, financing_spread=0.0075).iloc[0]
    unlevered_core = fb.scale_to_target_vol(quiet_core, funded=("core",), financing_spread=0.0075).iloc[0]

    assert levered_overlay["excess"] == pytest.approx(levered_overlay["exposure_trend"] * 0.01)
    assert unlevered_core["exposure_core"] < 1.0
    assert unlevered_core["excess"] == pytest.approx(unlevered_core["exposure_core"] * 0.05)


def test_drawdown_counts_a_first_month_loss_from_opening_nav():
    idx = _monthly_index(3)
    excess = pd.Series([-0.10, 0.05, 0.05], index=idx)
    rf = pd.Series(0.0, index=idx)

    metrics = fb.window_metrics(excess, rf)

    # Wealth 1.0 -> 0.90 -> 0.945 -> 0.99225; worst peak-to-trough is the opening 10% loss.
    assert metrics["max_drawdown"] == pytest.approx(-0.10)
    assert metrics["net_cagr"] == pytest.approx(0.99225**4 - 1.0)


def test_sharpe_is_annualized_mean_excess_over_annualized_excess_vol():
    idx = _monthly_index(4)
    excess = pd.Series([0.02, 0.00, 0.01, 0.03], index=idx)
    rf = pd.Series(0.001, index=idx)

    metrics = fb.window_metrics(excess, rf)

    # mean 1.5%, sample std 1.2910% per month -> 0.015 * sqrt(12) / 0.012910 = 4.0249
    assert metrics["sharpe"] == pytest.approx(4.0249, abs=1e-4)
    assert metrics["ann_vol"] == pytest.approx(0.012910 * np.sqrt(12.0), abs=1e-5)


REQUIRED = {"2007_2015": 0.99, "2016_2025": 0.83}


def _results(rows: list[tuple[str, str, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["combination", "window", "sharpe", "max_drawdown"])


def test_stop_rule_needs_one_combination_to_clear_both_windows():
    results = _results(
        [
            ("strong_early_only", "2007_2015", 1.10, -0.12),
            ("strong_early_only", "2016_2025", 0.70, -0.12),
            ("weak_late_only", "2007_2015", 0.80, -0.12),
            ("weak_late_only", "2016_2025", 0.90, -0.12),
        ]
    )

    verdict = fb.apply_stop_rule(results, required_sharpe=REQUIRED, drawdown_limit=-0.20)

    assert verdict["go"] is False
    assert verdict["passing_combinations"] == []


def test_stop_rule_rejects_a_drawdown_beyond_the_ceiling_and_names_the_passing_rule():
    results = _results(
        [
            ("deep_drawdown", "2007_2015", 1.20, -0.21),
            ("deep_drawdown", "2016_2025", 1.00, -0.15),
            ("clears_both", "2007_2015", 0.99, -0.20),
            ("clears_both", "2016_2025", 0.85, -0.18),
        ]
    )

    verdict = fb.apply_stop_rule(results, required_sharpe=REQUIRED, drawdown_limit=-0.20)

    assert verdict["go"] is True
    assert verdict["passing_combinations"] == ["clears_both"]


def _write_aqr_like_workbook(path, sheet: str, header: list, rows: list[list]) -> None:
    preamble = [["AQR Capital Management, LLC - data set"], [None], ["Monthly excess returns."], [None]]
    frame = pd.DataFrame(preamble + [header] + rows)
    with pd.ExcelWriter(path) as writer:
        frame.to_excel(writer, sheet_name=sheet, header=False, index=False)
        pd.DataFrame([["Disclosures"]]).to_excel(writer, sheet_name="Disclosures", header=False, index=False)


def test_reads_a_factor_column_with_datetime_dates_and_a_blank_date_header(tmp_path):
    path = tmp_path / "tsmom.xlsx"
    _write_aqr_like_workbook(
        path,
        "TSMOM Factors",
        [None, "TSMOM", "TSMOM^EQ"],
        [[pd.Timestamp("1985-03-29"), 0.01, 0.02], [pd.Timestamp("1985-04-30"), -0.03, 0.04]],
    )

    series = fb.load_aqr_factor(path, sheet="TSMOM Factors", column="TSMOM")

    assert list(series.index) == [pd.Timestamp("1985-03-31"), pd.Timestamp("1985-04-30")]
    assert list(series) == [0.01, -0.03]


def test_reads_a_factor_column_with_text_dates_and_skips_missing_months(tmp_path):
    path = tmp_path / "century.xlsx"
    _write_aqr_like_workbook(
        path,
        "Century of Factor Premia",
        ["Date", "Currencies Carry", "All Macro Carry"],
        [["01/31/1974", None, 0.005], ["02/28/1974", 0.012, -0.002]],
    )

    series = fb.load_aqr_factor(path, sheet="Century of Factor Premia", column="Currencies Carry")

    assert list(series.index) == [pd.Timestamp("1974-02-28")]
    assert list(series) == [0.012]

