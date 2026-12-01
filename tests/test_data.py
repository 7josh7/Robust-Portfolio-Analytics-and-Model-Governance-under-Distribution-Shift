from __future__ import annotations

import numpy as np
import pandas as pd

from src import data


def test_discount_yield_to_daily_return_matches_91_day_tbill_convention() -> None:
    # 5.00% annualized bank discount yield on a 91-day T-bill:
    # P = 1 - 0.05 * (91 / 360) = 0.9873611111...
    # 91-day holding return R_91 = 1 / P - 1 = 0.0128006751...
    # Effective annual return over 365 days = (1 + R_91) ** (365 / 91) - 1
    # Daily trading-day return (252 days/yr) = (1 + R_91) ** (365 / (91 * 252)) - 1
    discount_pct = pd.Series([0.0, 5.0], index=pd.date_range("2024-01-01", periods=2, freq="B"))
    daily = data.discount_yield_to_daily_return(discount_pct, maturity_days=91, trading_days_per_year=252)

    assert np.isclose(daily.iloc[0], 0.0)
    price = 1.0 - 0.05 * (91.0 / 360.0)
    expected_91d = (1.0 / price) - 1.0
    expected_daily = (1.0 + expected_91d) ** (365.0 / (91.0 * 252.0)) - 1.0
    assert np.isclose(daily.iloc[1], expected_daily, rtol=1e-12)


def test_align_cash_returns_forward_fills_monthly_series_onto_trading_calendar() -> None:
    monthly_dates = pd.to_datetime(["2024-01-01", "2024-02-01"])
    monthly_rf = pd.Series([0.0001, 0.0002], index=monthly_dates, name="cash_return")
    trading_index = pd.to_datetime(["2024-01-02", "2024-01-15", "2024-02-01", "2024-02-15"])

    aligned = data.align_cash_returns(monthly_rf, trading_index)

    assert list(aligned.index) == list(trading_index)
    assert np.allclose(aligned.to_numpy(), [0.0001, 0.0001, 0.0002, 0.0002])
