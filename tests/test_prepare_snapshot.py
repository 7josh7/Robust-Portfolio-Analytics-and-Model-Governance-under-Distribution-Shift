from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.prepare_2007_2025_snapshot import compute_sha256, verify_snapshot


def _make_synthetic_panel(
    tickers: list[str],
    start: str = "2007-04-11",
    periods: int = 30,
) -> tuple[pd.DataFrame, pd.Series]:
    dates = pd.date_range(start, periods=periods, freq="B")
    rng = np.random.default_rng(42)
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.01, size=(periods, len(tickers))), axis=0),
        index=dates,
        columns=tickers,
    )
    cash = pd.Series(0.0001, index=dates, name="cash_return")
    return prices, cash


def test_verify_snapshot_passes_for_clean_panel() -> None:
    tickers = ["SPY", "TLT", "HYG"]
    prices, cash = _make_synthetic_panel(tickers, start="2007-04-11", periods=30)

    report = verify_snapshot(
        prices=prices,
        cash_returns=cash,
        expected_tickers=tickers,
        max_inception_date="2007-04-30",
        min_end_date="2007-05-15",
    )

    assert report["passed"] is True
    assert report["missing_tickers"] == []
    assert report["late_inception_tickers"] == []
    assert report["non_positive_price_count"] == 0
    assert report["common_start_date"] == "2007-04-11"
    assert report["n_trading_days"] == 30


def test_verify_snapshot_flags_late_inception_and_missing_ticker() -> None:
    tickers = ["SPY", "TLT", "HYG"]
    prices, cash = _make_synthetic_panel(["SPY", "HYG"], start="2007-04-11", periods=30)
    prices.loc[prices.index[:20], "HYG"] = np.nan  # starts in May 2007 -> late

    report = verify_snapshot(
        prices=prices,
        cash_returns=cash,
        expected_tickers=tickers,
        max_inception_date="2007-04-30",
        min_end_date="2007-05-15",
    )

    assert report["passed"] is False
    assert report["missing_tickers"] == ["TLT"]
    assert report["late_inception_tickers"] == ["HYG"]


def test_compute_sha256_matches_hashlib(tmp_path: Path) -> None:
    target = tmp_path / "sample.bin"
    payload = b"frozen-2007-2025-snapshot"
    target.write_bytes(payload)

    expected = hashlib.sha256(payload).hexdigest()
    assert compute_sha256(target) == expected
