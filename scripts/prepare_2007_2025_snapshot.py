from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src import data  # noqa: E402


DEFAULT_SNAPSHOT_START = "2007-04-01"
DEFAULT_SNAPSHOT_END = "2025-12-31"
DEFAULT_MAX_INCEPTION_DATE = "2007-04-30"
DEFAULT_MIN_END_DATE = "2025-12-26"


def compute_sha256(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_snapshot(
    prices: pd.DataFrame,
    cash_returns: pd.Series,
    expected_tickers: list[str] | None = None,
    max_inception_date: str = DEFAULT_MAX_INCEPTION_DATE,
    min_end_date: str = DEFAULT_MIN_END_DATE,
    jump_threshold: float = 0.25,
) -> dict[str, Any]:
    """Verify ticker coverage, inception dates, missingness, jumps, and cash alignment."""

    tickers = list(expected_tickers) if expected_tickers is not None else list(data.DEFAULT_UNIVERSE)
    missing_tickers = [t for t in tickers if t not in prices.columns]
    present_tickers = [t for t in tickers if t in prices.columns]

    max_inception_ts = pd.Timestamp(max_inception_date)
    min_end_ts = pd.Timestamp(min_end_date)

    ticker_coverage: dict[str, dict[str, Any]] = {}
    late_inception_tickers: list[str] = []
    early_end_tickers: list[str] = []
    first_valid_dates: list[pd.Timestamp] = []
    last_valid_dates: list[pd.Timestamp] = []

    for ticker in present_tickers:
        col = prices[ticker].dropna()
        first_dt = col.index.min() if not col.empty else None
        last_dt = col.index.max() if not col.empty else None
        if first_dt is None or first_dt > max_inception_ts:
            late_inception_tickers.append(ticker)
        if last_dt is None or last_dt < min_end_ts:
            early_end_tickers.append(ticker)
        if first_dt is not None:
            first_valid_dates.append(first_dt)
        if last_dt is not None:
            last_valid_dates.append(last_dt)
        ticker_coverage[ticker] = {
            "first_valid_date": first_dt.strftime("%Y-%m-%d") if first_dt is not None else None,
            "last_valid_date": last_dt.strftime("%Y-%m-%d") if last_dt is not None else None,
            "raw_observations": int(col.shape[0]),
            "raw_missing_after_first": int(prices.loc[first_dt:, ticker].isna().sum()) if first_dt is not None else int(prices.shape[0]),
        }

    common_start_ts = max(first_valid_dates) if first_valid_dates else None
    common_end_ts = min(last_valid_dates) if last_valid_dates else None

    if present_tickers and common_start_ts is not None and common_end_ts is not None and common_start_ts <= common_end_ts:
        common_panel = prices.loc[common_start_ts:common_end_ts, present_tickers]
        missing_in_common = int(common_panel.isna().sum().sum())
        non_positive_count = int((common_panel <= 0).sum().sum())
        jumps_df = data.split_adjusted_jump_flags(common_panel, threshold=jump_threshold)
        jump_records = [
            {
                "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
                "asset": str(row["asset"]),
                "absolute_price_jump": float(row["absolute_price_jump"]),
            }
            for _, row in jumps_df.iterrows()
        ]
        aligned_cash = data.align_cash_returns(cash_returns, common_panel.index, fill_value=np.nan)
        cash_missing_count = int(aligned_cash.isna().sum())
        cash_nonfinite_count = int((~np.isfinite(aligned_cash)).sum())
        cash_ann_return = float((1.0 + aligned_cash.fillna(0.0)).prod() ** (252.0 / len(aligned_cash)) - 1.0)
        n_trading_days = int(common_panel.shape[0])
    else:
        missing_in_common = -1
        non_positive_count = -1
        jump_records = []
        cash_missing_count = -1
        cash_nonfinite_count = -1
        cash_ann_return = float("nan")
        n_trading_days = 0

    passed = (
        len(missing_tickers) == 0
        and len(late_inception_tickers) == 0
        and len(early_end_tickers) == 0
        and missing_in_common == 0
        and non_positive_count == 0
        and cash_missing_count == 0
        and cash_nonfinite_count == 0
        and n_trading_days > 0
    )

    return {
        "passed": passed,
        "expected_tickers": tickers,
        "missing_tickers": missing_tickers,
        "late_inception_tickers": late_inception_tickers,
        "early_end_tickers": early_end_tickers,
        "common_start_date": common_start_ts.strftime("%Y-%m-%d") if common_start_ts is not None else None,
        "common_end_date": common_end_ts.strftime("%Y-%m-%d") if common_end_ts is not None else None,
        "n_trading_days": n_trading_days,
        "missing_in_common_panel": missing_in_common,
        "non_positive_price_count": non_positive_count,
        "jump_flags": jump_records,
        "cash_missing_count": cash_missing_count,
        "cash_nonfinite_count": cash_nonfinite_count,
        "cash_annualized_return": cash_ann_return,
        "ticker_coverage": ticker_coverage,
    }


def prepare_snapshot(
    start: str = DEFAULT_SNAPSHOT_START,
    end: str = DEFAULT_SNAPSHOT_END,
    prices_path: str | Path = "data/prices_2007_2025.parquet",
    cash_path: str | Path = "data/cash_returns_2007_2025.parquet",
    refresh: bool = False,
) -> dict[str, Any]:
    """Download/load, clean, verify, and checksum the 2007-2025 ETF + T-bill snapshot."""

    prices_file = Path(prices_path)
    cash_file = Path(cash_path)

    raw_prices = data.load_or_download_price_data(
        tickers=data.DEFAULT_UNIVERSE,
        start=start,
        end=end,
        raw_data_path=prices_file,
        auto_adjust=True,
        progress=False,
        refresh=refresh,
    )
    cleaned_prices = data.clean_price_panel(raw_prices)
    cash_series = data.load_or_download_cash_returns(
        start=start,
        end=end,
        raw_data_path=cash_file,
        source="fred_dtb3",
        refresh=refresh,
    )

    report = verify_snapshot(
        prices=cleaned_prices,
        cash_returns=cash_series,
        expected_tickers=list(data.DEFAULT_UNIVERSE),
        max_inception_date=DEFAULT_MAX_INCEPTION_DATE,
        min_end_date=DEFAULT_MIN_END_DATE,
    )
    if not report["passed"]:
        raise RuntimeError(f"Snapshot verification failed: {json.dumps(report, indent=2)}")

    # Persist the verified common-calendar panel deterministically when refreshing or if unaligned.
    common_start = pd.Timestamp(report["common_start_date"])
    common_end = pd.Timestamp(report["common_end_date"])
    verified_prices = cleaned_prices.loc[common_start:common_end, list(data.DEFAULT_UNIVERSE)]
    verified_prices.to_parquet(prices_file)

    aligned_cash = data.align_cash_returns(cash_series, verified_prices.index, fill_value=0.0)
    aligned_cash.to_frame("cash_return").to_parquet(cash_file)

    bundle = data.compute_returns(verified_prices)
    quality = data.build_data_quality_report(verified_prices, bundle.simple_returns)

    report["prices_path"] = str(prices_file)
    report["cash_path"] = str(cash_file)
    report["prices_sha256"] = compute_sha256(prices_file)
    report["cash_sha256"] = compute_sha256(cash_file)
    report["n_return_days"] = int(bundle.simple_returns.shape[0])
    report["return_start_date"] = bundle.simple_returns.index.min().strftime("%Y-%m-%d")
    report["return_end_date"] = bundle.simple_returns.index.max().strftime("%Y-%m-%d")
    report["annualized_volatility"] = {
        str(k): float(v) for k, v in quality["annualized_volatility"].items()
    }
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and verify the 2007-2025 ETF + T-bill dataset snapshot.")
    parser.add_argument("--start", default=DEFAULT_SNAPSHOT_START)
    parser.add_argument("--end", default=DEFAULT_SNAPSHOT_END)
    parser.add_argument("--prices-path", default="data/prices_2007_2025.parquet")
    parser.add_argument("--cash-path", default="data/cash_returns_2007_2025.parquet")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--manifest-json", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = prepare_snapshot(
        start=args.start,
        end=args.end,
        prices_path=args.prices_path,
        cash_path=args.cash_path,
        refresh=args.refresh,
    )
    if args.manifest_json:
        out_path = Path(args.manifest_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
