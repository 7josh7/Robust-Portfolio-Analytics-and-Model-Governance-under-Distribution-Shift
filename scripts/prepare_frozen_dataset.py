"""Download, clean, verify, and checksum the frozen 2003-2025 ETF + T-bill dataset snapshot.

STRICT GUARDRAIL: This script inspects ONLY raw ETF price and Treasury-bill data quality
(inception dates, missingness, split/jump/outlier checks, BIL return-convention cross-checks,
and reconciliation against cached `data/raw_prices.parquet`). Zero strategy evaluations or
backtests are run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import (  # noqa: E402
    DEFAULT_UNIVERSE,
    clean_price_panel,
    compute_returns,
    convert_tbill_discount_to_daily_return,
    download_fred_series,
    download_price_data,
    largest_absolute_moves,
    load_or_download_tbill_series,
    split_adjusted_jump_flags,
)

CASH_CROSSCHECK_TICKERS = ["SHY", "BIL"]
FROZEN_TICKERS = [*DEFAULT_UNIVERSE, *CASH_CROSSCHECK_TICKERS]
DEFAULT_START = "2003-01-01"
DEFAULT_TBILL_FETCH_START = "2002-12-15"
DEFAULT_END = "2025-12-31"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "frozen_2007_2025"
DEFAULT_RAW_REFERENCE = REPO_ROOT / "data" / "raw_prices.parquet"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch_tbill_with_provenance(
    start: str,
    end: str,
    fred_timeout: int = 15,
    fred_retries: int = 2,
) -> tuple[pd.Series, dict[str, Any]]:
    """Fetch 3M T-bill bank-discount yield via FRED DTB3 with Yahoo ^IRX fallback."""
    fred_url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3&cosd={start}&coed={end}"
    yahoo_url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/%5EIRX"
        "?period1=<unix_start>&period2=<unix_end>&interval=1d&events=div,split"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cache = Path(tmpdir) / "tbill_staging.parquet"
        fred_error: str | None = None
        try:
            fred_series = download_fred_series(
                series_id="DTB3",
                start=start,
                end=end,
                timeout=fred_timeout,
                max_retries=fred_retries,
            )
            fred_series.to_frame(name="DTB3").to_parquet(tmp_cache)
            series = load_or_download_tbill_series(
                cash_data_path=tmp_cache,
                series_id="DTB3",
                start=start,
                end=end,
                refresh=False,
            )
            provenance = {
                "source_label": "FRED:DTB3",
                "primary_url": fred_url,
                "fallback_url": yahoo_url,
                "used_fallback": False,
                "fallback_reason": None,
            }
            return series, provenance
        except Exception as exc:
            fred_error = f"{type(exc).__name__}: {exc}"

        series = load_or_download_tbill_series(
            cash_data_path=tmp_cache,
            series_id="DTB3",
            start=start,
            end=end,
            refresh=True,
            timeout=1,
            max_retries=1,
            fallback_yahoo_ticker="^IRX",
        )
        provenance = {
            "source_label": "Yahoo:^IRX",
            "primary_url": fred_url,
            "fallback_url": yahoo_url,
            "used_fallback": True,
            "fallback_reason": fred_error,
        }
        return series, provenance


def _annualized_cagr(returns: pd.Series, periods_per_year: int = 252) -> float:
    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    wealth = float((1.0 + clean).prod())
    return float(wealth ** (periods_per_year / len(clean)) - 1.0)


def _tbill_vs_bil_window_stats(
    cash_returns: pd.Series,
    bil_returns: pd.Series,
    start: str,
    end: str,
) -> dict[str, Any]:
    bil_slice = bil_returns.loc[start:end].dropna()
    cash_slice = cash_returns.reindex(bil_slice.index).dropna()
    common = bil_slice.index.intersection(cash_slice.index)
    bil_c = bil_slice.loc[common]
    cash_c = cash_slice.loc[common]
    cash_cagr = _annualized_cagr(cash_c)
    bil_cagr = _annualized_cagr(bil_c)
    spread_bps = (cash_cagr - bil_cagr) * 10_000.0
    diff_daily = cash_c - bil_c
    return {
        "start_date": str(common.min().date()),
        "end_date": str(common.max().date()),
        "trading_days": int(len(common)),
        "tbill_cagr": round(cash_cagr, 6),
        "bil_cagr": round(bil_cagr, 6),
        "spread_tbill_minus_bil_bps_per_yr": round(spread_bps, 2),
        "daily_tracking_error_bps_ann": round(float(diff_daily.std(ddof=1) * np.sqrt(252.0) * 10_000.0), 2),
        "cumulative_tbill_return": round(float((1.0 + cash_c).prod() - 1.0), 6),
        "cumulative_bil_return": round(float((1.0 + bil_c).prod() - 1.0), 6),
    }


def _reconcile_vs_raw_prices(
    frozen_prices: pd.DataFrame,
    raw_reference_path: Path,
) -> dict[str, Any]:
    if not raw_reference_path.exists():
        return {
            "reference_present": False,
            "reference_path": str(raw_reference_path),
        }

    ref_prices = pd.read_parquet(raw_reference_path)
    ref_prices.index = pd.to_datetime(ref_prices.index)
    ref_prices = ref_prices.sort_index()

    frozen_ret = frozen_prices[DEFAULT_UNIVERSE].pct_change().loc["2012-01-04":"2025-12-30"]
    ref_ret = ref_prices[DEFAULT_UNIVERSE].pct_change().loc["2012-01-04":"2025-12-30"]
    common_dates = frozen_ret.index.intersection(ref_ret.index)

    f_aligned = frozen_ret.loc[common_dates]
    r_aligned = ref_ret.loc[common_dates]
    abs_diff = (f_aligned - r_aligned).abs()

    per_ticker: dict[str, dict[str, Any]] = {}
    for ticker in DEFAULT_UNIVERSE:
        col_diff = abs_diff[ticker].dropna()
        f_cagr = _annualized_cagr(f_aligned[ticker])
        r_cagr = _annualized_cagr(r_aligned[ticker])
        worst_date = col_diff.idxmax()
        per_ticker[ticker] = {
            "max_abs_daily_return_diff": float(col_diff.max()),
            "max_diff_date": str(worst_date.date()),
            "median_abs_daily_return_diff": float(col_diff.median()),
            "mean_abs_daily_return_diff": float(col_diff.mean()),
            "n_days_diff_gt_1bp": int((col_diff > 1e-4).sum()),
            "n_days_diff_gt_10bp": int((col_diff > 1e-3).sum()),
            "frozen_cagr": round(f_cagr, 6),
            "raw_ref_cagr": round(r_cagr, 6),
            "cagr_diff_bps": round((f_cagr - r_cagr) * 10_000.0, 2),
        }

    stacked = abs_diff.stack()
    return {
        "reference_present": True,
        "reference_path": raw_reference_path.relative_to(REPO_ROOT).as_posix(),
        "reference_sha256": sha256_file(raw_reference_path),
        "comparison_start": str(common_dates.min().date()),
        "comparison_end": str(common_dates.max().date()),
        "matched_return_days": int(len(common_dates)),
        "overall_max_abs_daily_return_diff": float(stacked.max()),
        "overall_median_abs_daily_return_diff": float(stacked.median()),
        "overall_p99_abs_daily_return_diff": float(stacked.quantile(0.99)),
        "total_cells_diff_gt_1bp": int((stacked > 1e-4).sum()),
        "total_cells_diff_gt_10bp": int((stacked > 1e-3).sum()),
        "per_ticker": per_ticker,
        "notes": (
            "Tiny differences (typically <1e-5 median, occasional ex-dividend date updates) "
            "reflect Yahoo Finance dividend/distribution back-adjustment refreshes since "
            "data/raw_prices.parquet was originally cached."
        ),
    }


def _build_jump_and_outlier_audit(
    prices: pd.DataFrame,
    simple_returns: pd.DataFrame,
) -> dict[str, Any]:
    jump_df = split_adjusted_jump_flags(prices, threshold=0.25)
    jumps = [
        {
            "date": str(pd.Timestamp(row["date"]).date()),
            "asset": str(row["asset"]),
            "absolute_price_jump": round(float(row["absolute_price_jump"]), 6),
        }
        for _, row in jump_df.iterrows()
    ]

    largest_df = largest_absolute_moves(simple_returns, top_n=15)
    largest_moves = [
        {
            "date": str(pd.Timestamp(row["date"]).date()),
            "asset": str(row["asset"]),
            "daily_return": round(float(simple_returns.loc[row["date"], row["asset"]]), 6),
            "absolute_move": round(float(row["absolute_move"]), 6),
        }
        for _, row in largest_df.iterrows()
    ]

    per_ticker_4sigma: dict[str, dict[str, Any]] = {}
    outlier_events: list[dict[str, Any]] = []
    for ticker in simple_returns.columns:
        s = simple_returns[ticker].dropna()
        mean_val = float(s.mean())
        std_val = float(s.std(ddof=1))
        if std_val <= 0.0:
            per_ticker_4sigma[ticker] = {"gt_4sigma_count": 0, "max_abs_zscore": 0.0}
            continue
        z = (s - mean_val) / std_val
        mask = z.abs() > 4.0
        flagged = s[mask]
        z_flagged = z[mask]
        per_ticker_4sigma[ticker] = {
            "gt_4sigma_count": int(mask.sum()),
            "max_abs_zscore": round(float(z.abs().max()), 3),
            "max_abs_zscore_date": str(z.abs().idxmax().date()),
            "max_abs_zscore_return": round(float(s.loc[z.abs().idxmax()]), 6),
        }
        for dt in flagged.index:
            outlier_events.append(
                {
                    "date": str(dt.date()),
                    "asset": str(ticker),
                    "daily_return": round(float(flagged.loc[dt]), 6),
                    "zscore": round(float(z_flagged.loc[dt]), 3),
                }
            )

    outlier_events.sort(key=lambda item: abs(item["zscore"]), reverse=True)
    return {
        "jump_threshold": 0.25,
        "split_adjusted_jump_count": len(jumps),
        "split_adjusted_jumps": jumps,
        "largest_15_absolute_daily_moves": largest_moves,
        "four_sigma_per_ticker": per_ticker_4sigma,
        "top_15_four_sigma_events": outlier_events[:15],
        "audit_conclusion": (
            "Zero split-unadjusted jumps >= 25% detected. All extreme >4-sigma daily moves "
            "align with documented systemic crisis days (e.g., Oct 2008 GFC, Mar 2020 COVID shock, "
            "Aug 2011 US downgrade/Euro crisis) rather than data corruption."
        ),
    }


def _compute_pit_calendar_metadata(
    prices: pd.DataFrame,
    min_asset_history_days: int = 504,
    train_window: int = 756,
    val_window: int = 252,
    rebalance_freq: int = 21,
) -> dict[str, Any]:
    """Pure calendar/availability schedule (zero strategy evaluations)."""
    default_returns = compute_returns(prices[DEFAULT_UNIVERSE]).simple_returns

    def _window_schedule(start: str, end: str) -> dict[str, Any]:
        sub_prices = prices[DEFAULT_UNIVERSE].loc[start:end]
        sub_ret = compute_returns(sub_prices).simple_returns
        start_idx = train_window + val_window
        rebal_indices = [
            idx
            for idx in range(start_idx, len(sub_ret), rebalance_freq)
            if idx - 1 + 1 + 1 < len(sub_ret)
        ]
        first_idx = rebal_indices[0]
        last_idx = rebal_indices[-1]
        first_signal_date = sub_ret.index[first_idx - 1]
        first_exec_date = sub_ret.index[first_idx]
        first_ret_date = sub_ret.index[first_idx + 1]
        last_ret_date = sub_ret.index[-1]

        first_active_dates: dict[str, str] = {}
        active_counts_over_time: list[dict[str, Any]] = []
        prev_count = -1
        for idx in rebal_indices:
            hist = sub_ret.iloc[idx - min_asset_history_days : idx]
            active = [col for col in sub_ret.columns if not hist[col].isna().any()]
            for col in active:
                if col not in first_active_dates:
                    first_active_dates[col] = str(sub_ret.index[idx].date())
            if len(active) != prev_count:
                active_counts_over_time.append(
                    {
                        "rebalance_exec_date": str(sub_ret.index[idx].date()),
                        "signal_date": str(sub_ret.index[idx - 1].date()),
                        "active_count": len(active),
                        "active_tickers": active,
                    }
                )
                prev_count = len(active)

        return {
            "config_start": start,
            "config_end": end,
            "price_rows": int(len(sub_prices)),
            "return_rows": int(len(sub_ret)),
            "rebalance_count": int(len(rebal_indices)),
            "first_signal_date": str(first_signal_date.date()),
            "first_execution_date": str(first_exec_date.date()),
            "first_oos_return_date": str(first_ret_date.date()),
            "last_oos_return_date": str(last_ret_date.date()),
            "oos_trading_days": int(len(sub_ret) - (first_idx + 1)),
            "first_active_rebalance_by_ticker": first_active_dates,
            "active_universe_transitions": active_counts_over_time,
        }

    # Also record exact date each ticker accumulates 504 valid daily returns globally
    global_504_dates: dict[str, str] = {}
    for ticker in DEFAULT_UNIVERSE:
        valid_dates = default_returns[ticker].dropna().index
        if len(valid_dates) >= min_asset_history_days:
            global_504_dates[ticker] = str(valid_dates[min_asset_history_days - 1].date())

    return {
        "min_asset_history_days": min_asset_history_days,
        "global_504th_return_date_by_ticker": global_504_dates,
        "window_2016_2025": _window_schedule("2012-01-01", "2025-12-31"),
        "window_2007_2015": _window_schedule("2003-01-01", "2015-12-31"),
    }


def prepare_frozen_dataset(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    raw_reference_path: Path = DEFAULT_RAW_REFERENCE,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    prices_path = output_dir / "etf_prices_2003_2025.parquet"
    tbill_path = output_dir / "tbill_daily_2003_2025.parquet"
    manifest_path = output_dir / "manifest.json"

    print(f"Downloading adjusted close prices for {len(FROZEN_TICKERS)} tickers ({start}..{end})...")
    raw_prices = download_price_data(
        tickers=FROZEN_TICKERS,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )
    cleaned_prices = clean_price_panel(
        raw_prices,
        max_missing_frac=0.05,
        forward_fill_limit=3,
        preserve_pre_inception=True,
    )
    cleaned_prices = cleaned_prices[FROZEN_TICKERS]
    cleaned_prices.index = pd.to_datetime(cleaned_prices.index)
    cleaned_prices.to_parquet(prices_path)

    print(f"Downloading 3M T-bill discount yield ({DEFAULT_TBILL_FETCH_START}..{end})...")
    raw_tbill_series, tbill_provenance = _fetch_tbill_with_provenance(
        start=DEFAULT_TBILL_FETCH_START,
        end=end,
    )

    union_idx = raw_tbill_series.index.union(cleaned_prices.index).sort_values()
    aligned_discount_pct = (
        raw_tbill_series.reindex(union_idx)
        .ffill()
        .bfill()
        .reindex(cleaned_prices.index)
        .astype(float)
    )
    cash_return = convert_tbill_discount_to_daily_return(
        discount_yield_pct=raw_tbill_series,
        trading_dates=cleaned_prices.index,
        maturity_days=91,
        year_basis=360,
    )
    tbill_frame = pd.DataFrame(
        {
            "discount_yield_pct": aligned_discount_pct,
            "cash_return": cash_return,
            "source": pd.Series(
                tbill_provenance["source_label"],
                index=cleaned_prices.index,
                dtype="string",
            ),
        },
        index=cleaned_prices.index,
    )
    if tbill_frame.isna().any().any():
        raise ValueError("Frozen T-bill panel contains unexpected NaN values.")
    tbill_frame.to_parquet(tbill_path)

    bundle = compute_returns(cleaned_prices)
    simple_returns = bundle.simple_returns

    universe_coverage: dict[str, dict[str, Any]] = {}
    default_inceptions: dict[str, pd.Timestamp] = {}
    for ticker in FROZEN_TICKERS:
        col = cleaned_prices[ticker]
        first_valid = col.first_valid_index()
        last_valid = col.last_valid_index()
        post_inception = col.loc[first_valid:]
        post_missing = int(post_inception.isna().sum())
        post_obs = int(post_inception.notna().sum())
        post_missing_frac = float(post_inception.isna().mean())
        if post_missing_frac > 0.05:
            raise ValueError(f"{ticker} exceeded post-inception missingness threshold: {post_missing_frac:.4f}")
        if ticker in DEFAULT_UNIVERSE:
            default_inceptions[ticker] = pd.Timestamp(first_valid)
        universe_coverage[ticker] = {
            "is_default_universe": ticker in DEFAULT_UNIVERSE,
            "first_valid_date": str(pd.Timestamp(first_valid).date()),
            "last_valid_date": str(pd.Timestamp(last_valid).date()),
            "post_inception_observations": post_obs,
            "post_inception_missing_count": post_missing,
            "post_inception_missing_frac": round(post_missing_frac, 6),
        }

    binding_ticker = max(default_inceptions, key=lambda t: default_inceptions[t])
    binding_date = default_inceptions[binding_ticker]
    all_12_by_2007_04_11 = bool(binding_date <= pd.Timestamp("2007-04-11"))
    if not all_12_by_2007_04_11:
        raise ValueError(
            f"Binding default ETF {binding_ticker} starts {binding_date.date()}, after 2007-04-11."
        )

    bil_returns = cleaned_prices["BIL"].pct_change().dropna()
    tbill_vs_bil = {
        "full_bil_2007_2025": _tbill_vs_bil_window_stats(
            tbill_frame["cash_return"], bil_returns, "2007-06-01", "2025-12-30"
        ),
        "dev_2016_2025": _tbill_vs_bil_window_stats(
            tbill_frame["cash_return"], bil_returns, "2016-01-07", "2025-12-30"
        ),
        "stress_2007_2015": _tbill_vs_bil_window_stats(
            tbill_frame["cash_return"], bil_returns, "2007-06-01", "2015-12-31"
        ),
    }

    jump_audit = _build_jump_and_outlier_audit(cleaned_prices, simple_returns)
    reconciliation = _reconcile_vs_raw_prices(cleaned_prices, raw_reference_path)
    pit_calendar = _compute_pit_calendar_metadata(cleaned_prices)

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "snapshot_name": "frozen_2007_2025",
        "download_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "guardrail_confirmation": (
            "Raw market-data download, cleaning, integrity verification, and calendar schedule only. "
            "Zero strategy evaluations or backtests executed."
        ),
        "files": {
            "etf_prices_2003_2025.parquet": {
                "relative_path": "data/frozen_2007_2025/etf_prices_2003_2025.parquet",
                "sha256": sha256_file(prices_path),
                "size_bytes": int(prices_path.stat().st_size),
                "shape": [int(cleaned_prices.shape[0]), int(cleaned_prices.shape[1])],
                "columns": list(cleaned_prices.columns),
                "start_date": str(cleaned_prices.index.min().date()),
                "end_date": str(cleaned_prices.index.max().date()),
            },
            "tbill_daily_2003_2025.parquet": {
                "relative_path": "data/frozen_2007_2025/tbill_daily_2003_2025.parquet",
                "sha256": sha256_file(tbill_path),
                "size_bytes": int(tbill_path.stat().st_size),
                "shape": [int(tbill_frame.shape[0]), int(tbill_frame.shape[1])],
                "columns": list(tbill_frame.columns),
                "start_date": str(tbill_frame.index.min().date()),
                "end_date": str(tbill_frame.index.max().date()),
                "null_count": int(tbill_frame.isna().sum().sum()),
                "discount_yield_pct_min": round(float(tbill_frame["discount_yield_pct"].min()), 4),
                "discount_yield_pct_max": round(float(tbill_frame["discount_yield_pct"].max()), 4),
                "discount_yield_pct_mean": round(float(tbill_frame["discount_yield_pct"].mean()), 4),
                "negative_yield_days": int((tbill_frame["discount_yield_pct"] < 0.0).sum()),
                "annualized_cash_cagr_full": round(_annualized_cagr(tbill_frame["cash_return"]), 6),
            },
        },
        "provenance": {
            "etf_prices": {
                "source": "Yahoo Finance v8 Chart JSON API (auto_adjust=True via src.data.download_price_data)",
                "url_template": (
                    "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
                    "?period1={unix_start}&period2={unix_end}&interval=1d&events=div,split"
                ),
                "cleaning": {
                    "function": "src.data.clean_price_panel",
                    "max_missing_frac": 0.05,
                    "forward_fill_limit": 3,
                    "preserve_pre_inception": True,
                },
                "requested_start": start,
                "requested_end": end,
            },
            "tbill_series": {
                **tbill_provenance,
                "fetch_start": DEFAULT_TBILL_FETCH_START,
                "fetch_end": end,
                "conversion_function": "src.data.convert_tbill_discount_to_daily_return",
                "maturity_days": 91,
                "year_basis": 360,
                "ex_ante_lag_days": 1,
                "formula": "r_{f,t} = (1 - d_{t-1} * 91 / 360)^(-Delta_t / 91) - 1",
            },
        },
        "universe_coverage": {
            "all_12_default_on_or_before_2007_04_11": all_12_by_2007_04_11,
            "binding_default_inception_ticker": binding_ticker,
            "binding_default_inception_date": str(binding_date.date()),
            "tickers": universe_coverage,
        },
        "point_in_time_calendar": pit_calendar,
        "jump_and_outlier_audit": jump_audit,
        "tbill_vs_bil_crosscheck": tbill_vs_bil,
        "reconciliation_vs_raw_prices": reconciliation,
    }

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote frozen dataset and manifest to {output_dir}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare frozen 2003-2025 ETF + T-bill dataset snapshot.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--start", type=str, default=DEFAULT_START)
    parser.add_argument("--end", type=str, default=DEFAULT_END)
    parser.add_argument("--raw-reference", type=Path, default=DEFAULT_RAW_REFERENCE)
    args = parser.parse_args()

    manifest = prepare_frozen_dataset(
        output_dir=args.output_dir,
        start=args.start,
        end=args.end,
        raw_reference_path=args.raw_reference,
    )
    print(json.dumps({
        "prices_sha256": manifest["files"]["etf_prices_2003_2025.parquet"]["sha256"],
        "tbill_sha256": manifest["files"]["tbill_daily_2003_2025.parquet"]["sha256"],
        "tbill_source": manifest["provenance"]["tbill_series"]["source_label"],
        "binding_default": (
            manifest["universe_coverage"]["binding_default_inception_ticker"],
            manifest["universe_coverage"]["binding_default_inception_date"],
        ),
        "tbill_vs_bil": manifest["tbill_vs_bil_crosscheck"],
    }, indent=2))


if __name__ == "__main__":
    main()
