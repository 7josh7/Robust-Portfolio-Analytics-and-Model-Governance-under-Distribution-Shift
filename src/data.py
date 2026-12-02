from __future__ import annotations

import hashlib
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import quote

import numpy as np
import pandas as pd


DEFAULT_UNIVERSE = [
    "SPY",
    "QQQ",
    "IWM",
    "EFA",
    "EEM",
    "TLT",
    "IEF",
    "LQD",
    "HYG",
    "GLD",
    "DBC",
    "VNQ",
]


LARGE_UNIVERSE = [
    "SPY",
    "QQQ",
    "IWM",
    "EFA",
    "EEM",
    "TLT",
    "IEF",
    "LQD",
    "HYG",
    "GLD",
    "DBC",
    "VNQ",
    "XLF",
    "XLK",
    "XLE",
    "XLI",
    "XLP",
    "XLY",
    "XLV",
    "XLU",
    "XLB",
    "XLC",
    "TIP",
    "EMB",
    "BND",
    "AGG",
    "SHY",
    "MBB",
    "RWX",
    "IAU",
]


@dataclass
class DataBundle:
    prices: pd.DataFrame
    simple_returns: pd.DataFrame
    log_returns: pd.DataFrame


def sha256_file(path: str | Path, chunk_size: int = 65536) -> str:
    """Compute the lowercase hex SHA-256 checksum of a file on disk."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_yahoo_v8_chart_prices(
    tickers: list[str],
    start: str,
    end: str | None = None,
    auto_adjust: bool = True,
    timeout: int = 20,
    max_retries: int = 3,
) -> pd.DataFrame:
    """Fallback downloader using Yahoo Finance v8 JSON chart API."""

    import requests

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end is not None else None
    period1 = int(pd.Timestamp(start_ts, tz="UTC").timestamp())
    if end_ts is not None:
        period2 = int((pd.Timestamp(end_ts, tz="UTC") + pd.Timedelta(days=1)).timestamp())
    else:
        period2 = int(pd.Timestamp.now(tz="UTC").timestamp())

    headers = {"User-Agent": "Mozilla/5.0"}
    series_map: dict[str, pd.Series] = {}

    for ticker in tickers:
        encoded_ticker = quote(ticker, safe="")
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded_ticker}"
            f"?period1={period1}&period2={period2}&interval=1d&events=div,split"
        )
        last_exc: Exception | None = None
        payload: dict | None = None
        for attempt in range(max_retries):
            try:
                resp = requests.get(url, headers=headers, timeout=timeout)
                resp.raise_for_status()
                payload = resp.json()
                break
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_retries:
                    time.sleep(0.2 * (attempt + 1))
        if payload is None:
            raise RuntimeError(f"Failed to download Yahoo v8 chart data for {ticker}") from last_exc

        results = payload.get("chart", {}).get("result") or []
        if not results:
            raise ValueError(f"No chart result returned by Yahoo v8 API for {ticker}.")
        result = results[0]
        timestamps = result.get("timestamp") or []
        indicators = result.get("indicators", {})
        if auto_adjust and indicators.get("adjclose"):
            values = indicators["adjclose"][0].get("adjclose")
        else:
            values = indicators.get("quote", [{}])[0].get("close")
        if not timestamps or values is None:
            raise ValueError(f"Missing price series in Yahoo v8 API response for {ticker}.")

        dates = (
            pd.to_datetime(timestamps, unit="s", utc=True)
            .tz_convert("America/New_York")
            .normalize()
            .tz_localize(None)
        )
        series = pd.Series(pd.to_numeric(values, errors="coerce"), index=dates, name=ticker, dtype=float)
        series = series[~series.index.duplicated(keep="last")].sort_index()
        series_map[ticker] = series

    prices = pd.DataFrame(series_map).sort_index()
    prices = prices.loc[prices.index >= start_ts]
    if end_ts is not None:
        prices = prices.loc[prices.index <= end_ts]
    if prices.empty:
        raise ValueError("No price data was returned by Yahoo Finance v8 chart API.")
    return prices[tickers]


def download_yahoo_v8_prices(
    tickers: Iterable[str],
    start: str,
    end: str | None = None,
    auto_adjust: bool = True,
    timeout: int = 20,
    max_retries: int = 3,
) -> pd.DataFrame:
    """Public wrapper around the Yahoo Finance v8 JSON chart API downloader."""

    return _download_yahoo_v8_chart_prices(
        tickers=list(tickers),
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        timeout=timeout,
        max_retries=max_retries,
    )


def download_price_data(
    tickers: Iterable[str],
    start: str,
    end: str | None = None,
    auto_adjust: bool = True,
    progress: bool = False,
) -> pd.DataFrame:
    """Download adjusted close prices for a liquid ETF universe."""

    tickers = list(tickers)
    try:
        import yfinance as yf
    except ModuleNotFoundError:
        return _download_yahoo_v8_chart_prices(
            tickers=tickers,
            start=start,
            end=end,
            auto_adjust=auto_adjust,
        )

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        progress=progress,
        group_by="ticker",
        threads=True,
    )
    if raw.empty:
        raise ValueError("No price data was returned by yfinance.")

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(-1):
            prices = raw.xs("Close", axis=1, level=-1)
        elif "Adj Close" in raw.columns.get_level_values(-1):
            prices = raw.xs("Adj Close", axis=1, level=-1)
        else:
            raise ValueError("Unable to locate a Close or Adj Close field in downloaded data.")
    else:
        prices = raw.rename(columns={"Close": tickers[0]})

    prices.index = pd.to_datetime(prices.index)
    return prices.sort_index()


def download_fred_series(
    series_id: str = "DTB3",
    start: str = "2000-01-01",
    end: str | None = None,
    timeout: int = 20,
    max_retries: int = 3,
) -> pd.Series:
    """Download a daily/monthly economic series from FRED CSV endpoint with retries."""

    import requests

    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    if start:
        url += f"&cosd={start}"
    if end:
        url += f"&coed={end}"

    headers = {"User-Agent": "Mozilla/5.0"}
    last_exc: Exception | None = None
    text: str | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            text = resp.text
            break
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(0.2 * (attempt + 1))
    if text is None:
        raise RuntimeError(f"Failed to download FRED series '{series_id}' after {max_retries} attempts.") from last_exc

    frame = pd.read_csv(io.StringIO(text), index_col=0, parse_dates=True)
    if frame.empty:
        raise ValueError(f"FRED series '{series_id}' returned no observations.")

    series = pd.to_numeric(frame.iloc[:, 0], errors="coerce").rename(series_id)
    series.index = pd.to_datetime(series.index)
    series = series[~series.index.duplicated(keep="last")].sort_index()
    if start is not None:
        series = series.loc[series.index >= pd.Timestamp(start)]
    if end is not None:
        series = series.loc[series.index <= pd.Timestamp(end)]
    return series


def load_or_download_tbill_series(
    cash_data_path: str | Path,
    series_id: str = "DTB3",
    start: str = "2000-01-01",
    end: str | None = None,
    refresh: bool = False,
    timeout: int = 15,
    max_retries: int = 2,
    fallback_yahoo_ticker: str | None = "^IRX",
) -> pd.Series:
    """Load a cached T-bill series or download from FRED (with Yahoo ^IRX fallback) and persist locally."""

    cache_path = Path(cash_data_path)
    if cache_path.exists() and not refresh:
        if cache_path.suffix.lower() == ".csv":
            frame = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        else:
            frame = pd.read_parquet(cache_path)
        col = series_id if series_id in frame.columns else frame.columns[0]
        series = pd.to_numeric(frame[col], errors="coerce").rename(series_id)
        series.index = pd.to_datetime(series.index)
    else:
        try:
            series = download_fred_series(
                series_id=series_id,
                start=start,
                end=end,
                timeout=timeout,
                max_retries=max_retries,
            )
        except Exception:
            if not fallback_yahoo_ticker:
                raise
            irx_frame = _download_yahoo_v8_chart_prices(
                tickers=[fallback_yahoo_ticker],
                start=start,
                end=end,
                auto_adjust=False,
                timeout=timeout,
                max_retries=max_retries,
            )
            series = pd.to_numeric(irx_frame[fallback_yahoo_ticker], errors="coerce").rename(series_id)
            series.index = pd.to_datetime(series.index)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        out_frame = series.to_frame(name=series_id)
        if cache_path.suffix.lower() == ".csv":
            out_frame.to_csv(cache_path)
        else:
            out_frame.to_parquet(cache_path)

    series = series[~series.index.duplicated(keep="last")].sort_index()
    if start is not None:
        series = series.loc[series.index >= pd.Timestamp(start)]
    if end is not None:
        series = series.loc[series.index <= pd.Timestamp(end)]
    return series


def load_or_download_price_data(
    tickers: Iterable[str],
    start: str,
    end: str | None,
    raw_data_path: str | Path,
    auto_adjust: bool = True,
    progress: bool = False,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load a frozen price snapshot when available, otherwise download and cache it."""

    tickers = list(tickers)
    raw_path = Path(raw_data_path)

    if raw_path.exists() and not refresh:
        prices = pd.read_parquet(raw_path)
        prices.index = pd.to_datetime(prices.index)
    else:
        prices = download_price_data(
            tickers=tickers,
            start=start,
            end=end,
            auto_adjust=auto_adjust,
            progress=progress,
        )
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        prices.to_parquet(raw_path)

    missing = [ticker for ticker in tickers if ticker not in prices.columns]
    if missing:
        raise ValueError(f"Cached price snapshot is missing requested tickers: {missing}")

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end is not None else None
    filtered = prices.loc[prices.index >= start_ts, tickers]
    if end_ts is not None:
        filtered = filtered.loc[filtered.index <= end_ts]
    return filtered.sort_index()


def clean_price_panel(
    prices: pd.DataFrame,
    max_missing_frac: float = 0.05,
    forward_fill_limit: int = 3,
    preserve_pre_inception: bool = False,
) -> pd.DataFrame:
    """Apply conservative cleaning and drop assets with too much missing data."""

    cleaned = prices.copy()
    cleaned = cleaned[~cleaned.index.duplicated(keep="last")].sort_index()
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)

    if preserve_pre_inception:
        keep_assets: list[str] = []
        for col in cleaned.columns:
            first_valid = cleaned[col].first_valid_index()
            if first_valid is None:
                continue
            post_inception = cleaned.loc[first_valid:, col]
            if float(post_inception.isna().mean()) <= max_missing_frac:
                keep_assets.append(col)
        if not keep_assets:
            raise ValueError("All assets were dropped by the missingness filter.")
        cleaned = cleaned[keep_assets].copy()
        for col in keep_assets:
            first_valid = cleaned[col].first_valid_index()
            if first_valid is not None:
                cleaned.loc[first_valid:, col] = cleaned.loc[first_valid:, col].ffill(limit=forward_fill_limit)
    else:
        missingness = cleaned.isna().mean()
        keep_assets = missingness[missingness <= max_missing_frac].index.tolist()
        if not keep_assets:
            raise ValueError("All assets were dropped by the missingness filter.")
        cleaned = cleaned[keep_assets]
        cleaned = cleaned.ffill(limit=forward_fill_limit)

    cleaned = cleaned.dropna(how="all")
    cleaned = cleaned.loc[:, cleaned.notna().any()]
    return cleaned


def convert_tbill_discount_to_daily_return(
    discount_yield_pct: pd.Series,
    trading_dates: pd.DatetimeIndex | Iterable[pd.Timestamp],
    maturity_days: int = 91,
    year_basis: int = 360,
) -> pd.Series:
    """Convert annualized T-bill bank-discount yields (%) to daily total returns with a 1-day lag."""

    dates = pd.DatetimeIndex(pd.to_datetime(list(trading_dates))).sort_values()
    if dates.empty:
        return pd.Series(dtype=float, name="cash_return")

    raw = pd.to_numeric(discount_yield_pct, errors="coerce").copy()
    raw.index = pd.to_datetime(raw.index)
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()

    union_idx = raw.index.union(dates).sort_values()
    aligned = raw.reindex(union_idx).ffill().reindex(dates)
    lagged = aligned.shift(1).bfill().fillna(aligned)

    delta_days = np.empty(len(dates), dtype=float)
    delta_days[0] = 365.25 / 252.0
    if len(dates) > 1:
        diffs = (dates[1:] - dates[:-1]).days.to_numpy(dtype=float)
        delta_days[1:] = np.maximum(1.0, diffs)

    discount_rate = lagged.to_numpy(dtype=float) / 100.0
    price = 1.0 - discount_rate * (float(maturity_days) / float(year_basis))
    r_maturity = (1.0 - price) / price
    daily_returns = (1.0 + r_maturity) ** (delta_days / float(maturity_days)) - 1.0
    return pd.Series(daily_returns, index=dates, name="cash_return", dtype=float)


def compute_returns(prices: pd.DataFrame) -> DataBundle:
    """Compute simple and log returns from cleaned prices."""

    simple_returns = prices.pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="all")
    log_returns = np.log(prices).diff().replace([np.inf, -np.inf], np.nan).dropna(how="all")
    common_index = simple_returns.index.intersection(log_returns.index)
    return DataBundle(
        prices=prices.loc[common_index.min() : common_index.max()],
        simple_returns=simple_returns.loc[common_index],
        log_returns=log_returns.loc[common_index],
    )


def annualized_volatility(simple_returns: pd.DataFrame, periods_per_year: int = 252) -> pd.Series:
    return simple_returns.std().sort_values(ascending=False) * np.sqrt(periods_per_year)


def largest_absolute_moves(simple_returns: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    stacked = simple_returns.abs().stack().sort_values(ascending=False).head(top_n)
    result = stacked.reset_index()
    result.columns = ["date", "asset", "absolute_move"]
    return result


def split_adjusted_jump_flags(prices: pd.DataFrame, threshold: float = 0.25) -> pd.DataFrame:
    jumps = prices.pct_change().abs()
    flagged = jumps.where(jumps >= threshold).stack().reset_index()
    flagged.columns = ["date", "asset", "absolute_price_jump"]
    return flagged.sort_values("absolute_price_jump", ascending=False)


def build_data_quality_report(
    prices: pd.DataFrame,
    simple_returns: pd.DataFrame,
    top_n_moves: int = 10,
) -> dict[str, pd.DataFrame | pd.Series]:
    """Assemble tables used in the data-quality section of the notebook."""

    report: dict[str, pd.DataFrame | pd.Series] = {}
    report["missingness"] = prices.isna().mean().sort_values(ascending=False).rename("missing_fraction")
    report["date_coverage"] = pd.DataFrame(
        {
            "start_date": prices.apply(lambda col: col.first_valid_index()),
            "end_date": prices.apply(lambda col: col.last_valid_index()),
            "observations": prices.notna().sum(),
        }
    ).sort_index()
    report["annualized_volatility"] = annualized_volatility(simple_returns).rename("annualized_volatility")
    report["largest_absolute_moves"] = largest_absolute_moves(simple_returns, top_n=top_n_moves)
    report["jump_flags"] = split_adjusted_jump_flags(prices)
    report["correlation"] = simple_returns.corr()
    return report
