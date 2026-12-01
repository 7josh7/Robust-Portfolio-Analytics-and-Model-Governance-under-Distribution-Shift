from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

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


def download_price_data(
    tickers: Iterable[str],
    start: str,
    end: str | None = None,
    auto_adjust: bool = True,
    progress: bool = False,
) -> pd.DataFrame:
    """Download adjusted close prices for a liquid ETF universe."""

    import yfinance as yf

    tickers = list(tickers)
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
) -> pd.DataFrame:
    """Apply conservative cleaning and drop assets with too much missing data."""

    cleaned = prices.copy()
    cleaned = cleaned[~cleaned.index.duplicated(keep="last")].sort_index()
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)

    missingness = cleaned.isna().mean()
    keep_assets = missingness[missingness <= max_missing_frac].index.tolist()
    if not keep_assets:
        raise ValueError("All assets were dropped by the missingness filter.")

    cleaned = cleaned[keep_assets]
    cleaned = cleaned.ffill(limit=forward_fill_limit)
    cleaned = cleaned.dropna(how="all")
    cleaned = cleaned.loc[:, cleaned.notna().any()]
    return cleaned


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


def discount_yield_to_daily_return(
    discount_yield_pct: pd.Series,
    maturity_days: int = 91,
    trading_days_per_year: int = 252,
) -> pd.Series:
    """Convert annualized bank-discount T-bill yield (in %) to daily simple return.

    FRED series such as ``DTB3`` and ``TB3MS`` (and CBOE ``^IRX``) quote 3-month
    Treasury bills on a bank-discount basis in percent per annum:
    ``P = 1 - (d / 100) * (maturity_days / 360)``, holding return
    ``R_hold = 1 / P - 1``, annualized effective return
    ``(1 + R_hold) ** (365 / maturity_days) - 1``, and daily trading-day
    return ``(1 + R_hold) ** (365 / (maturity_days * trading_days_per_year)) - 1``.
    """

    d = pd.to_numeric(discount_yield_pct, errors="coerce").clip(lower=0.0) / 100.0
    price = (1.0 - d * (float(maturity_days) / 360.0)).clip(lower=1e-6)
    holding_return = (1.0 / price) - 1.0
    exponent = 365.0 / (float(maturity_days) * float(trading_days_per_year))
    daily = (1.0 + holding_return) ** exponent - 1.0
    return daily.rename("cash_return")


def align_cash_returns(
    cash_returns: pd.Series,
    target_index: pd.DatetimeIndex,
    fill_value: float = 0.0,
) -> pd.Series:
    """Align a dated cash return series onto a trading calendar via forward-fill."""

    series = cash_returns.copy()
    series.index = pd.to_datetime(series.index)
    series = series[~series.index.duplicated(keep="last")].sort_index()
    combined_index = series.index.union(pd.DatetimeIndex(target_index)).sort_values()
    aligned = series.reindex(combined_index).ffill().reindex(target_index)
    if fill_value is not None:
        aligned = aligned.fillna(fill_value)
    return aligned.rename("cash_return")


def load_or_download_cash_returns(
    start: str,
    end: str | None,
    raw_data_path: str | Path = "data/cash_returns.parquet",
    source: str = "fred_dtb3",
    refresh: bool = False,
) -> pd.Series:
    """Load a cached dated cash return series or download and convert it.

    Supported ``source`` values:
    - ``"fred_dtb3"``: FRED daily 3-month T-bill bank-discount yield (``DTB3``).
    - ``"fred_tb3ms"``: FRED monthly 3-month T-bill bank-discount yield (``TB3MS``).
    - ``"yfinance_irx"``: Yahoo Finance 13-week T-bill discount yield (``^IRX``).
    - ``"yfinance_bil"`` / ``"yfinance_shv"``: Total-return ETF proxy (``BIL`` / ``SHV``).
    """

    raw_path = Path(raw_data_path)
    if raw_path.exists() and not refresh:
        frame = pd.read_parquet(raw_path)
        frame.index = pd.to_datetime(frame.index)
        col = "cash_return" if "cash_return" in frame.columns else frame.columns[0]
        series = frame[col].sort_index()
    else:
        normalized = source.lower()
        if normalized in {"fred_dtb3", "fred_tb3ms"}:
            series_id = "DTB3" if normalized == "fred_dtb3" else "TB3MS"
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
            df = pd.read_csv(url)
            date_col = df.columns[0]
            val_col = df.columns[1]
            df[date_col] = pd.to_datetime(df[date_col])
            raw_series = pd.Series(df[val_col].values, index=df[date_col], name=series_id)
            series = discount_yield_to_daily_return(raw_series).dropna()
        elif normalized == "yfinance_irx":
            prices = download_price_data(["^IRX"], start=start, end=end, auto_adjust=False, progress=False)
            series = discount_yield_to_daily_return(prices.iloc[:, 0]).dropna()
        elif normalized in {"yfinance_bil", "yfinance_shv"}:
            ticker = "BIL" if normalized == "yfinance_bil" else "SHV"
            prices = download_price_data([ticker], start=start, end=end, auto_adjust=True, progress=False)
            series = prices.iloc[:, 0].pct_change().dropna().rename("cash_return")
        else:
            raise ValueError(f"Unsupported cash return source: {source}")

        raw_path.parent.mkdir(parents=True, exist_ok=True)
        series.to_frame("cash_return").to_parquet(raw_path)

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end is not None else None
    filtered = series.loc[series.index >= start_ts]
    if end_ts is not None:
        filtered = filtered.loc[filtered.index <= end_ts]
    return filtered.sort_index().rename("cash_return")
