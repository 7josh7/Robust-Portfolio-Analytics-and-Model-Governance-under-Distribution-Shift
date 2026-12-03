"""B0 mandate feasibility bound on published monthly return series (issue #12).

Bounds what the Phase B futures engines could achieve before any futures data is
bought: published long/short trend and carry factor returns are combined with the
frozen ETF core, scaled to a volatility target with trailing information only, and
checked against the Sharpe ratio Jean's 10% net CAGR mandate requires in both
canonical windows. See ``docs/research/proposed_mandate_study.md`` Section 2.1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MONTHS_PER_YEAR = 12


def scale_to_target_vol(
    excess: pd.DataFrame,
    *,
    target_vol: float = 0.10,
    lookback: int = 36,
    funded: tuple[str, ...] = (),
    financing_spread: float = 0.0,
) -> pd.DataFrame:
    """Combine monthly excess-return streams at equal risk and scale to ``target_vol``.

    Exposures applied in month ``t`` use only months ``t - lookback`` to ``t - 1``.
    Rows before a full lookback is available are dropped.

    Streams named in ``funded`` are cash-funded assets (e.g. an ETF core): exposure
    above 1x NAV is borrowed at T-bill plus ``financing_spread``. Other streams are
    unfunded futures-style excess returns, already financed at the T-bill rate.
    """

    names = list(excess.columns)
    funded_mask = np.array([name in funded for name in names])
    values = excess.to_numpy(dtype=float)
    rows = []
    for t in range(lookback, len(excess)):
        window = values[t - lookback : t]
        cov = np.cov(window, rowvar=False, ddof=1).reshape(len(names), len(names))
        weights = 1.0 / np.sqrt(np.diag(cov))
        forecast_vol = float(np.sqrt(weights @ cov @ weights * MONTHS_PER_YEAR))
        exposures = weights * (target_vol / forecast_vol)
        row = {f"exposure_{name}": float(e) for name, e in zip(names, exposures)}
        borrowed = max(0.0, float(exposures[funded_mask].sum()) - 1.0)
        row["borrowed"] = borrowed
        row["excess"] = float(exposures @ values[t]) - borrowed * financing_spread / MONTHS_PER_YEAR
        rows.append(row)
    return pd.DataFrame(rows, index=excess.index[lookback:])


def window_metrics(excess: pd.Series, rf: pd.Series) -> dict[str, float]:
    """Net CAGR, volatility, Sharpe ratio and maximum drawdown of a monthly strategy.

    ``excess`` is the strategy's monthly return over T-bills; ``rf`` the T-bill return.
    Wealth starts at 1.0, so a first-month loss counts toward the drawdown.
    """

    total = excess + rf.reindex(excess.index)
    wealth = (1.0 + total).cumprod()
    peaks = np.maximum(wealth.cummax(), 1.0)
    years = len(total) / MONTHS_PER_YEAR
    monthly_std = float(excess.std(ddof=1))
    return {
        "net_cagr": float(wealth.iloc[-1] ** (1.0 / years) - 1.0),
        "ann_vol": monthly_std * np.sqrt(MONTHS_PER_YEAR),
        "sharpe": float(excess.mean()) * np.sqrt(MONTHS_PER_YEAR) / monthly_std,
        "max_drawdown": float((wealth / peaks - 1.0).min()),
    }


def apply_stop_rule(
    results: pd.DataFrame,
    *,
    required_sharpe: dict[str, float],
    drawdown_limit: float,
) -> dict[str, object]:
    """Go only if one combination meets the required Sharpe and drawdown limit in every window.

    ``results`` has one row per (combination, window) with ``sharpe`` and ``max_drawdown``
    (negative numbers). ``drawdown_limit`` is the worst allowed drawdown, e.g. -0.20.
    """

    meets = (results["sharpe"] >= results["window"].map(required_sharpe)) & (
        results["max_drawdown"] >= drawdown_limit
    )
    windows_met = results.assign(meets=meets).groupby("combination", sort=False)["meets"].agg(["all", "size"])
    complete = windows_met["size"] == len(required_sharpe)
    passing = [str(name) for name in windows_met.index[windows_met["all"] & complete]]
    return {"go": bool(passing), "passing_combinations": passing}


def load_aqr_factor(path: str | Path, *, sheet: str, column: str) -> pd.Series:
    """Read one monthly factor column from an AQR data-library workbook.

    AQR sheets start with free-text notes; the header row is the first row containing
    ``column`` and dates sit in the first column. Dates are moved to calendar month-end
    and months with no value are dropped.
    """

    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    header_rows = raw.index[(raw == column).any(axis=1)]
    if len(header_rows) == 0:
        raise ValueError(f"Column {column!r} not found on sheet {sheet!r} of {path}")
    header = header_rows[0]
    col_pos = int(np.flatnonzero(raw.loc[header].to_numpy() == column)[0])
    body = raw.loc[header + 1 :]
    dates = pd.to_datetime(body.iloc[:, 0], errors="coerce", format="mixed")
    values = pd.to_numeric(body.iloc[:, col_pos], errors="coerce")
    keep = dates.notna() & values.notna()
    index = pd.DatetimeIndex(dates[keep]) + pd.offsets.MonthEnd(0)
    return pd.Series(values[keep].to_numpy(dtype=float), index=index, name=column)
