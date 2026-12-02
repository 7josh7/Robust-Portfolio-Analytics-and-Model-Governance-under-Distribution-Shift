"""Shared manifest verification, frozen market-data loading, window slicing, and CVaR helpers.

Centralizes experiment I/O utilities used across both the core 2x2 runner
(``scripts/run_frozen_2x2.py``) and the sensitivity/inference runner
(``scripts/run_phase3_sensitivity_and_inference.py``) so scripts never import
helpers from one another.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import backtest, data, strategies_2x2
from .config import BacktestConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "frozen_2007_2025" / "manifest.json"
DEFAULT_CONFIG_2016_2025 = PROJECT_ROOT / "configs" / "frozen_2x2_2016_2025.yaml"
DEFAULT_CONFIG_2007_2015 = PROJECT_ROOT / "configs" / "frozen_2x2_2007_2015.yaml"

# Canonical window cut dates from docs/research/frozen_experiment_spec.md Section 4.2
CANONICAL_2007_REBAL_START = "2007-04-09"
CANONICAL_2007_OOS_START = "2007-04-10"
BALANCED_2011_REBAL_START = "2011-05-06"
BALANCED_2011_OOS_START = "2011-05-09"


def verify_frozen_manifest(manifest_path: str | Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Verify SHA-256 checksums of all frozen dataset parquet files against manifest.json."""

    mpath = Path(manifest_path)
    if not mpath.exists():
        raise FileNotFoundError(f"Frozen dataset manifest not found: {mpath}")

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    if not files:
        raise ValueError(f"Manifest {mpath} contains no 'files' checksum entries.")

    root = mpath.resolve().parents[2]  # repo root above data/frozen_2007_2025/manifest.json
    for fname, meta in files.items():
        rel_path = meta.get("relative_path")
        target = root / rel_path if rel_path else mpath.parent / fname
        if not target.exists():
            raise FileNotFoundError(f"Frozen dataset file missing: {target}")
        expected_sha = str(meta["sha256"])
        actual_sha = data.sha256_file(target)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {target}: expected {expected_sha}, got {actual_sha}"
            )
    return manifest


def load_window_market_data(cfg: BacktestConfig, repo_root: Path = PROJECT_ROOT) -> tuple[pd.DataFrame, pd.Series]:
    """Load frozen ETF simple returns (DEFAULT_UNIVERSE) and dated T-bill daily cash returns."""

    prices_path = Path(cfg.raw_data_path)
    if not prices_path.is_absolute():
        prices_path = repo_root / prices_path
    tbill_path = Path(cfg.cash_data_path) if cfg.cash_data_path else None
    if tbill_path is None:
        raise ValueError("Frozen config must specify cash_data_path.")
    if not tbill_path.is_absolute():
        tbill_path = repo_root / tbill_path

    prices = pd.read_parquet(prices_path)
    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()
    prices = prices.loc[cfg.start_date : cfg.end_date, data.DEFAULT_UNIVERSE]
    simple_returns = data.compute_returns(prices).simple_returns

    tbill = pd.read_parquet(tbill_path)
    tbill.index = pd.to_datetime(tbill.index)
    tbill = tbill.sort_index()
    if "cash_return" not in tbill.columns:
        raise ValueError(f"Expected 'cash_return' column in {tbill_path}")
    cash_returns = pd.to_numeric(tbill["cash_return"], errors="coerce").reindex(simple_returns.index)
    if cash_returns.isna().any():
        raise ValueError("Frozen T-bill cash_return series contains NaNs on ETF trading dates.")
    return simple_returns, cash_returns.rename("cash_return")


def compute_cvar_horizon(
    returns: pd.Series,
    horizon_days: int = 21,
    alpha: float = 0.05,
    overlapping: bool = True,
) -> float:
    """Compute multi-day (default 21 trading days = 1 month) 95% Expected Shortfall (CVaR)."""

    r = pd.to_numeric(returns, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(r)
    if n < horizon_days:
        return float("nan")
    if horizon_days == 1:
        return backtest.cvar(pd.Series(r), alpha=alpha)

    wealth = np.cumprod(1.0 + r)
    if overlapping:
        prev = np.empty(n - horizon_days + 1, dtype=float)
        prev[0] = 1.0
        if n > horizon_days:
            prev[1:] = wealth[: n - horizon_days]
        horizon_ret = wealth[horizon_days - 1 :] / prev - 1.0
    else:
        n_blocks = n // horizon_days
        if n_blocks == 0:
            return float("nan")
        trimmed = r[: n_blocks * horizon_days].reshape(n_blocks, horizon_days)
        horizon_ret = np.prod(1.0 + trimmed, axis=1) - 1.0
    return backtest.cvar(pd.Series(horizon_ret), alpha=alpha)


def enrich_rebalance_results(
    rebalance_results: pd.DataFrame,
    weights_history: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Attach max_single_asset_weight, risky_weight_sum, sleeve weights, and incl-cash HHI to rebalance rows."""

    enriched = rebalance_results.copy()
    max_w_vals: list[float] = []
    risky_sum_vals: list[float] = []
    eq_vals: list[float] = []
    dur_vals: list[float] = []
    cred_vals: list[float] = []
    real_vals: list[float] = []
    fi_vals: list[float] = []
    hhi_cash_vals: list[float] = []

    for dt, row in enriched.iterrows():
        strat = str(row["strategy"])
        w_df = weights_history.get(strat)
        if w_df is None or dt not in w_df.index:
            max_w_vals.append(float("nan"))
            risky_sum_vals.append(float("nan"))
            eq_vals.append(float("nan"))
            dur_vals.append(float("nan"))
            cred_vals.append(float("nan"))
            real_vals.append(float("nan"))
            fi_vals.append(float("nan"))
            hhi_cash_vals.append(float("nan"))
            continue
        w = w_df.loc[dt]
        if isinstance(w, pd.DataFrame):
            w = w.iloc[0]
        cash_w = float(row.get("cash_weight", max(0.0, 1.0 - float(w.sum()))))
        max_w_vals.append(float(w.max()))
        risky_sum_vals.append(float(w.sum()))
        eq_vals.append(float(w.reindex(strategies_2x2.EQUITY_TICKERS).fillna(0.0).sum()))
        dur_vals.append(float(w.reindex(strategies_2x2.DURATION_TICKERS).fillna(0.0).sum()))
        cred_vals.append(float(w.reindex(strategies_2x2.CREDIT_TICKERS).fillna(0.0).sum()))
        real_vals.append(float(w.reindex(strategies_2x2.REAL_ASSETS_TICKERS).fillna(0.0).sum()))
        fi_vals.append(float(w.reindex(strategies_2x2.FIXED_INCOME_TICKERS).fillna(0.0).sum()))
        hhi_cash_vals.append(float((w ** 2).sum() + cash_w ** 2))

    enriched["max_single_asset_weight"] = max_w_vals
    enriched["risky_weight_sum"] = risky_sum_vals
    enriched["equity_weight"] = eq_vals
    enriched["duration_weight"] = dur_vals
    enriched["credit_weight"] = cred_vals
    enriched["real_assets_weight"] = real_vals
    enriched["fixed_income_weight"] = fi_vals
    enriched["concentration_incl_cash"] = hhi_cash_vals
    return enriched


def slice_window_artifacts(
    artifacts: dict[str, Any],
    rebal_start_date: str | pd.Timestamp | None,
    oos_start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Slice backtest outputs cleanly so rebalance execution dates align 1-to-1 with OOS return dates."""

    daily_net = artifacts["daily_returns"].copy()
    daily_gross = artifacts["gross_daily_returns"].copy()
    rebal = artifacts["rebalance_results"].copy()
    weights_hist = {k: v.copy() for k, v in artifacts["weights_history"].items()}
    daily_weights_hist = {k: v.copy() for k, v in artifacts["daily_weights_history"].items()}

    if oos_start_date is not None:
        oos_ts = pd.Timestamp(oos_start_date)
        daily_net = daily_net.loc[daily_net.index >= oos_ts]
        daily_gross = daily_gross.loc[daily_gross.index >= oos_ts]
        daily_weights_hist = {k: v.loc[v.index >= oos_ts] for k, v in daily_weights_hist.items()}
    if rebal_start_date is not None:
        rb_ts = pd.Timestamp(rebal_start_date)
        rebal = rebal.loc[rebal.index >= rb_ts]
        weights_hist = {k: v.loc[v.index >= rb_ts] for k, v in weights_hist.items()}
    if end_date is not None:
        end_ts = pd.Timestamp(end_date)
        daily_net = daily_net.loc[daily_net.index <= end_ts]
        daily_gross = daily_gross.loc[daily_gross.index <= end_ts]
        rebal = rebal.loc[rebal.index <= end_ts]
        weights_hist = {k: v.loc[v.index <= end_ts] for k, v in weights_hist.items()}
        daily_weights_hist = {k: v.loc[v.index <= end_ts] for k, v in daily_weights_hist.items()}

    return {
        "daily_returns": daily_net,
        "gross_daily_returns": daily_gross,
        "rebalance_results": rebal,
        "weights_history": weights_hist,
        "daily_weights_history": daily_weights_hist,
    }
