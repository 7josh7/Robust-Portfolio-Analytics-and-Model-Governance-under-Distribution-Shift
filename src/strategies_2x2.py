"""Frozen 2x2 ETF trend-filtered & robust allocation strategies and external benchmarks.

Implements the pre-registered Phase 3 specification in
``docs/research/frozen_experiment_spec.md`` with clean parameterization so
Phase 3 sensitivity perturbations (lookback, skip-month, reference risk budget,
DRMV target scale) can reuse the exact same module without duplicating logic.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import baselines, selection
from .backtest import StrategyFunction
from .features import herfindahl_index

CORE_2X2_STRATEGIES: tuple[str, ...] = (
    "always_eligible_capped_iv",
    "always_eligible_drmv",
    "trend_12m_capped_iv",
    "trend_12m_drmv",
)

EXTERNAL_BENCHMARKS: tuple[str, ...] = (
    "cash_tbill",
    "equal_weight",
    "shrinkage_min_var",
    "static_60_40",
)

ALL_STRATEGIES: tuple[str, ...] = CORE_2X2_STRATEGIES + EXTERNAL_BENCHMARKS

STRATEGY_CATEGORIES: dict[str, str] = {
    **{name: "core_2x2" for name in CORE_2X2_STRATEGIES},
    **{name: "benchmark" for name in EXTERNAL_BENCHMARKS},
}

# Disjoint asset-class sleeves partitioning DEFAULT_UNIVERSE (5 + 2 + 2 + 3 = 12)
EQUITY_TICKERS: tuple[str, ...] = ("SPY", "QQQ", "IWM", "EFA", "EEM")
DURATION_TICKERS: tuple[str, ...] = ("TLT", "IEF")
CREDIT_TICKERS: tuple[str, ...] = ("LQD", "HYG")
REAL_ASSETS_TICKERS: tuple[str, ...] = ("GLD", "DBC", "VNQ")
# Fixed-income sleeve per frozen_experiment_spec.md Section 5.1 (UST + IG credit)
FIXED_INCOME_TICKERS: tuple[str, ...] = ("TLT", "IEF", "LQD")


def project_capped_simplex(
    weights: pd.Series,
    upper_bound: float = 0.25,
    target_sum: float = 1.0,
) -> pd.Series:
    """Project non-negative weights onto {0 <= w_i <= upper_bound, sum(w) == eff_sum}.

    Eliminates ~1e-5 solver numerical overshoot (e.g. SCS/ECOS returning 0.25002)
    while preserving optimal relative weights and enforcing the total-portfolio cap.
    """

    columns = weights.index
    n = len(columns)
    if n == 0:
        return pd.Series(dtype=float, name="weight")

    cap = float(upper_bound)
    eff_sum = float(min(max(float(target_sum), 0.0), max(cap, 0.0) * n))
    if eff_sum <= 1e-15 or cap <= 0.0:
        return pd.Series(0.0, index=columns, name="weight", dtype=float)

    w = pd.to_numeric(weights, errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    total = float(w.sum())
    if total <= 1e-15:
        return pd.Series(eff_sum / n, index=columns, name="weight", dtype=float)

    if w.max() <= cap + 1e-12 and abs(total - eff_sum) <= 1e-12:
        return pd.Series(np.clip(w, 0.0, cap), index=columns, name="weight", dtype=float)

    # Exact Euclidean/water-filling redistribution onto the capped simplex
    out = np.zeros(n, dtype=float)
    active = np.ones(n, dtype=bool)
    remaining = eff_sum

    # Scale raw weights to match target_sum before iterative capping
    scaled = w * (eff_sum / total)
    for _ in range(n + 2):
        if not active.any() or remaining <= 1e-15:
            break
        active_vals = scaled[active]
        val_sum = float(active_vals.sum())
        if val_sum <= 1e-15:
            provisional = np.full(int(active.sum()), remaining / float(active.sum()), dtype=float)
        else:
            provisional = remaining * (active_vals / val_sum)
        over = provisional > cap + 1e-15
        if not over.any():
            out[active] = np.clip(provisional, 0.0, cap)
            break
        active_indices = np.where(active)[0]
        capped_indices = active_indices[over]
        out[capped_indices] = cap
        active[capped_indices] = False
        remaining = max(0.0, eff_sum - float(out[~active].sum()))

    return pd.Series(out, index=columns, name="weight", dtype=float)


def compute_trailing_trend_returns(
    train_returns: pd.DataFrame,
    val_returns: pd.DataFrame,
    lookback_days: int = 252,
    skip_days: int = 0,
) -> pd.Series:
    """Compute exact compounded trailing total return ending at signal close t - skip_days."""

    if lookback_days < 1:
        raise ValueError("lookback_days must be >= 1.")
    if skip_days < 0:
        raise ValueError("skip_days must be >= 0.")

    cols = list(train_returns.columns)
    val_aligned = val_returns.reindex(columns=cols)
    if lookback_days + skip_days <= len(val_aligned):
        history = val_aligned
    else:
        history = pd.concat([train_returns[cols], val_aligned], axis=0)

    end_idx = len(history) - skip_days
    if end_idx <= 0:
        return pd.Series(np.nan, index=cols, name="trend_return", dtype=float)

    start_idx = max(0, end_idx - lookback_days)
    window = history.iloc[start_idx:end_idx]
    if window.empty:
        return pd.Series(np.nan, index=cols, name="trend_return", dtype=float)

    compounded = (1.0 + window).prod(axis=0, skipna=False) - 1.0
    return compounded.rename("trend_return").astype(float)


def compute_trend_eligibility_and_budget(
    train_returns: pd.DataFrame,
    val_returns: pd.DataFrame,
    upper_bound: float = 0.25,
    trend_lookback_days: int = 252,
    trend_skip_days: int = 0,
    budget_reference: str = "equal_weight",
) -> dict[str, Any]:
    """Evaluate 12m long-only ETF trend eligibility E_t and common risky budget bar_B_t."""

    cols = list(train_returns.columns)
    active_count = len(cols)
    if active_count == 0:
        raise ValueError("Cannot compute trend eligibility on an empty universe.")

    trend_returns = compute_trailing_trend_returns(
        train_returns=train_returns,
        val_returns=val_returns,
        lookback_days=trend_lookback_days,
        skip_days=trend_skip_days,
    )
    eligible_assets = [
        col for col in cols if pd.notna(trend_returns.loc[col]) and float(trend_returns.loc[col]) > 0.0
    ]
    eligible_count = len(eligible_assets)

    ref_mode = str(budget_reference).lower()
    if ref_mode == "equal_weight":
        ref_weights = baselines.equal_weight(train_returns.columns)
    elif ref_mode == "capped_iv":
        ref_weights = baselines.capped_inverse_volatility_weight(
            train_returns,
            upper_bound=upper_bound,
            total_budget=1.0,
        )
    else:
        raise ValueError(f"Unknown budget_reference '{budget_reference}'. Expected 'equal_weight' or 'capped_iv'.")

    gross_budget = float(ref_weights.loc[eligible_assets].sum()) if eligible_count > 0 else 0.0
    effective_budget = float(np.clip(min(gross_budget, float(upper_bound) * eligible_count), 0.0, 1.0))
    cash_weight = float(max(0.0, 1.0 - effective_budget))

    return {
        "trend_returns": trend_returns,
        "eligible_assets": eligible_assets,
        "eligible_count": eligible_count,
        "active_count": active_count,
        "gross_budget": gross_budget,
        "effective_budget": effective_budget,
        "cash_weight": cash_weight,
        "reference_weights": ref_weights,
    }


def _resolve_upper_bound(config: dict[str, Any], override: float | None = None) -> float:
    if override is not None:
        return float(override)
    bounds = config.get("bounds", (0.0, 0.25))
    return float(tuple(bounds)[1])


def _rescale_previous_weights_for_subset(
    previous_weights: pd.Series | None,
    subset_cols: list[str],
) -> pd.Series | None:
    if previous_weights is None:
        return None
    sub = previous_weights.reindex(subset_cols).fillna(0.0).clip(lower=0.0)
    total = float(sub.sum())
    if total <= 1e-12:
        return None
    return (sub / total).rename("weight")


def _call_drmv_on_simplex(
    train_sub: pd.DataFrame,
    val_sub: pd.DataFrame,
    previous_weights_sub: pd.Series | None,
    config: dict[str, Any],
    simplex_upper_bound: float,
    drmv_target_scale_override: float | None = None,
) -> dict[str, Any]:
    target_scale = (
        float(drmv_target_scale_override)
        if drmv_target_scale_override is not None
        else float(config["drmv_target_scale"])
    )
    return selection.tune_drmv_regularized_min_variance(
        train_returns=train_sub,
        val_returns=val_sub,
        delta_grid=config["drmv_delta_grid"],
        alpha_bar_scale_grid=config["drmv_alpha_bar_scale_grid"],
        covariance_methods=config["drmv_covariance_methods"],
        bounds=(0.0, float(simplex_upper_bound)),
        previous_weights=previous_weights_sub,
        turnover_penalty=float(config["turnover_penalty"]),
        p_norm=config["drmv_p_norm"],
        target_method=config["drmv_target_method"],
        target_scale=target_scale,
        target_quantile=float(config["target_return_quantile"]),
        fixed_target_return=float(config["fixed_target_return"]),
        alpha_bar_rule=config["drmv_alpha_bar_rule"],
        selection_turnover_penalty_weight=float(config["selection_turnover_penalty_weight"]),
        selection_risk_gap_penalty_weight=float(config["selection_risk_gap_penalty_weight"]),
        selection_constraint_penalty_weight=float(config["selection_constraint_penalty_weight"]),
        selection_fallback_penalty_weight=float(config["selection_fallback_penalty_weight"]),
        selection_sensitivity_penalty_weight=float(config["selection_sensitivity_penalty_weight"]),
        selection_corruption_penalty_weight=float(config["selection_corruption_penalty_weight"]),
        selection_stress_penalty_weight=float(config["selection_stress_penalty_weight"]),
        selection_concentration_penalty_weight=float(config["selection_concentration_penalty_weight"]),
        selection_drawdown_penalty_weight=float(config["selection_drawdown_penalty_weight"]),
        mean_perturbation_scale=float(config["selection_mean_perturbation_scale"]),
        covariance_perturbation_scale=float(config["selection_covariance_perturbation_scale"]),
        corruption_noise_scale=float(config["selection_corruption_noise_scale"]),
        stress_quantile=float(config["selection_stress_quantile"]),
        selection_sensitivity_top_k=int(config["selection_sensitivity_top_k"]),
        metric=str(config["robust_validation_metric"]),
        calibration_mode=str(config["drmv_calibration_mode"]),
        objective_mode=str(config["drmv_objective_mode"]),
        rebalance_date=config.get("rebalance_date"),
    )


def always_eligible_capped_iv_strategy(
    train_returns: pd.DataFrame,
    val_returns: pd.DataFrame,
    previous_weights: pd.Series | None,
    config: dict[str, Any],
    upper_bound: float | None = None,
) -> dict[str, Any]:
    cap = _resolve_upper_bound(config, override=upper_bound)
    result = baselines.fit_capped_inverse_volatility(
        train_returns,
        upper_bound=cap,
        total_budget=1.0,
    )
    eff_budget = min(1.0, cap * len(train_returns.columns))
    result["weights"] = project_capped_simplex(result["weights"], upper_bound=cap, target_sum=eff_budget)
    result["eligible_count"] = len(train_returns.columns)
    result["effective_budget"] = eff_budget
    return result


def always_eligible_drmv_strategy(
    train_returns: pd.DataFrame,
    val_returns: pd.DataFrame,
    previous_weights: pd.Series | None,
    config: dict[str, Any],
    upper_bound: float | None = None,
    drmv_target_scale: float | None = None,
) -> dict[str, Any]:
    cap = _resolve_upper_bound(config, override=upper_bound)
    n_active = len(train_returns.columns)
    eff_budget = min(1.0, cap * n_active)
    simplex_cap = min(1.0, cap / eff_budget) if eff_budget > 1e-12 else 0.0

    if n_active == 0 or eff_budget <= 1e-12:
        w = pd.Series(0.0, index=train_returns.columns, name="weight", dtype=float)
        return {
            "weights": w,
            "status": "all_cash",
            "objective_value": np.nan,
            "forecast_vol": 0.0,
            "expected_return": 0.0,
            "eligible_count": 0,
            "effective_budget": 0.0,
        }

    if n_active == 1:
        w = pd.Series(eff_budget, index=train_returns.columns, name="weight", dtype=float)
        return {
            "weights": w,
            "status": "single_asset",
            "objective_value": np.nan,
            "forecast_vol": float((train_returns @ w).std() * np.sqrt(252)),
            "expected_return": float(train_returns.mean() @ w),
            "eligible_count": 1,
            "effective_budget": eff_budget,
        }

    prev_sub = _rescale_previous_weights_for_subset(previous_weights, list(train_returns.columns))
    result = _call_drmv_on_simplex(
        train_sub=train_returns,
        val_sub=val_returns,
        previous_weights_sub=prev_sub,
        config=config,
        simplex_upper_bound=simplex_cap,
        drmv_target_scale_override=drmv_target_scale,
    )
    scaled_w = project_capped_simplex(result["weights"] * eff_budget, upper_bound=cap, target_sum=eff_budget)
    result["weights"] = scaled_w
    if pd.notna(result.get("forecast_vol", np.nan)):
        result["forecast_vol"] = float(result["forecast_vol"]) * eff_budget
    if pd.notna(result.get("expected_return", np.nan)):
        result["expected_return"] = float(result["expected_return"]) * eff_budget
    result["concentration"] = herfindahl_index(scaled_w)
    result["eligible_count"] = n_active
    result["effective_budget"] = eff_budget
    return result


def trend_12m_capped_iv_strategy(
    train_returns: pd.DataFrame,
    val_returns: pd.DataFrame,
    previous_weights: pd.Series | None,
    config: dict[str, Any],
    upper_bound: float | None = None,
    trend_lookback_days: int = 252,
    trend_skip_days: int = 0,
    budget_reference: str = "equal_weight",
) -> dict[str, Any]:
    cap = _resolve_upper_bound(config, override=upper_bound)
    all_cols = train_returns.columns
    info = compute_trend_eligibility_and_budget(
        train_returns=train_returns,
        val_returns=val_returns,
        upper_bound=cap,
        trend_lookback_days=trend_lookback_days,
        trend_skip_days=trend_skip_days,
        budget_reference=budget_reference,
    )
    eligible = info["eligible_assets"]
    k = info["eligible_count"]
    eff_budget = info["effective_budget"]

    if k == 0 or eff_budget <= 1e-12:
        w = pd.Series(0.0, index=all_cols, name="weight", dtype=float)
        return {
            "weights": w,
            "status": "trend_all_cash",
            "objective_value": np.nan,
            "forecast_vol": 0.0,
            "expected_return": 0.0,
            "eligible_count": 0,
            "effective_budget": 0.0,
        }

    if k == 1:
        w = pd.Series(0.0, index=all_cols, name="weight", dtype=float)
        w.loc[eligible[0]] = eff_budget
        return {
            "weights": w,
            "status": "trend_single_asset",
            "objective_value": np.nan,
            "forecast_vol": float((train_returns @ w).std() * np.sqrt(252)),
            "expected_return": float(train_returns.mean() @ w),
            "eligible_count": 1,
            "effective_budget": eff_budget,
        }

    simplex_cap = min(1.0, cap / eff_budget)
    sub_res = baselines.fit_capped_inverse_volatility(
        train_returns[eligible],
        upper_bound=simplex_cap,
        total_budget=1.0,
    )
    scaled_sub = project_capped_simplex(sub_res["weights"] * eff_budget, upper_bound=cap, target_sum=eff_budget)
    w = scaled_sub.reindex(all_cols).fillna(0.0).rename("weight")
    return {
        "weights": w,
        "status": "closed_form",
        "objective_value": np.nan,
        "forecast_vol": float((train_returns @ w).std() * np.sqrt(252)),
        "expected_return": float(train_returns.mean() @ w),
        "eligible_count": k,
        "effective_budget": eff_budget,
    }


def trend_12m_drmv_strategy(
    train_returns: pd.DataFrame,
    val_returns: pd.DataFrame,
    previous_weights: pd.Series | None,
    config: dict[str, Any],
    upper_bound: float | None = None,
    trend_lookback_days: int = 252,
    trend_skip_days: int = 0,
    budget_reference: str = "equal_weight",
    drmv_target_scale: float | None = None,
) -> dict[str, Any]:
    cap = _resolve_upper_bound(config, override=upper_bound)
    all_cols = train_returns.columns
    info = compute_trend_eligibility_and_budget(
        train_returns=train_returns,
        val_returns=val_returns,
        upper_bound=cap,
        trend_lookback_days=trend_lookback_days,
        trend_skip_days=trend_skip_days,
        budget_reference=budget_reference,
    )
    eligible = info["eligible_assets"]
    k = info["eligible_count"]
    eff_budget = info["effective_budget"]

    if k == 0 or eff_budget <= 1e-12:
        w = pd.Series(0.0, index=all_cols, name="weight", dtype=float)
        return {
            "weights": w,
            "status": "trend_all_cash",
            "objective_value": np.nan,
            "forecast_vol": 0.0,
            "expected_return": 0.0,
            "eligible_count": 0,
            "effective_budget": 0.0,
        }

    if k == 1:
        w = pd.Series(0.0, index=all_cols, name="weight", dtype=float)
        w.loc[eligible[0]] = eff_budget
        return {
            "weights": w,
            "status": "trend_single_asset",
            "objective_value": np.nan,
            "forecast_vol": float((train_returns @ w).std() * np.sqrt(252)),
            "expected_return": float(train_returns.mean() @ w),
            "eligible_count": 1,
            "effective_budget": eff_budget,
        }

    simplex_cap = min(1.0, cap / eff_budget)
    prev_sub = _rescale_previous_weights_for_subset(previous_weights, eligible)
    result = _call_drmv_on_simplex(
        train_sub=train_returns[eligible],
        val_sub=val_returns[eligible],
        previous_weights_sub=prev_sub,
        config=config,
        simplex_upper_bound=simplex_cap,
        drmv_target_scale_override=drmv_target_scale,
    )
    scaled_sub = project_capped_simplex(result["weights"] * eff_budget, upper_bound=cap, target_sum=eff_budget)
    w = scaled_sub.reindex(all_cols).fillna(0.0).rename("weight")
    result["weights"] = w
    if pd.notna(result.get("forecast_vol", np.nan)):
        result["forecast_vol"] = float(result["forecast_vol"]) * eff_budget
    if pd.notna(result.get("expected_return", np.nan)):
        result["expected_return"] = float(result["expected_return"]) * eff_budget
    result["concentration"] = herfindahl_index(w)
    result["eligible_count"] = k
    result["effective_budget"] = eff_budget
    return result


def cash_tbill_strategy(
    train_returns: pd.DataFrame,
    val_returns: pd.DataFrame,
    previous_weights: pd.Series | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    w = pd.Series(0.0, index=train_returns.columns, name="weight", dtype=float)
    return {
        "weights": w,
        "status": "cash_only",
        "objective_value": np.nan,
        "forecast_vol": 0.0,
        "expected_return": 0.0,
    }


def equal_weight_strategy(
    train_returns: pd.DataFrame,
    val_returns: pd.DataFrame,
    previous_weights: pd.Series | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    return baselines.fit_equal_weight(train_returns)


def shrinkage_min_var_strategy(
    train_returns: pd.DataFrame,
    val_returns: pd.DataFrame,
    previous_weights: pd.Series | None,
    config: dict[str, Any],
    upper_bound: float | None = None,
) -> dict[str, Any]:
    cap = _resolve_upper_bound(config, override=upper_bound)
    eff_budget = min(1.0, cap * len(train_returns.columns))
    simplex_cap = min(1.0, cap / eff_budget) if eff_budget > 1e-12 else 0.0
    result = baselines.fit_shrinkage_min_variance(
        train_returns=train_returns,
        target_return=None,
        bounds=(0.0, simplex_cap),
        previous_weights=_rescale_previous_weights_for_subset(previous_weights, list(train_returns.columns)),
        turnover_penalty=float(config.get("turnover_penalty", 0.0)),
    )
    result["weights"] = project_capped_simplex(
        result["weights"] * eff_budget,
        upper_bound=cap,
        target_sum=eff_budget,
    )
    return result


def static_60_40_strategy(
    train_returns: pd.DataFrame,
    val_returns: pd.DataFrame,
    previous_weights: pd.Series | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    cols = train_returns.columns
    if "SPY" not in cols or "IEF" not in cols:
        raise ValueError("static_60_40 benchmark requires both 'SPY' and 'IEF' in the active universe.")
    w = pd.Series(0.0, index=cols, name="weight", dtype=float)
    w.loc["SPY"] = 0.60
    w.loc["IEF"] = 0.40
    return {
        "weights": w,
        "status": "static",
        "objective_value": np.nan,
        "forecast_vol": float((train_returns @ w).std() * np.sqrt(252)),
        "expected_return": float(train_returns.mean() @ w),
    }


def build_2x2_strategies(
    include_benchmarks: bool = True,
    trend_lookback_days: int = 252,
    trend_skip_days: int = 0,
    budget_reference: str = "equal_weight",
    drmv_target_scale: float | None = None,
    upper_bound: float | None = None,
) -> dict[str, StrategyFunction]:
    """Build the canonical 2x2 strategy dict (optionally with external benchmarks).

    Configurable arguments allow Ticket #7 sensitivity grids to perturb lookback,
    skip-month, risk-budget reference, DRMV target scale, or caps cleanly.
    """

    strategies: dict[str, StrategyFunction] = {
        "always_eligible_capped_iv": lambda tr, vr, pw, cfg: always_eligible_capped_iv_strategy(
            tr, vr, pw, cfg, upper_bound=upper_bound
        ),
        "always_eligible_drmv": lambda tr, vr, pw, cfg: always_eligible_drmv_strategy(
            tr, vr, pw, cfg, upper_bound=upper_bound, drmv_target_scale=drmv_target_scale
        ),
        "trend_12m_capped_iv": lambda tr, vr, pw, cfg: trend_12m_capped_iv_strategy(
            tr,
            vr,
            pw,
            cfg,
            upper_bound=upper_bound,
            trend_lookback_days=trend_lookback_days,
            trend_skip_days=trend_skip_days,
            budget_reference=budget_reference,
        ),
        "trend_12m_drmv": lambda tr, vr, pw, cfg: trend_12m_drmv_strategy(
            tr,
            vr,
            pw,
            cfg,
            upper_bound=upper_bound,
            trend_lookback_days=trend_lookback_days,
            trend_skip_days=trend_skip_days,
            budget_reference=budget_reference,
            drmv_target_scale=drmv_target_scale,
        ),
    }
    if include_benchmarks:
        strategies.update(
            {
                "cash_tbill": cash_tbill_strategy,
                "equal_weight": equal_weight_strategy,
                "shrinkage_min_var": lambda tr, vr, pw, cfg: shrinkage_min_var_strategy(
                    tr, vr, pw, cfg, upper_bound=upper_bound
                ),
                "static_60_40": static_60_40_strategy,
            }
        )
    return strategies
