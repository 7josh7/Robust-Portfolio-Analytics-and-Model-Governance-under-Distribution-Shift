from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import baselines, selection


def _combined_history(train_returns: pd.DataFrame, val_returns: pd.DataFrame) -> pd.DataFrame:
    parts = [df for df in (train_returns, val_returns) if df is not None and not df.empty]
    if not parts:
        return val_returns
    if len(parts) == 1:
        return parts[0]
    return pd.concat(parts, axis=0)


def compute_trend_eligibility(
    returns_history: pd.DataFrame,
    lookback_days: int = 252,
    skip_days: int = 0,
    threshold: float = 0.0,
) -> pd.Series:
    """Return boolean eligibility per asset based on trailing total return > threshold."""

    if lookback_days <= 0:
        raise ValueError("lookback_days must be positive.")
    end_idx = len(returns_history) - max(int(skip_days), 0)
    start_idx = max(0, end_idx - int(lookback_days))
    window = returns_history.iloc[start_idx:end_idx]
    if window.empty:
        return pd.Series(False, index=returns_history.columns, dtype=bool)
    trailing_return = (1.0 + window.fillna(0.0)).prod(axis=0) - 1.0
    return (trailing_return > float(threshold)).astype(bool)


def _reference_capped_inverse_vol(
    history: pd.DataFrame,
    bounds: tuple[float, float],
    vol_lookback_days: int = 252,
) -> pd.Series:
    vol_slice = history.tail(int(vol_lookback_days)) if len(history) > vol_lookback_days else history
    return baselines.capped_inverse_volatility_weight(
        vol_slice,
        lower_bound=float(bounds[0]),
        upper_bound=float(bounds[1]),
    )


def always_eligible_inverse_vol_strategy(
    train_returns: pd.DataFrame,
    val_returns: pd.DataFrame,
    previous_weights: pd.Series | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Always-eligible capped inverse-volatility strategy."""

    history = _combined_history(train_returns, val_returns)
    bounds = tuple(config.get("bounds", (0.0, 0.25)))
    vol_lookback = int(config.get("vol_lookback_days", 252))
    vol_slice = history.tail(vol_lookback) if len(history) > vol_lookback else history
    return baselines.fit_capped_inverse_volatility(vol_slice, bounds=bounds)


def always_eligible_drmv_regularized_strategy(
    train_returns: pd.DataFrame,
    val_returns: pd.DataFrame,
    previous_weights: pd.Series | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Always-eligible DRMV regularized min-variance strategy."""

    return selection.tune_drmv_regularized_min_variance(
        train_returns=train_returns,
        val_returns=val_returns,
        delta_grid=config["drmv_delta_grid"],
        alpha_bar_scale_grid=config["drmv_alpha_bar_scale_grid"],
        covariance_methods=config["drmv_covariance_methods"],
        bounds=tuple(config["bounds"]),
        previous_weights=previous_weights,
        turnover_penalty=config["turnover_penalty"],
        p_norm=config["drmv_p_norm"],
        target_method=config["drmv_target_method"],
        target_scale=config["drmv_target_scale"],
        target_quantile=config["target_return_quantile"],
        fixed_target_return=config["fixed_target_return"],
        alpha_bar_rule=config["drmv_alpha_bar_rule"],
        selection_turnover_penalty_weight=config["selection_turnover_penalty_weight"],
        selection_risk_gap_penalty_weight=config["selection_risk_gap_penalty_weight"],
        selection_constraint_penalty_weight=config["selection_constraint_penalty_weight"],
        selection_fallback_penalty_weight=config["selection_fallback_penalty_weight"],
        selection_sensitivity_penalty_weight=config["selection_sensitivity_penalty_weight"],
        selection_corruption_penalty_weight=config["selection_corruption_penalty_weight"],
        selection_stress_penalty_weight=config["selection_stress_penalty_weight"],
        selection_concentration_penalty_weight=config["selection_concentration_penalty_weight"],
        selection_drawdown_penalty_weight=config["selection_drawdown_penalty_weight"],
        mean_perturbation_scale=config["selection_mean_perturbation_scale"],
        covariance_perturbation_scale=config["selection_covariance_perturbation_scale"],
        corruption_noise_scale=config["selection_corruption_noise_scale"],
        stress_quantile=config["selection_stress_quantile"],
        selection_sensitivity_top_k=config["selection_sensitivity_top_k"],
        metric=config["robust_validation_metric"],
        calibration_mode=config["drmv_calibration_mode"],
        objective_mode=config["drmv_objective_mode"],
        rebalance_date=config.get("rebalance_date"),
        target_budget=1.0,
    )


def trend_12m_inverse_vol_strategy(
    train_returns: pd.DataFrame,
    val_returns: pd.DataFrame,
    previous_weights: pd.Series | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    """12-month trend-filtered capped inverse-volatility; ineligible budget sits in cash."""

    history = _combined_history(train_returns, val_returns)
    bounds = tuple(config.get("bounds", (0.0, 0.25)))
    lookback = int(config.get("trend_lookback_days", 252))
    skip_days = int(config.get("trend_skip_days", 0))
    threshold = float(config.get("trend_threshold", 0.0))
    vol_lookback = int(config.get("vol_lookback_days", 252))

    eligible = compute_trend_eligibility(history, lookback_days=lookback, skip_days=skip_days, threshold=threshold)
    w_ref = _reference_capped_inverse_vol(history, bounds=bounds, vol_lookback_days=vol_lookback)
    weights = w_ref.where(eligible, 0.0).rename("weight")
    vol_slice = history.tail(vol_lookback) if len(history) > vol_lookback else history
    return {
        "weights": weights,
        "status": "closed_form_trend",
        "objective_value": np.nan,
        "forecast_vol": float((vol_slice @ weights).std() * np.sqrt(252)),
        "expected_return": float(vol_slice.mean() @ weights),
    }


def trend_12m_drmv_regularized_strategy(
    train_returns: pd.DataFrame,
    val_returns: pd.DataFrame,
    previous_weights: pd.Series | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    """12-month trend-filtered DRMV with total-portfolio 25% cap and cash residual."""

    history = _combined_history(train_returns, val_returns)
    bounds = tuple(config.get("bounds", (0.0, 0.25)))
    upper_bound = float(bounds[1])
    lookback = int(config.get("trend_lookback_days", 252))
    skip_days = int(config.get("trend_skip_days", 0))
    threshold = float(config.get("trend_threshold", 0.0))
    vol_lookback = int(config.get("vol_lookback_days", 252))

    eligible = compute_trend_eligibility(history, lookback_days=lookback, skip_days=skip_days, threshold=threshold)
    w_ref = _reference_capped_inverse_vol(history, bounds=bounds, vol_lookback_days=vol_lookback)
    eligible_assets = eligible[eligible].index

    if len(eligible_assets) == 0:
        zero_weights = pd.Series(0.0, index=history.columns, name="weight")
        return {
            "weights": zero_weights,
            "status": "all_cash_trend",
            "objective_value": 0.0,
            "forecast_vol": 0.0,
            "expected_return": 0.0,
        }

    budget_ref = float(w_ref.loc[eligible_assets].sum())
    effective_budget = min(budget_ref, upper_bound * len(eligible_assets))
    if effective_budget <= 1e-8:
        zero_weights = pd.Series(0.0, index=history.columns, name="weight")
        return {
            "weights": zero_weights,
            "status": "all_cash_trend",
            "objective_value": 0.0,
            "forecast_vol": 0.0,
            "expected_return": 0.0,
        }

    if len(eligible_assets) == 1:
        single_asset = eligible_assets[0]
        weights = pd.Series(0.0, index=history.columns, name="weight")
        weights.loc[single_asset] = effective_budget
        vol_slice = history.tail(vol_lookback) if len(history) > vol_lookback else history
        return {
            "weights": weights,
            "status": "single_asset_trend_cap",
            "objective_value": np.nan,
            "forecast_vol": float((vol_slice @ weights).std() * np.sqrt(252)),
            "expected_return": float(vol_slice.mean() @ weights),
        }

    prev_sub = previous_weights.reindex(eligible_assets).fillna(0.0) if previous_weights is not None else None
    sub_result = selection.tune_drmv_regularized_min_variance(
        train_returns=train_returns[eligible_assets],
        val_returns=val_returns[eligible_assets],
        delta_grid=config["drmv_delta_grid"],
        alpha_bar_scale_grid=config["drmv_alpha_bar_scale_grid"],
        covariance_methods=config["drmv_covariance_methods"],
        bounds=bounds,
        previous_weights=prev_sub,
        turnover_penalty=config["turnover_penalty"],
        p_norm=config["drmv_p_norm"],
        target_method=config["drmv_target_method"],
        target_scale=config["drmv_target_scale"],
        target_quantile=config["target_return_quantile"],
        fixed_target_return=config["fixed_target_return"],
        alpha_bar_rule=config["drmv_alpha_bar_rule"],
        selection_turnover_penalty_weight=config["selection_turnover_penalty_weight"],
        selection_risk_gap_penalty_weight=config["selection_risk_gap_penalty_weight"],
        selection_constraint_penalty_weight=config["selection_constraint_penalty_weight"],
        selection_fallback_penalty_weight=config["selection_fallback_penalty_weight"],
        selection_sensitivity_penalty_weight=config["selection_sensitivity_penalty_weight"],
        selection_corruption_penalty_weight=config["selection_corruption_penalty_weight"],
        selection_stress_penalty_weight=config["selection_stress_penalty_weight"],
        selection_concentration_penalty_weight=config["selection_concentration_penalty_weight"],
        selection_drawdown_penalty_weight=config["selection_drawdown_penalty_weight"],
        mean_perturbation_scale=config["selection_mean_perturbation_scale"],
        covariance_perturbation_scale=config["selection_covariance_perturbation_scale"],
        corruption_noise_scale=config["selection_corruption_noise_scale"],
        stress_quantile=config["selection_stress_quantile"],
        selection_sensitivity_top_k=min(int(config["selection_sensitivity_top_k"]), len(eligible_assets)),
        metric=config["robust_validation_metric"],
        calibration_mode=config["drmv_calibration_mode"],
        objective_mode=config["drmv_objective_mode"],
        rebalance_date=config.get("rebalance_date"),
        target_budget=effective_budget,
    )
    full_weights = sub_result["weights"].reindex(history.columns).fillna(0.0).rename("weight")
    sub_result["weights"] = full_weights
    return sub_result


def cash_tbill_only_strategy(
    train_returns: pd.DataFrame,
    val_returns: pd.DataFrame,
    previous_weights: pd.Series | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    """100% T-bill cash sleeve (0% risky ETF allocation)."""

    cols = val_returns.columns if not val_returns.empty else train_returns.columns
    return {
        "weights": pd.Series(0.0, index=cols, name="weight"),
        "status": "cash_only",
        "objective_value": 0.0,
        "forecast_vol": 0.0,
        "expected_return": 0.0,
    }


def static_60_40_spy_ief_strategy(
    train_returns: pd.DataFrame,
    val_returns: pd.DataFrame,
    previous_weights: pd.Series | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Static 60% SPY / 40% IEF external benchmark."""

    cols = val_returns.columns if not val_returns.empty else train_returns.columns
    weights = pd.Series(0.0, index=cols, name="weight")
    if "SPY" in weights.index:
        weights.loc["SPY"] = 0.60
    if "IEF" in weights.index:
        weights.loc["IEF"] = 0.40
    history = _combined_history(train_returns, val_returns)
    return {
        "weights": weights,
        "status": "static_benchmark",
        "objective_value": np.nan,
        "forecast_vol": float((history @ weights).std() * np.sqrt(252)) if not history.empty else np.nan,
        "expected_return": float(history.mean() @ weights) if not history.empty else np.nan,
    }
