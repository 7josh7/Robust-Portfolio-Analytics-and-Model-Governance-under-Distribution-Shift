from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import backtest, evaluation, features


def _json_safe(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return float(value)
    if isinstance(value, (pd.Series, pd.Index)):
        return {str(k): _json_safe(v) for k, v in value.to_dict().items()}
    if isinstance(value, pd.DataFrame):
        return value.reset_index().to_dict(orient="records")
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if is_dataclass(value):
        return _json_safe(asdict(value))
    return value


def save_weights_history(weights_history: dict[str, pd.DataFrame], output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    for strategy, frame in weights_history.items():
        frame.to_csv(output_path / f"weights_{strategy}.csv")


def build_diagnostics_payload(
    config: dict | object,
    summary: pd.DataFrame,
    rebalance_results: pd.DataFrame,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"config": _json_safe(config), "summary": _json_safe(summary)}
    payload["strategy_status_counts"] = _json_safe(
        rebalance_results.groupby("strategy")["status"].value_counts().rename("count").reset_index()
    )
    payload["strategy_diagnostics"] = {}

    for strategy, frame in rebalance_results.groupby("strategy"):
        latest_row = frame.sort_index().iloc[-1].to_dict()
        payload["strategy_diagnostics"][strategy] = {
            "latest": _json_safe(latest_row),
            "averages": _json_safe(
                frame[
                    [
                        column
                        for column in [
                            "turnover",
                            "proposed_turnover",
                            "slack_used",
                            "chosen_epsilon",
                            "chosen_delta",
                            "epsilon_change",
                            "execution_eta",
                            "realized_vol",
                            "forecast_vol",
                        ]
                        if column in frame.columns
                    ]
                ].mean()
            ),
        }
    return payload


def save_diagnostics_json(payload: dict[str, Any], output_path: str | Path) -> None:
    Path(output_path).write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")


def save_backtest_figures(
    daily_returns: pd.DataFrame,
    rebalance_results: pd.DataFrame,
    weights_history: dict[str, pd.DataFrame],
    output_dir: str | Path,
    focus_strategies: list[str] | None = None,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if focus_strategies is None:
        focus_strategies = [
            strategy
            for strategy in [
                "sample_min_var",
                "sample_mean_variance",
                "wasserstein_proxy_min_var",
                "drmv_regularized_min_var",
                "drmv_regime_covariance_min_var_hmm",
            ]
            if strategy in daily_returns.columns
        ]
        if not focus_strategies:
            focus_strategies = daily_returns.columns.tolist()[:5]

    wealth = (1.0 + daily_returns.fillna(0.0)).cumprod()
    fig, ax = plt.subplots(figsize=(12, 6))
    wealth[focus_strategies].plot(ax=ax)
    ax.set_title("Net Wealth Paths")
    ax.set_ylabel("Growth of $1")
    fig.tight_layout()
    fig.savefig(output_path / "wealth_paths.png", dpi=150)
    plt.close(fig)

    perf = backtest.build_rolling_performance_diagnostics(daily_returns[focus_strategies], window=126)
    reb = backtest.build_rolling_rebalance_diagnostics(rebalance_results)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=False)
    perf["rolling_sharpe"][focus_strategies].plot(ax=axes[0, 0])
    axes[0, 0].set_title("Rolling 6M Sharpe")
    perf["rolling_drawdown"][focus_strategies].plot(ax=axes[0, 1])
    axes[0, 1].set_title("Rolling 6M Drawdown")
    if "rolling_turnover" in reb:
        reb["rolling_turnover"][focus_strategies].plot(ax=axes[1, 0])
        axes[1, 0].set_title("Rolling Rebalance Turnover")
    if "rolling_risk_gap" in reb:
        reb["rolling_risk_gap"][focus_strategies].plot(ax=axes[1, 1])
        axes[1, 1].set_title("Rolling Rebalance Risk Gap")
    fig.tight_layout()
    fig.savefig(output_path / "rolling_diagnostics.png", dpi=150)
    plt.close(fig)

    proxy_name = "wasserstein_proxy_min_var"
    if proxy_name in rebalance_results["strategy"].unique():
        proxy_frame = rebalance_results[rebalance_results["strategy"] == proxy_name].sort_index()
        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        proxy_frame["chosen_epsilon"].plot(ax=axes[0], color="#1f77b4")
        axes[0].set_title("Chosen Epsilon")
        proxy_frame["slack_used"].plot(ax=axes[1], color="#d62728")
        axes[1].set_title("Slack Usage")
        proxy_frame["execution_eta"].plot(ax=axes[2], color="#2ca02c")
        axes[2].set_title("Execution Eta")
        fig.tight_layout()
        fig.savefig(output_path / "wasserstein_proxy_controls.png", dpi=150)
        plt.close(fig)

        if proxy_name in weights_history:
            exposure_history = features.build_bucket_exposure_history(weights_history[proxy_name])
            fig, ax = plt.subplots(figsize=(12, 6))
            exposure_history.plot.area(ax=ax, alpha=0.85)
            ax.set_title("Wasserstein Proxy Bucket Exposures")
            ax.set_ylabel("Weight")
            fig.tight_layout()
            fig.savefig(output_path / "wasserstein_proxy_exposures.png", dpi=150)
            plt.close(fig)


def audit_full_log_dsr(
    trial_log: pd.DataFrame,
    daily_returns: pd.DataFrame,
    cash_returns: pd.Series,
    window_name: str = "development_2016_2025",
) -> pd.DataFrame:
    """Compute Deflated Sharpe Ratio across core, dev-window, and full-log trial pools."""
    w_mask = trial_log["window_name"] == window_name
    core_mask = w_mask & (trial_log["notes"] == "base_frozen_spec")

    def _pool_stats(mask: pd.Series, explicit_n: int | None = None) -> tuple[int, float]:
        sr_daily = trial_log.loc[mask, "cash_excess_sharpe"].dropna().astype(float) / np.sqrt(252.0)
        n_eff = int(explicit_n) if explicit_n is not None else int(len(sr_daily))
        sr_var = float(np.var(sr_daily, ddof=1)) if len(sr_daily) > 1 else 0.0
        return n_eff, evaluation.expected_max_sharpe(n_eff, sr_var)

    n_core, sr0_core = _pool_stats(core_mask)
    n_dev_noncash, sr0_dev = _pool_stats(w_mask)
    n_full_noncash, sr0_full_noncash = _pool_stats(pd.Series(True, index=trial_log.index))
    n_full_total, sr0_full_total = _pool_stats(
        pd.Series(True, index=trial_log.index), explicit_n=len(trial_log)
    )

    rows: list[dict[str, Any]] = []
    base_strats = trial_log.loc[core_mask, "strategy_name"].tolist()
    for strat in base_strats:
        if strat == "cash_tbill_only" or strat not in daily_returns.columns:
            continue
        ser = daily_returns[strat].dropna()
        excess = evaluation.excess_returns(ser, cash_returns)
        if float(excess.std(ddof=1)) <= 1e-12:
            continue
        rows.append(
            {
                "strategy_name": strat,
                "cash_excess_sharpe": float(evaluation._sharpe_daily(excess) * np.sqrt(252.0)),
                "n_core": n_core,
                "n_dev_noncash": n_dev_noncash,
                "n_full_noncash": n_full_noncash,
                "n_full_total": n_full_total,
                "sr0_core_ann": float(sr0_core * np.sqrt(252.0)),
                "sr0_dev_noncash_ann": float(sr0_dev * np.sqrt(252.0)),
                "sr0_full_total_ann": float(sr0_full_total * np.sqrt(252.0)),
                "dsr_core": evaluation.probabilistic_sharpe_ratio(ser, sr0_core, cash_returns=cash_returns),
                "dsr_dev_noncash": evaluation.probabilistic_sharpe_ratio(ser, sr0_dev, cash_returns=cash_returns),
                "dsr_full_noncash": evaluation.probabilistic_sharpe_ratio(
                    ser, sr0_full_noncash, cash_returns=cash_returns
                ),
                "dsr_full_total": evaluation.probabilistic_sharpe_ratio(
                    ser, sr0_full_total, cash_returns=cash_returns
                ),
            }
        )
    return pd.DataFrame(rows).set_index("strategy_name")


def plot_return_drawdown_frontier(
    summary_dev: pd.DataFrame,
    output_path: str | Path,
    summary_stress: pd.DataFrame | None = None,
    reference_points: list[dict[str, Any]] | None = None,
) -> Path:
    """Plot net CAGR vs. max drawdown magnitude with 10% CAGR and 10/15/20% DD limits."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10.5, 6.5))

    # Shaded target zone: >= 10% net CAGR and <= 20% max drawdown
    ax.axvspan(0.0, 20.0, ymin=0.0, ymax=1.0, color="#f4f6f8", alpha=0.5, zorder=0)
    ax.fill_between([0.0, 20.0], 10.0, 16.0, color="#d4edda", alpha=0.45, zorder=1, label="Mandate Target Zone (>=10% CAGR, <=20% DD)")

    ax.axhline(10.0, color="#1b7837", linestyle="--", linewidth=1.6, zorder=2, label="10% Net CAGR Target")
    for dd_lim, col in [(10.0, "#2b83ba"), (15.0, "#fdae61"), (20.0, "#d7191c")]:
        ax.axvline(dd_lim, color=col, linestyle=":", linewidth=1.5, zorder=2, label=f"{int(dd_lim)}% Max DD Limit")

    core_styles = {
        "trend_12m_drmv_regularized": ("#005a32", "D", 110, "Trend 12M + DRMV (Core)"),
        "trend_12m_inverse_vol": ("#41ab5d", "^", 90, "Trend 12M + InvVol (Core)"),
        "always_eligible_drmv_regularized": ("#2171b5", "s", 90, "Always-Elig + DRMV (Core)"),
        "always_eligible_inverse_vol": ("#6baed6", "o", 80, "Always-Elig + InvVol (Core)"),
        "static_60_40_spy_ief": ("#54278f", "P", 100, "Static 60/40 SPY/IEF"),
        "equal_weight": ("#756bb1", "X", 90, "Equal Weight (1/12)"),
        "shrinkage_min_var": ("#636363", "v", 80, "Shrinkage Min-Var"),
        "cash_tbill_only": ("#969696", "o", 65, "T-Bill Cash (DTB3)"),
    }

    label_offsets = {
        "trend_12m_drmv_regularized": (0.6, 0.35),
        "trend_12m_inverse_vol": (0.6, -0.55),
        "always_eligible_drmv_regularized": (-6.5, 0.45),
        "always_eligible_inverse_vol": (0.6, -0.45),
        "static_60_40_spy_ief": (0.6, 0.25),
        "equal_weight": (0.6, -0.35),
        "shrinkage_min_var": (0.6, -0.35),
        "cash_tbill_only": (0.6, 0.2),
    }

    for strat, row in summary_dev.iterrows():
        dd_pct = abs(float(row["max_drawdown"])) * 100.0
        cagr_pct = float(row["net_cagr"]) * 100.0
        color, marker, size, label = core_styles.get(str(strat), ("#333333", "o", 70, str(strat)))
        ax.scatter(dd_pct, cagr_pct, c=color, marker=marker, s=size, edgecolors="white", linewidths=0.8, zorder=4)
        dx, dy = label_offsets.get(str(strat), (0.5, 0.25))
        ax.annotate(
            f"{label}\n({cagr_pct:.2f}%, {dd_pct:.1f}% DD)",
            xy=(dd_pct, cagr_pct),
            xytext=(dd_pct + dx, cagr_pct + dy),
            fontsize=8.0,
            color=color,
            fontweight="bold" if "trend_12m_drmv" in str(strat) else "normal",
            zorder=5,
        )

    if summary_stress is not None:
        for strat in ["trend_12m_drmv_regularized", "always_eligible_drmv_regularized", "static_60_40_spy_ief"]:
            if strat in summary_stress.index:
                s_row = summary_stress.loc[strat]
                dd_pct = abs(float(s_row["max_drawdown"])) * 100.0
                cagr_pct = float(s_row["net_cagr"]) * 100.0
                color = core_styles[strat][0]
                ax.scatter(dd_pct, cagr_pct, facecolors="none", edgecolors=color, marker="o", s=75, linewidths=1.5, zorder=3)
                ax.annotate(
                    f"{strat.split('_')[0]} 11-15 ({cagr_pct:.2f}%, {dd_pct:.1f}%)",
                    xy=(dd_pct, cagr_pct),
                    xytext=(dd_pct + 0.5, cagr_pct - 0.55),
                    fontsize=7.2,
                    color=color,
                    alpha=0.85,
                )

    if reference_points:
        for i, ref in enumerate(reference_points):
            dd_pct = abs(float(ref["max_drawdown"])) * 100.0
            cagr_pct = float(ref["net_cagr"]) * 100.0
            ax.scatter(dd_pct, cagr_pct, c="#b2182b", marker="*", s=140, zorder=5)
            dx, dy = (-9.0, -0.85) if i == 0 else (-4.2, 0.55)
            ax.annotate(
                f"{ref['label']}\n({cagr_pct:.2f}%, {dd_pct:.1f}% DD)",
                xy=(dd_pct, cagr_pct),
                xytext=(dd_pct + dx, cagr_pct + dy),
                fontsize=8.0,
                color="#b2182b",
            )

    ax.set_xlim(-0.8, 34.0)
    ax.set_ylim(0.0, 15.2)
    ax.set_xlabel("Maximum Drawdown Magnitude (%)", fontsize=10.5)
    ax.set_ylabel("Net CAGR (% USD, After Costs)", fontsize=10.5)
    ax.set_title("Net Return vs. Maximum Drawdown Frontier (2016–2025 Frozen 2×2 & Benchmarks)", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="-", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_stress_and_sensitivity(
    stress_subwindows: pd.DataFrame,
    sensitivity_costs: pd.DataFrame,
    sensitivity_lookback: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot stress-window drawdowns and cost/lookback sensitivity for core 2x2 candidates."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel 1: Stress-window max drawdown comparison
    ax0 = axes[0]
    sub_order = [
        s
        for s in ["gfc_2008_2009", "euro_debt_2011", "covid_2020", "inflation_rate_hike_2022"]
        if s in stress_subwindows["subwindow"].unique()
    ]
    strat_order = [
        ("trend_12m_drmv_regularized", "Trend 12M + DRMV", "#005a32"),
        ("trend_12m_inverse_vol", "Trend 12M + InvVol", "#41ab5d"),
        ("always_eligible_drmv_regularized", "Always-Elig + DRMV", "#2171b5"),
        ("static_60_40_spy_ief", "Static 60/40", "#54278f"),
    ]
    x = np.arange(len(sub_order))
    width = 0.19
    for idx, (strat, label, color) in enumerate(strat_order):
        vals = []
        for sub in sub_order:
            match = stress_subwindows[(stress_subwindows["subwindow"] == sub) & (stress_subwindows["strategy"] == strat)]
            vals.append(abs(float(match["max_drawdown"].iloc[0])) * 100.0 if len(match) else 0.0)
        ax0.bar(x + (idx - 1.5) * width, vals, width=width, label=label, color=color, alpha=0.9)
    ax0.axhline(10.0, color="#2b83ba", linestyle=":", linewidth=1.1)
    ax0.axhline(15.0, color="#fdae61", linestyle=":", linewidth=1.1)
    ax0.set_xticks(x)
    ax0.set_xticklabels([s.replace("_", "\n") for s in sub_order], fontsize=8)
    ax0.set_ylabel("Max Drawdown Magnitude (%)")
    ax0.set_title("A. Stress-Window Max Drawdowns", fontsize=10.5, fontweight="bold")
    ax0.legend(fontsize=7.2, loc="upper left")
    ax0.grid(axis="y", alpha=0.25)

    # Panel 2: Cost sensitivity (2016-2025)
    ax1 = axes[1]
    dev_costs = sensitivity_costs[sensitivity_costs["window_name"] == "development_2016_2025"]
    for strat, label, color in strat_order:
        sub_df = dev_costs[dev_costs["strategy"] == strat].sort_values("cost_bps")
        if len(sub_df):
            ax1.plot(sub_df["cost_bps"], sub_df["cash_excess_sharpe"], marker="o", label=label, color=color, linewidth=1.8)
    ax1.set_xlabel("One-Way Transaction Cost (bps)")
    ax1.set_ylabel("Cash-Excess Sharpe (2016–2025)")
    ax1.set_title("B. Cost & Slippage Sensitivity", fontsize=10.5, fontweight="bold")
    ax1.set_xticks(sorted(dev_costs["cost_bps"].unique()))
    ax1.grid(alpha=0.25)

    # Panel 3: Trend lookback sensitivity (2016-2025)
    ax2 = axes[2]
    dev_lb = sensitivity_lookback[sensitivity_lookback["window_name"] == "development_2016_2025"]
    base_costs = dev_costs[dev_costs["cost_bps"] == 5.0]
    for strat, label, color in [
        ("trend_12m_drmv_regularized", "Trend + DRMV", "#005a32"),
        ("trend_12m_inverse_vol", "Trend + InvVol", "#41ab5d"),
    ]:
        pts = dev_lb[dev_lb["strategy"] == strat][["trend_lookback_days", "cash_excess_sharpe"]].copy()
        b_row = base_costs[base_costs["strategy"] == strat]
        if len(b_row):
            pts = pd.concat(
                [pts, pd.DataFrame({"trend_lookback_days": [252], "cash_excess_sharpe": [float(b_row["cash_excess_sharpe"].iloc[0])]})],
                ignore_index=True,
            )
        pts = pts.sort_values("trend_lookback_days")
        if len(pts):
            ax2.plot(pts["trend_lookback_days"], pts["cash_excess_sharpe"], marker="s", label=label, color=color, linewidth=1.8)
    ax2.set_xlabel("Trend Lookback (Trading Days)")
    ax2.set_ylabel("Cash-Excess Sharpe (2016–2025)")
    ax2.set_title("C. Trend Lookback Perturbation", fontsize=10.5, fontweight="bold")
    ax2.set_xticks([189, 252, 315])
    ax2.legend(fontsize=7.8, loc="upper left")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out
