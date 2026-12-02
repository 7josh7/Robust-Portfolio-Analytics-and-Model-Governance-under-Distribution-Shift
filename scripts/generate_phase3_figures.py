"""Generate publication-quality Phase 3 charts in docs/research/figures/ (Ticket #7).

Reads verified tracked CSVs from ``results/phase3_2x2/``,
``results/phase3_sensitivity/``, and ``results/phase1_audit/`` and writes:
  1. ``docs/research/figures/return_drawdown_frontier.png``
  2. ``docs/research/figures/benchmark_relative_wealth_and_drawdowns.png``
  3. ``docs/research/figures/sensitivity_costs_and_perturbations.png``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE1_DIR = PROJECT_ROOT / "results" / "phase1_audit"
PHASE3_DIR = PROJECT_ROOT / "results" / "phase3_2x2"
SENS_DIR = PROJECT_ROOT / "results" / "phase3_sensitivity"
FIG_DIR = PROJECT_ROOT / "docs" / "research" / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
    }
)

STRATEGY_STYLES: dict[str, dict[str, object]] = {
    "trend_12m_drmv": {
        "label": "Trend 12m + DRMV",
        "short": "Trend + DRMV",
        "color": "#1b7837",
        "marker": "*",
        "size": 210,
        "lw": 2.3,
        "ls": "-",
        "zorder": 6,
    },
    "trend_12m_capped_iv": {
        "label": "Trend 12m + Capped IV",
        "short": "Trend + Capped IV",
        "color": "#008080",
        "marker": "^",
        "size": 120,
        "lw": 1.8,
        "ls": "-",
        "zorder": 5,
    },
    "always_eligible_drmv": {
        "label": "Always-Eligible + DRMV",
        "short": "Always + DRMV",
        "color": "#2166ac",
        "marker": "D",
        "size": 105,
        "lw": 1.8,
        "ls": "-",
        "zorder": 5,
    },
    "always_eligible_capped_iv": {
        "label": "Always-Eligible + Capped IV",
        "short": "Always + Capped IV",
        "color": "#67a9cf",
        "marker": "o",
        "size": 105,
        "lw": 1.5,
        "ls": "--",
        "zorder": 4,
    },
    "static_60_40": {
        "label": "Static 60/40 (SPY/IEF)",
        "short": "Static 60/40",
        "color": "#d95f02",
        "marker": "s",
        "size": 105,
        "lw": 2.0,
        "ls": "-",
        "zorder": 5,
    },
    "equal_weight": {
        "label": "Equal Weight (1/N)",
        "short": "Equal Weight",
        "color": "#7570b3",
        "marker": "s",
        "size": 95,
        "lw": 1.6,
        "ls": "-.",
        "zorder": 4,
    },
    "shrinkage_min_var": {
        "label": "Shrinkage Min-Var",
        "short": "Shrinkage Min-Var",
        "color": "#8c510a",
        "marker": "P",
        "size": 95,
        "lw": 1.4,
        "ls": ":",
        "zorder": 4,
    },
    "cash_tbill": {
        "label": "Cash (3M T-Bill)",
        "short": "Cash T-Bill",
        "color": "#636363",
        "marker": "o",
        "size": 75,
        "lw": 1.3,
        "ls": ":",
        "zorder": 3,
    },
}


def plot_return_drawdown_frontier(
    phase1_dir: Path = PHASE1_DIR,
    phase3_dir: Path = PHASE3_DIR,
    fig_dir: Path = FIG_DIR,
) -> Path:
    """Create side-by-side 2016-2025 vs 2007-2015 Net CAGR vs Max Drawdown frontier chart."""

    sum_dev = pd.read_csv(phase3_dir / "summary_2016_2025.csv").set_index("strategy")
    sum_str = pd.read_csv(phase3_dir / "summary_2007_2015.csv").set_index("strategy")
    p1_aud = pd.read_csv(phase1_dir / "audited_equal_footing_summary.csv").set_index("strategy")
    p1_leg = pd.read_csv(phase1_dir / "legacy_reproduced_summary.csv").set_index("strategy")

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=220, sharey=True)

    panel_specs = [
        (axes[0], sum_dev, "A. Development Window: 2016–2025 (Already Inspected)", True),
        (axes[1], sum_str, "B. Out-of-Regime Stress Check: Apr 2007–Dec 2015 (GFC & Eurozone)", False),
    ]

    # Carefully tuned (dx, dy) point offsets to avoid any overlap
    offsets_dev: dict[str, tuple[float, float]] = {
        "cash_tbill": (10, -4),
        "trend_12m_drmv": (-58, -26),
        "trend_12m_capped_iv": (-92, 16),
        "shrinkage_min_var": (12, -24),
        "always_eligible_drmv": (16, -6),
        "always_eligible_capped_iv": (-108, 16),
        "static_60_40": (10, 14),
        "equal_weight": (14, -10),
    }
    offsets_str: dict[str, tuple[float, float]] = {
        "cash_tbill": (10, 4),
        "trend_12m_drmv": (10, 16),
        "trend_12m_capped_iv": (14, -18),
        "shrinkage_min_var": (-10, 14),
        "always_eligible_drmv": (10, 14),
        "always_eligible_capped_iv": (12, -16),
        "static_60_40": (-88, 14),
        "equal_weight": (-86, -18),
    }

    for ax, df, title, is_dev in panel_specs:
        # Shaded feasible mandate box: >=10% CAGR and <=20% MDD
        rect = mpatches.Rectangle(
            (0.0, 10.0),
            20.0,
            5.5,
            facecolor="#d9f0d3",
            edgecolor="#1b7837",
            alpha=0.35,
            linewidth=1.2,
            linestyle="--",
            zorder=1,
        )
        ax.add_patch(rect)
        ax.text(
            10.0,
            12.8,
            "Target Mandate Zone\n(≥10% Net CAGR, ≤20% MDD)\nEMPTY",
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#1b5e20",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#1b7837", alpha=0.85),
            zorder=2,
        )

        # Target & illustrative drawdown lines
        ax.axhline(10.0, color="#b2182b", linestyle="--", linewidth=1.6, zorder=2)
        ax.text(41.2, 10.25, "10% CAGR Target", ha="right", va="bottom", fontsize=8.8, color="#b2182b", fontweight="bold")

        for lim, col in ((10.0, "#7f7f7f"), (15.0, "#636363"), (20.0, "#333333")):
            ax.axvline(lim, color=col, linestyle=":", linewidth=1.3, zorder=2)
            ax.text(lim + 0.35, 0.35, f"{int(lim)}% MDD", rotation=90, va="bottom", ha="left", fontsize=8.2, color=col)

        offsets = offsets_dev if is_dev else offsets_str
        for strat, st in STRATEGY_STYLES.items():
            if strat not in df.index:
                continue
            x = abs(float(df.loc[strat, "max_drawdown"])) * 100.0
            y = float(df.loc[strat, "net_cagr"]) * 100.0
            ax.scatter(
                x,
                y,
                c=st["color"],
                marker=st["marker"],
                s=st["size"],
                edgecolors="white",
                linewidths=0.9,
                zorder=st["zorder"],
                label=st["label"],
            )
            dx, dy = offsets.get(strat, (8, 6))
            ax.annotate(
                f"{st['short']}\n({y:.1f}%, -{x:.1f}%)",
                xy=(x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.1,
                color="#222222",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7),
                zorder=7,
            )

        if is_dev:
            # Add Phase 1 audited (25% cap) and legacy (35% cap + 99% skip bug) sample_mean_variance
            smv_aud_x = abs(float(p1_aud.loc["sample_mean_variance", "max_drawdown"])) * 100.0
            smv_aud_y = float(p1_aud.loc["sample_mean_variance", "annualized_return"]) * 100.0
            ax.scatter(
                smv_aud_x,
                smv_aud_y,
                c="#e31a1c",
                marker="v",
                s=115,
                edgecolors="white",
                linewidths=0.8,
                zorder=5,
                label="Phase 1 Sample MV (Audited 25% cap)",
            )
            ax.annotate(
                f"Sample MV (Audited 25%)\n({smv_aud_y:.1f}%, -{smv_aud_x:.1f}%)",
                xy=(smv_aud_x, smv_aud_y),
                xytext=(12, 4),
                textcoords="offset points",
                fontsize=8.0,
                color="#99000d",
                arrowprops=dict(arrowstyle="-", color="#e31a1c", lw=0.8),
                zorder=7,
            )

            smv_leg_x = abs(float(p1_leg.loc["sample_mean_variance", "max_drawdown"])) * 100.0
            smv_leg_y = float(p1_leg.loc["sample_mean_variance", "annualized_return"]) * 100.0
            ax.scatter(
                smv_leg_x,
                smv_leg_y,
                facecolors="none",
                edgecolors="#b2182b",
                marker="X",
                s=125,
                linewidths=1.8,
                zorder=5,
                label="Legacy Sample MV (35% cap + 99% skip bug)",
            )
            ax.annotate(
                f"Legacy Sample MV (Bug)\n({smv_leg_y:.1f}%, -{smv_leg_x:.1f}%)",
                xy=(smv_leg_x, smv_leg_y),
                xytext=(-28, 12),
                textcoords="offset points",
                fontsize=8.0,
                color="#b2182b",
                fontstyle="italic",
                arrowprops=dict(arrowstyle="-", color="#b2182b", lw=0.8),
                zorder=7,
            )

        ax.set_title(title, pad=10)
        ax.set_xlabel("Maximum Drawdown Magnitude (% peak-to-trough)")
        ax.set_xlim(-0.8, 42.0)
        ax.set_ylim(-0.2, 15.5)

    axes[0].set_ylabel("Net Compound Annual Growth Rate (USD CAGR, %)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.02),
        fontsize=8.7,
        columnspacing=1.1,
        handletextpad=0.4,
    )
    fig.suptitle(
        "Empirical Net Return vs. Maximum Drawdown Frontier — Unlevered Long-Only ETFs + Cash",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.925,
        "Frozen 2×2 protocol: 25% total-portfolio cap, drifted holdings, 1-day execution lag, 5 bps one-way cost, dated 3M T-bill cash sleeve. Zero strategies reach the >=10% CAGR / <=20% MDD box.",
        ha="center",
        fontsize=9.2,
        color="#444444",
    )
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.90])

    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "return_drawdown_frontier.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_benchmark_relative_wealth_and_drawdowns(
    phase3_dir: Path = PHASE3_DIR,
    fig_dir: Path = FIG_DIR,
) -> Path:
    """Create 2x2 Net Wealth ($1) and Underwater Drawdown paths across 2016-2025 and 2007-2015."""

    net_dev = pd.read_csv(phase3_dir / "daily_returns_net_2016_2025.csv", index_col=0, parse_dates=True)
    net_str = pd.read_csv(phase3_dir / "daily_returns_net_2007_2015.csv", index_col=0, parse_dates=True)

    plot_order = [
        "trend_12m_drmv",
        "trend_12m_capped_iv",
        "always_eligible_drmv",
        "always_eligible_capped_iv",
        "static_60_40",
        "equal_weight",
        "cash_tbill",
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15.5, 9.2),
        dpi=220,
        gridspec_kw={"height_ratios": [1.3, 1.0]},
        sharex="col",
    )

    stress_bands_dev = [
        ("2018-09-21", "2018-12-24", "18Q4"),
        ("2020-02-19", "2020-03-23", "COVID"),
        ("2022-01-03", "2022-10-12", "2022 Rate Shock"),
    ]
    stress_bands_str = [
        ("2007-10-09", "2009-03-09", "2008 GFC"),
        ("2011-05-02", "2011-10-03", "Eurozone"),
        ("2015-05-21", "2015-12-31", "15 China/Oil"),
    ]

    for col_idx, (df, title, bands) in enumerate(
        [
            (net_dev, "Development Window: 2016–2025", stress_bands_dev),
            (net_str, "Out-of-Regime Stress Check: Apr 2007–Dec 2015", stress_bands_str),
        ]
    ):
        ax_w = axes[0, col_idx]
        ax_d = axes[1, col_idx]

        for strat in plot_order:
            st = STRATEGY_STYLES[strat]
            r = df[strat].dropna()
            wealth = (1.0 + r).cumprod()
            dd = (wealth / wealth.cummax() - 1.0) * 100.0
            ax_w.plot(
                wealth.index,
                wealth.values,
                label=st["label"],
                color=st["color"],
                linewidth=st["lw"],
                linestyle=st["ls"],
                zorder=st["zorder"],
            )
            ax_d.plot(
                dd.index,
                dd.values,
                color=st["color"],
                linewidth=st["lw"],
                linestyle=st["ls"],
                zorder=st["zorder"],
            )

        for start, end, lbl in bands:
            s_ts, e_ts = pd.Timestamp(start), pd.Timestamp(end)
            ax_w.axvspan(s_ts, e_ts, color="#f4a582", alpha=0.14, zorder=0)
            ax_d.axvspan(s_ts, e_ts, color="#f4a582", alpha=0.18, zorder=0)
            mid = s_ts + (e_ts - s_ts) / 2
            ax_d.text(mid, -39.2, lbl, ha="center", va="bottom", fontsize=7.8, color="#8c2d04", fontweight="bold")

        for lim in (-10.0, -15.0, -20.0):
            ax_d.axhline(lim, color="#555555", linestyle=":", linewidth=1.0, zorder=1)
        ax_w.set_title(title, pad=8)
        ax_d.set_ylim(-41.0, 2.0)
        ax_d.xaxis.set_major_locator(mdates.YearLocator(2))
        ax_d.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    axes[0, 0].set_ylabel("Net Growth of $1 (USD)")
    axes[1, 0].set_ylabel("Underwater Drawdown (%)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.945),
        fontsize=9.0,
    )
    fig.suptitle(
        "Benchmark-Relative Net Wealth Growth and Underwater Drawdowns (2016–2025 vs. 2007–2015)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.89])

    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "benchmark_relative_wealth_and_drawdowns.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_sensitivity_costs_and_perturbations(
    sens_dir: Path = SENS_DIR,
    fig_dir: Path = FIG_DIR,
) -> Path:
    """Create 2x2 chart of transaction-cost curves and parameter/lag/band perturbations."""

    cost_df = pd.read_csv(sens_dir / "cost_slippage_sensitivity.csv")
    band_df = pd.read_csv(sens_dir / "execution_overlay_no_trade_band.csv")
    param_df = pd.read_csv(sens_dir / "parameter_and_lag_sensitivity.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0), dpi=220)

    # Top row: Transaction cost curves (0-50 bps) + BIL leg marker
    cost_strats = [
        "trend_12m_drmv",
        "trend_12m_capped_iv",
        "always_eligible_drmv",
        "always_eligible_capped_iv",
        "static_60_40",
        "equal_weight",
    ]
    for col_idx, (win, title) in enumerate(
        [
            ("2016_2025", "A. Cost & Slippage Stress (2016–2025)"),
            ("2007_2015_apr", "B. Cost & Slippage Stress (2007–2015)"),
        ]
    ):
        ax = axes[0, col_idx]
        std = cost_df[(cost_df["window"] == win) & (cost_df["tbill_leg_cost_bps"] == 0.0)]
        bil10 = cost_df[(cost_df["window"] == win) & (cost_df["tbill_leg_cost_bps"] == 10.0)]

        for strat in cost_strats:
            st = STRATEGY_STYLES[strat]
            sub = std[std["strategy"] == strat].sort_values("cost_bps")
            ax.plot(
                sub["cost_bps"],
                sub["net_cagr"] * 100.0,
                color=st["color"],
                marker="o",
                markersize=5,
                linewidth=st["lw"],
                linestyle=st["ls"],
                label=st["short"],
            )
            if strat.startswith("trend_12m_"):
                b_row = bil10[bil10["strategy"] == strat]
                if not b_row.empty:
                    ax.scatter(
                        [5.0],
                        [float(b_row["net_cagr"].iloc[0]) * 100.0],
                        color=st["color"],
                        marker="X",
                        s=85,
                        edgecolors="black",
                        linewidths=0.7,
                        zorder=8,
                    )

        ax.axvline(5.0, color="#666666", linestyle=":", linewidth=1.1)
        ax.axvline(15.0, color="#b2182b", linestyle="--", linewidth=1.1, alpha=0.75)
        ax.text(5.7, 2.25, "Base\n5 bps", fontsize=8.0, color="#555555")
        ax.text(15.7, 2.25, "3× Stress\n15 bps", fontsize=8.0, color="#b2182b")
        ax.axhline(10.0, color="#b2182b", linestyle="--", linewidth=1.2, alpha=0.6)
        ax.set_title(title, pad=8)
        ax.set_xlabel("One-Way Risky ETF Transaction Cost (bps)")
        ax.set_xlim(-1.5, 52.0)
        ax.set_ylim(2.0, 10.8)

    axes[0, 0].set_ylabel("Net CAGR (%)")
    handles_c, labels_c = axes[0, 0].get_legend_handles_labels()
    bil_proxy = plt.Line2D(
        [0], [0], marker="X", color="w", markerfacecolor="#444444", markeredgecolor="black", markersize=8,
        label="5 bps Risky + 10 bps BIL Leg",
    )
    axes[0, 1].legend(handles=handles_c + [bil_proxy], loc="upper right", fontsize=7.9, ncol=2)

    # Bottom row: Perturbation dot plot for trend_12m_drmv and always_eligible_drmv across both windows
    # Collect concise ordered list of perturbation scenarios
    scenario_specs = [
        ("Base (1d lag, 12m, 21d, EW, 0.50)", "param", "lag_1d_base"),
        ("Band Tight (0.02 / 0.02)", "band", "band_tight_0.02_0.02"),
        ("Band Legacy (0.05 / 0.20)", "band", "band_legacy_0.05_0.20"),
        ("Lag: 2 Trading Days", "param", "lag_2d"),
        ("Lag: 5 Trading Days", "param", "lag_5d"),
        ("Trend Lookback: 189d (9m)", "param", "lookback_189d"),
        ("Trend Lookback: 273d (13m)", "param", "lookback_273d"),
        ("Trend 12m-Skip-1m (252d)", "param", "lookback_252d_skip_1m"),
        ("Rebalance: Quarterly (63d)", "param", "rebalance_63d_quarterly"),
        ("Budget Ref: Capped IV", "param", "budget_capped_iv"),
        ("DRMV Target Scale: 0.35", "param", "drmv_target_scale_0.35"),
        ("DRMV Target Scale: 0.65", "param", "drmv_target_scale_0.65"),
    ]

    def _lookup(source: str, scenario: str, win: str, strat: str, col: str) -> float | None:
        df = band_df if source == "band" else param_df
        sub = df[(df["scenario"] == scenario) & (df["window"] == win) & (df["strategy"] == strat)]
        if sub.empty:
            return None
        return float(sub[col].iloc[0])

    y_pos = np.arange(len(scenario_specs))[::-1]
    series_cfg = [
        ("2016_2025", "trend_12m_drmv", "Trend+DRMV (16–25)", "#1b7837", "o", +0.18),
        ("2007_2015_apr", "trend_12m_drmv", "Trend+DRMV (07–15)", "#74c476", "^", +0.06),
        ("2016_2025", "always_eligible_drmv", "Always+DRMV (16–25)", "#2166ac", "s", -0.06),
        ("2007_2015_apr", "always_eligible_drmv", "Always+DRMV (07–15)", "#6baed6", "D", -0.18),
    ]

    for col_idx, (metric_col, mult, xlabel, title, ref_lines) in enumerate(
        [
            ("net_cagr", 100.0, "Net CAGR (%)", "C. Parameter, Lag & Band Perturbations — Net CAGR", [(10.0, "#b2182b", "--")]),
            ("max_drawdown", -100.0, "Max Drawdown Magnitude (%)", "D. Parameter, Lag & Band Perturbations — Max Drawdown", [(10.0, "#7f7f7f", ":"), (15.0, "#636363", ":"), (20.0, "#333333", "--")]),
        ]
    ):
        ax = axes[1, col_idx]
        for win, strat, lbl, color, marker, dy in series_cfg:
            xs, ys = [], []
            for y_i, (_, src, scen) in zip(y_pos, scenario_specs):
                val = _lookup(src, scen, win, strat, metric_col)
                if val is not None:
                    xs.append(val * mult)
                    ys.append(y_i + dy)
            ax.scatter(xs, ys, color=color, marker=marker, s=52, label=lbl, edgecolors="white", linewidths=0.5, zorder=5)

        for x_ref, col_ref, ls_ref in ref_lines:
            ax.axvline(x_ref, color=col_ref, linestyle=ls_ref, linewidth=1.2, alpha=0.8, zorder=2)

        ax.set_yticks(y_pos)
        if col_idx == 0:
            ax.set_yticklabels([s[0] for s in scenario_specs], fontsize=8.6)
            ax.set_xlim(3.5, 10.6)
        else:
            ax.set_yticklabels(["" for _ in scenario_specs])
            ax.set_xlim(3.5, 25.0)
        ax.set_xlabel(xlabel)
        ax.set_title(title, pad=8)

    axes[1, 0].legend(loc="lower right", fontsize=8.0)

    fig.suptitle(
        "Robustness Battery: Transaction Costs, Execution Bands, Signal Lag & Parameter Neighborhoods",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])

    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "sensitivity_costs_and_perturbations.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(
    phase1_dir: Path = PHASE1_DIR,
    phase3_dir: Path = PHASE3_DIR,
    sens_dir: Path = SENS_DIR,
    fig_dir: Path = FIG_DIR,
) -> list[Path]:
    return [
        plot_return_drawdown_frontier(phase1_dir=phase1_dir, phase3_dir=phase3_dir, fig_dir=fig_dir),
        plot_benchmark_relative_wealth_and_drawdowns(phase3_dir=phase3_dir, fig_dir=fig_dir),
        plot_sensitivity_costs_and_perturbations(sens_dir=sens_dir, fig_dir=fig_dir),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 3 research note & memo figures.")
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args()
    paths = generate_all_figures(fig_dir=args.fig_dir)
    for p in paths:
        print(f"Generated {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
