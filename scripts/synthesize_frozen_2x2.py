from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import reporting


def synthesize_frozen_2x2(
    input_dir: str | Path = "outputs/frozen_2x2",
    figures_dir: str | Path = "docs/research/figures",
) -> dict[str, pd.DataFrame | Path]:
    in_path = Path(input_dir)
    fig_path = Path(figures_dir)
    fig_path.mkdir(parents=True, exist_ok=True)

    trial_log = pd.read_csv(in_path / "trial_log.csv")
    summary_dev = pd.read_csv(in_path / "summary_development_2016_2025.csv", index_col=0)
    summary_stress = pd.read_csv(in_path / "summary_stress_2011_2015.csv", index_col=0)
    daily_dev = pd.read_csv(in_path / "daily_returns_development_2016_2025.csv", index_col=0, parse_dates=True)
    daily_stress = pd.read_csv(in_path / "daily_returns_stress_2011_2015.csv", index_col=0, parse_dates=True)

    dsr_dev = reporting.audit_full_log_dsr(
        trial_log=trial_log,
        daily_returns=daily_dev,
        cash_returns=daily_dev["cash_tbill_only"],
        window_name="development_2016_2025",
    )
    dsr_stress = reporting.audit_full_log_dsr(
        trial_log=trial_log,
        daily_returns=daily_stress,
        cash_returns=daily_stress["cash_tbill_only"],
        window_name="stress_2011_2015",
    )

    frontier_path = reporting.plot_return_drawdown_frontier(
        summary_dev=summary_dev,
        summary_stress=summary_stress,
        output_path=fig_path / "return_drawdown_frontier.png",
        reference_points=[
            {"label": "Phase 1 sample_mv (35% cap, legacy)", "net_cagr": 0.1348, "max_drawdown": -0.3002},
            {"label": "Phase 1 sample_mv (25% cap, realistic)", "net_cagr": 0.1124, "max_drawdown": -0.2879},
        ],
    )

    stress_sub = pd.read_csv(in_path / "stress_subwindows.csv")
    sens_costs = pd.read_csv(in_path / "sensitivity_costs.csv")
    sens_lb = pd.read_csv(in_path / "sensitivity_lookback.csv")
    stress_sens_path = reporting.plot_stress_and_sensitivity(
        stress_subwindows=stress_sub,
        sensitivity_costs=sens_costs,
        sensitivity_lookback=sens_lb,
        output_path=fig_path / "stress_and_sensitivity.png",
    )

    return {
        "dsr_dev": dsr_dev,
        "dsr_stress": dsr_stress,
        "frontier_path": frontier_path,
        "stress_sens_path": stress_sens_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize frozen 2x2 DSR audit and frontier charts.")
    parser.add_argument("--input-dir", default="outputs/frozen_2x2")
    parser.add_argument("--figures-dir", default="docs/research/figures")
    args = parser.parse_args()

    res = synthesize_frozen_2x2(input_dir=args.input_dir, figures_dir=args.figures_dir)
    print("=== Full-Log DSR Audit (development_2016_2025) ===")
    print(res["dsr_dev"].to_string())
    print("\n=== Full-Log DSR Audit (stress_2011_2015) ===")
    print(res["dsr_stress"].to_string())
    print(f"\nSaved frontier chart: {res['frontier_path']}")
    print(f"Saved stress & sensitivity chart: {res['stress_sens_path']}")


if __name__ == "__main__":
    main()
