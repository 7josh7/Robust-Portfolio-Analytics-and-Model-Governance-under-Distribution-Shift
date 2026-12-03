"""Run the B0 mandate feasibility bound (issue #12).

Combines published AQR trend (TSMOM) and multi-asset carry factor returns with a
monthly 60/40 SPY/IEF core rebuilt from the frozen ETF snapshot, scales each of the
four pre-declared combinations in ``configs/b0_feasibility.yaml`` to 10% volatility
with trailing 36-month information only, and applies the two-window stop rule.

Outputs go to ``results/b0_feasibility/``. Trial rows are upserted into the unified
trial logs, and the Phase 3 Deflated Sharpe table is recomputed so its trial count N
covers the new rows (frozen_experiment_spec.md: DSR uses every logged trial). Usage::

    python scripts/run_b0_feasibility_bound.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src import experiment_io, trial_log  # noqa: E402
from src import feasibility_bound as fb  # noqa: E402
from src.config import BacktestConfig  # noqa: E402

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "b0_feasibility.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "b0_feasibility"
UNIFIED_TRIAL_LOGS = (
    (PROJECT_ROOT / "results/phase3_2x2/trial_log.csv", PROJECT_ROOT / "results/phase3_2x2/trial_log.jsonl"),
    (
        PROJECT_ROOT / "results/phase3_sensitivity/full_trial_log.csv",
        PROJECT_ROOT / "results/phase3_sensitivity/full_trial_log.jsonl",
    ),
)
FROZEN_ETF = PROJECT_ROOT / "data/frozen_2007_2025/etf_prices_2003_2025.parquet"
FROZEN_TBILL = PROJECT_ROOT / "data/frozen_2007_2025/tbill_daily_2003_2025.parquet"
FROZEN_DAILY_NET = "results/phase3_2x2/daily_returns_net_{window}.csv"
SENSITIVITY_SCRIPT = PROJECT_ROOT / "scripts/run_phase3_sensitivity_and_inference.py"
SENSITIVITY_DIR = PROJECT_ROOT / "results/phase3_sensitivity"


def verify_published_files(directory: Path) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for name, meta in manifest["files"].items():
        path = directory / name
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Download it from {meta['url']} (not committed: AQR data).")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != meta["sha256"]:
            raise ValueError(f"{path} SHA-256 {digest} does not match manifest {meta['sha256']}.")
    return manifest


def monthly_compound(daily: pd.Series) -> pd.Series:
    return (1.0 + daily).groupby(daily.index + pd.offsets.MonthEnd(0)).prod() - 1.0


def full_months_only(daily: pd.Series) -> pd.Series:
    """Compound daily returns by month, dropping a first month that starts mid-month."""

    monthly = monthly_compound(daily)
    if daily.index.min().day > 7:
        monthly = monthly.iloc[1:]
    return monthly


def static_core_monthly(prices: pd.DataFrame, weights: dict[str, float], cost_bps: float) -> pd.Series:
    """Monthly-rebalanced static portfolio, charging ``cost_bps`` per dollar traded at each rebalance."""

    month_end = prices[list(weights)].groupby(prices.index + pd.offsets.MonthEnd(0)).last()
    asset_returns = month_end.pct_change().dropna()
    target = pd.Series(weights)
    out = []
    for _, r in asset_returns.iterrows():
        gross = float(target @ r)
        drifted = target * (1.0 + r) / (1.0 + gross)
        turnover = float((target - drifted).abs().sum())
        out.append(gross - turnover * cost_bps / 1e4)
    return pd.Series(out, index=asset_returns.index, name="core")


def haircut_gross_series(gross: pd.Series, sharpe_haircut: float, lookback: int) -> pd.Series:
    """Subtract ``sharpe_haircut`` x trailing annual vol per year, using only prior months."""

    if sharpe_haircut == 0.0:
        return gross
    trailing_ann_vol = gross.rolling(lookback).std(ddof=1).shift(1) * np.sqrt(fb.MONTHS_PER_YEAR)
    return (gross - sharpe_haircut * trailing_ann_vol / fb.MONTHS_PER_YEAR).dropna()


def window_slice(series: pd.Series | pd.DataFrame, bounds: dict) -> pd.Series | pd.DataFrame:
    start = pd.Period(bounds["start"], "M").to_timestamp("M")
    end = pd.Period(bounds["end"], "M").to_timestamp("M")
    return series.loc[start:end]


def build_combinations(streams: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    scaling = cfg["scaling"]
    funded = ("core",) if cfg["core"]["funded"] else ()

    def scale(columns: list[str], frame: pd.DataFrame) -> pd.DataFrame:
        return fb.scale_to_target_vol(
            frame[columns].dropna(),
            target_vol=scaling["target_vol"],
            lookback=scaling["lookback_months"],
            funded=funded,
            financing_spread=scaling["financing_spread"],
        )

    out = {}
    for name, legs in cfg["combinations"].items():
        frame = streams
        if "trend_carry_overlay" in legs:
            overlay = scale(["trend", "carry"], streams)["excess"].rename("trend_carry_overlay")
            frame = streams.join(overlay, how="left")
        out[name] = scale(list(legs), frame)
    return out


def evaluate(combos: dict[str, pd.DataFrame], rf: pd.Series, cfg: dict, haircut: float) -> pd.DataFrame:
    rows = []
    for name, scaled in combos.items():
        gross_exposure = scaled.filter(like="exposure_").sum(axis=1)
        for window, bounds in cfg["windows"].items():
            part = window_slice(scaled, bounds)
            rows.append(
                {
                    "combination": name,
                    "window": window,
                    "sharpe_haircut": haircut,
                    "months": len(part),
                    "first_month": part.index.min().strftime("%Y-%m"),
                    "last_month": part.index.max().strftime("%Y-%m"),
                    **fb.window_metrics(part["excess"], rf),
                    "avg_gross_exposure": float(window_slice(gross_exposure, bounds).mean()),
                    "max_gross_exposure": float(window_slice(gross_exposure, bounds).max()),
                    "max_borrowed": float(part["borrowed"].max()),
                }
            )
    return pd.DataFrame(rows)


def run_haircut_case(gross: dict[str, pd.Series], core_excess: pd.Series, rf: pd.Series, cfg: dict, haircut: float):
    lookback = cfg["scaling"]["lookback_months"]
    net = {key: haircut_gross_series(series, haircut, lookback) for key, series in gross.items()}
    streams = pd.concat({"trend": net["trend"], "carry": net["carry"], "core": core_excess}, axis=1)
    combos = build_combinations(streams, cfg)
    return streams, combos, evaluate(combos, rf, cfg, haircut)


def required_sharpe_table(rf: pd.Series, cfg: dict) -> pd.DataFrame:
    target_cagr = cfg["mandate"]["target_cagr"]
    rows = []
    for window, bounds in cfg["windows"].items():
        r = window_slice(rf, bounds)
        rf_cagr = float((1.0 + r).prod() ** (fb.MONTHS_PER_YEAR / len(r)) - 1.0)
        row: dict[str, Any] = {"window": window, "avg_tbill_cagr": rf_cagr}
        for vol in cfg["mandate"]["required_sharpe_vol_grid"]:
            row[f"required_sharpe_at_{vol:.0%}_vol"] = (target_cagr - rf_cagr + vol**2 / 2) / vol
        row["stop_rule_threshold"] = cfg["stop_rule"]["required_sharpe"][window]
        rows.append(row)
    return pd.DataFrame(rows)


def stream_statistics(panel_by_window: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for window, panel in panel_by_window.items():
        for name in panel.columns:
            s = panel[name].dropna()
            monthly_std = float(s.std(ddof=1))
            rows.append(
                {
                    "window": window,
                    "stream": name,
                    "months": len(s),
                    "ann_mean_excess": float(s.mean()) * fb.MONTHS_PER_YEAR,
                    "ann_vol": monthly_std * np.sqrt(fb.MONTHS_PER_YEAR),
                    "sharpe": float(s.mean()) / monthly_std * np.sqrt(fb.MONTHS_PER_YEAR),
                }
            )
    return pd.DataFrame(rows)


def assign_trial_ids(results: pd.DataFrame, cfg: dict, config_hashes: list[str], existing: pd.DataFrame) -> list[str]:
    """Reuse the ID of an identical earlier run (same window and config hash); else number on per window."""

    phase_rows = existing[existing["phase"] == cfg["phase"]]
    known = {(row.window, row.config_hash): row.trial_id for row in phase_rows.itertuples(index=False)}
    next_seq = {
        window: 1 + max((int(tid.rsplit("-", 1)[1]) for tid in group["trial_id"]), default=0)
        for window, group in phase_rows.groupby("window")
    }
    ids = []
    for window, cfg_hash in zip(results["window"], config_hashes):
        if (window, cfg_hash) in known:
            ids.append(known[(window, cfg_hash)])
            continue
        seq = next_seq.get(window, 1)
        next_seq[window] = seq + 1
        ids.append(f"B0-{window}-{seq:04d}")
    return ids


def trial_records(results: pd.DataFrame, cfg: dict, timestamp: str, existing: pd.DataFrame) -> list[dict]:
    scaling = cfg["scaling"]
    base_cfg = {k: cfg[k] for k in ("published_series", "core", "scaling", "windows")}
    config_hashes = [
        trial_log.compute_config_hash({**base_cfg, "combination": c, "sharpe_haircut": h})
        for c, h in zip(results["combination"], results["sharpe_haircut"])
    ]
    trial_ids = assign_trial_ids(results, cfg, config_hashes, existing)
    records = []
    for row, cfg_hash, trial_id in zip(results.itertuples(index=False), config_hashes, trial_ids):
        is_base = row.sharpe_haircut == cfg["gross_series_sharpe_haircut"]
        records.append(
            trial_log.build_trial_record(
                trial_id=trial_id,
                timestamp_utc=timestamp,
                ticket=cfg["ticket"],
                phase=cfg["phase"],
                window=row.window,
                strategy_id=f"b0_{row.combination}" + ("" if is_base else "__zero_haircut"),
                category="diagnostic" if is_base else "sensitivity",
                config_hash=cfg_hash,
                cost_bps=cfg["core"]["cost_bps"],
                execution_lag_days=0,
                no_trade_band_l1=0.0,
                parameter_notes=(
                    f"b0_feasibility:published monthly index returns;target_vol={scaling['target_vol']};"
                    f"lookback={scaling['lookback_months']}m;core_spread={scaling['financing_spread']};"
                    f"sharpe_haircut={row.sharpe_haircut};cost_bps applies to the 60/40 core leg only;"
                    "lag 0 = month-end factor returns as published;"
                    "daily_sharpe/cvar/turnover not available for monthly index data"
                ),
                net_cagr=row.net_cagr,
                ann_vol=row.ann_vol,
                cash_excess_sharpe=row.sharpe,
                daily_sharpe_excess=float("nan"),
                max_drawdown=row.max_drawdown,
                cvar_5pct=float("nan"),
                avg_turnover=float("nan"),
            )
        )
    return records


def refresh_deflated_sharpe_summary(timestamp: str) -> pd.DataFrame:
    """Recompute the Phase 3 DSR table and trial counts so N matches the enlarged unified trial log.

    Reuses the sensitivity script's own DSR function. Rows without a daily Sharpe (such
    as B0's monthly trials) raise N but do not enter the cross-trial Sharpe variance.
    """

    spec = importlib.util.spec_from_file_location("phase3_sensitivity", SENSITIVITY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cash_by_window = {
        win: experiment_io.load_window_market_data(BacktestConfig.from_yaml(meta["config_path"]))[1]
        for win, meta in module.WINDOWS_META.items()
    }
    full_log = pd.read_csv(UNIFIED_TRIAL_LOGS[1][0], float_precision="round_trip")
    dsr = module.run_deflated_sharpe_summary(module.DEFAULT_PHASE3_DIR, cash_by_window, full_log)
    dsr.to_csv(SENSITIVITY_DIR / "deflated_sharpe_summary.csv", index=False)

    meta_path = SENSITIVITY_DIR / "sensitivity_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    counts = full_log.groupby("phase").size()
    meta["trial_counts"]["total_trials"] = int(len(full_log))
    for phase, n in counts.items():
        meta["trial_counts"][f"{phase}_trials"] = int(n)
    for window, n in full_log.groupby("window").size().items():
        if f"trials_{window}" in meta["trial_counts"]:
            meta["trial_counts"][f"trials_{window}"] = int(n)
    meta["output_row_counts"]["full_trial_log.csv"] = int(len(full_log))
    meta["dsr_refreshed"] = {"timestamp_utc": timestamp, "by": "#12 B0 feasibility bound", "n_trials": int(len(full_log))}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return dsr


def run_b0(config_path: Path, output_dir: Path, update_trial_logs: bool = True) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    pub = cfg["published_series"]
    pub_dir = PROJECT_ROOT / pub["directory"]
    manifest = verify_published_files(pub_dir)

    gross = {
        key: fb.load_aqr_factor(pub_dir / pub[key]["file"], sheet=pub[key]["sheet"], column=pub[key]["column"])
        for key in ("trend", "carry")
    }
    rf = monthly_compound(pd.read_parquet(FROZEN_TBILL)["cash_return"])
    core_total = static_core_monthly(pd.read_parquet(FROZEN_ETF), cfg["core"]["weights"], cfg["core"]["cost_bps"])
    core_excess = (core_total - rf.reindex(core_total.index)).dropna()

    # Validate the rebuilt core against the frozen daily static_60_40 series (full months only).
    validation, frozen_iv = {}, {}
    for window, bounds in cfg["windows"].items():
        daily_path = PROJECT_ROOT / FROZEN_DAILY_NET.format(window=bounds["frozen_daily"])
        daily = pd.read_csv(daily_path, index_col=0, parse_dates=True)
        frozen_core = full_months_only(daily["static_60_40"])
        rebuilt = core_total.reindex(frozen_core.index)
        validation[window] = {
            "months": int(len(frozen_core)),
            "correlation": float(frozen_core.corr(rebuilt)),
            "ann_return_gap_rebuilt_minus_frozen": float((rebuilt.mean() - frozen_core.mean()) * fb.MONTHS_PER_YEAR),
        }
        frozen_iv[window] = full_months_only(daily["always_eligible_capped_iv"]) - rf

    base_haircut, zero_haircut = cfg["gross_series_sharpe_haircut"], cfg["sensitivity_sharpe_haircut"]
    streams, combos, base = run_haircut_case(gross, core_excess, rf, cfg, base_haircut)
    _, _, zero = run_haircut_case(gross, core_excess, rf, cfg, zero_haircut)
    results = pd.concat([base, zero], ignore_index=True)

    stop = cfg["stop_rule"]
    rule = dict(required_sharpe=stop["required_sharpe"], drawdown_limit=stop["max_drawdown_limit"])
    verdict = fb.apply_stop_rule(base, **rule)
    zero_verdict = fb.apply_stop_rule(zero, **rule)

    panels = {
        window: window_slice(
            pd.concat(
                {
                    "trend_gross": gross["trend"],
                    "trend_net": streams["trend"],
                    "carry_gross": gross["carry"],
                    "carry_net": streams["carry"],
                    "core_60_40": core_excess,
                    "capped_iv_frozen": frozen_iv[window],
                },
                axis=1,
            ),
            bounds,
        )
        for window, bounds in cfg["windows"].items()
    }
    stats = stream_statistics(panels)
    corr_cols = ["trend_gross", "carry_gross", "core_60_40", "capped_iv_frozen"]
    correlations = pd.concat(
        [panel[corr_cols].dropna().corr().assign(window=window) for window, panel in panels.items()]
    ).rename_axis("stream")
    required = required_sharpe_table(rf, cfg)

    output_dir.mkdir(parents=True, exist_ok=True)
    required.to_csv(output_dir / "required_sharpe.csv", index=False)
    stats.to_csv(output_dir / "stream_stats.csv", index=False)
    correlations.to_csv(output_dir / "correlations.csv")
    results.to_csv(output_dir / "combination_results.csv", index=False)
    pd.concat({name: df["excess"] for name, df in combos.items()}, axis=1).to_csv(
        output_dir / "combination_monthly_excess_returns.csv", index_label="month"
    )

    timestamp = trial_log.utc_now_iso()
    existing = pd.read_csv(UNIFIED_TRIAL_LOGS[1][0]) if UNIFIED_TRIAL_LOGS[1][0].exists() else pd.DataFrame(
        columns=list(trial_log.TRIAL_LOG_COLUMNS)
    )
    records = trial_records(results, cfg, timestamp, existing)
    if update_trial_logs:
        for csv_path, jsonl_path in UNIFIED_TRIAL_LOGS:
            trial_log.upsert_trials(records, csv_path, jsonl_path)
        refresh_deflated_sharpe_summary(timestamp)

    metadata = {
        "ticket": cfg["ticket"],
        "run_timestamp_utc": timestamp,
        "config": config_path.relative_to(PROJECT_ROOT).as_posix(),
        "config_hash": trial_log.compute_config_hash(cfg),
        "published_files": manifest["files"],
        "core_rebuild_validation": validation,
        "verdict_base_haircut": verdict,
        "verdict_zero_haircut_sensitivity": zero_verdict,
        "trial_accounting": {
            "budget_trials": len(cfg["combinations"]),
            "logged_rows_diagnostic": int(len(base)),
            "logged_rows_zero_haircut_sensitivity": int(len(zero)),
            "dsr_counts_every_logged_row": True,
        },
        "notes": "Monthly drawdowns understate daily drawdowns; passing B0 is necessary, not sufficient.",
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {"required": required, "stats": stats, "correlations": correlations, "results": results, **metadata}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the B0 mandate feasibility bound (issue #12).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--skip-trial-log", action="store_true", help="Do not touch the unified trial logs or DSR table.")
    args = parser.parse_args()

    res = run_b0(args.config.resolve(), args.output_dir, update_trial_logs=not args.skip_trial_log)
    pd.set_option("display.width", 200)
    for key in ("required", "stats", "correlations", "results"):
        print(res[key].round(4).to_string())
    print("core rebuild validation:", json.dumps(res["core_rebuild_validation"], indent=1))
    print("VERDICT (base haircut):", res["verdict_base_haircut"])
    print("VERDICT (zero haircut):", res["verdict_zero_haircut_sensitivity"])


if __name__ == "__main__":
    main()
