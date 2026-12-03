"""Structured trial-logging utilities for multiple-testing governance (DSR / Arnott et al. 2019).

Implements the exact 19-column schema locked in
``docs/research/frozen_experiment_spec.md`` (Section 6), plus config hashing,
CSV/JSONL persistence, and deterministic backfilling of audited Phase 1 trials
from ``results/phase1_audit/``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TRIAL_LOG_COLUMNS: tuple[str, ...] = (
    "trial_id",
    "timestamp_utc",
    "ticket",
    "phase",
    "window",
    "strategy_id",
    "category",
    "config_hash",
    "cost_bps",
    "execution_lag_days",
    "no_trade_band_l1",
    "parameter_notes",
    "net_cagr",
    "ann_vol",
    "cash_excess_sharpe",
    "daily_sharpe_excess",
    "max_drawdown",
    "cvar_5pct",
    "avg_turnover",
)

ALLOWED_CATEGORIES: frozenset[str] = frozenset(
    {"core_2x2", "benchmark", "sensitivity", "diagnostic"}
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_for_json(obj: Any) -> Any:
    if is_dataclass(obj):
        obj = asdict(obj)
    if isinstance(obj, dict):
        return {str(k): _normalize_for_json(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_json(item) for item in obj]
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def compute_config_hash(config: dict[str, Any] | object) -> str:
    """Return the first 16 hex chars of SHA-256 of the canonical serialized config JSON."""

    normalized = _normalize_for_json(config)
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _to_float(value: Any) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


@dataclass(slots=True)
class TrialRecord:
    """Typed 19-column trial-log record matching frozen_experiment_spec.md Section 6."""

    trial_id: str
    timestamp_utc: str
    ticket: str
    phase: str
    window: str
    strategy_id: str
    category: str
    config_hash: str
    cost_bps: float
    execution_lag_days: int
    no_trade_band_l1: float
    parameter_notes: str
    net_cagr: float
    ann_vol: float
    cash_excess_sharpe: float
    daily_sharpe_excess: float
    max_drawdown: float
    cvar_5pct: float
    avg_turnover: float

    def __post_init__(self) -> None:
        self.trial_id = str(self.trial_id)
        self.timestamp_utc = str(self.timestamp_utc)
        self.ticket = str(self.ticket)
        self.phase = str(self.phase)
        self.window = str(self.window)
        self.strategy_id = str(self.strategy_id)
        self.category = str(self.category)
        if self.category not in ALLOWED_CATEGORIES:
            raise ValueError(
                f"Invalid trial category '{self.category}'. Allowed values: {sorted(ALLOWED_CATEGORIES)}"
            )
        self.config_hash = str(self.config_hash)
        self.cost_bps = _to_float(self.cost_bps)
        self.execution_lag_days = int(self.execution_lag_days)
        self.no_trade_band_l1 = _to_float(self.no_trade_band_l1)
        self.parameter_notes = str(self.parameter_notes)
        self.net_cagr = _to_float(self.net_cagr)
        self.ann_vol = _to_float(self.ann_vol)
        self.cash_excess_sharpe = _to_float(self.cash_excess_sharpe)
        self.daily_sharpe_excess = _to_float(self.daily_sharpe_excess)
        self.max_drawdown = _to_float(self.max_drawdown)
        self.cvar_5pct = _to_float(self.cvar_5pct)
        self.avg_turnover = _to_float(self.avg_turnover)

    def to_dict(self) -> dict[str, Any]:
        return {col: getattr(self, col) for col in TRIAL_LOG_COLUMNS}


def validate_trial_record(record: dict[str, Any] | TrialRecord) -> dict[str, Any]:
    """Validate and order a single trial-log record against the 19-column schema."""

    if isinstance(record, TrialRecord):
        return record.to_dict()

    missing = [col for col in TRIAL_LOG_COLUMNS if col not in record]
    if missing:
        raise ValueError(f"Trial record is missing required columns: {missing}")

    return TrialRecord(**{col: record[col] for col in TRIAL_LOG_COLUMNS}).to_dict()


def build_trial_record(
    *,
    trial_id: str,
    ticket: str,
    phase: str,
    window: str,
    strategy_id: str,
    category: str,
    config_hash: str,
    cost_bps: float,
    execution_lag_days: int,
    no_trade_band_l1: float,
    parameter_notes: str,
    net_cagr: float,
    ann_vol: float,
    cash_excess_sharpe: float,
    daily_sharpe_excess: float,
    max_drawdown: float,
    cvar_5pct: float,
    avg_turnover: float,
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Construct and validate a single 19-column trial record."""

    return TrialRecord(
        trial_id=trial_id,
        timestamp_utc=timestamp_utc or utc_now_iso(),
        ticket=ticket,
        phase=phase,
        window=window,
        strategy_id=strategy_id,
        category=category,
        config_hash=config_hash,
        cost_bps=cost_bps,
        execution_lag_days=execution_lag_days,
        no_trade_band_l1=no_trade_band_l1,
        parameter_notes=parameter_notes,
        net_cagr=net_cagr,
        ann_vol=ann_vol,
        cash_excess_sharpe=cash_excess_sharpe,
        daily_sharpe_excess=daily_sharpe_excess,
        max_drawdown=max_drawdown,
        cvar_5pct=cvar_5pct,
        avg_turnover=avg_turnover,
    ).to_dict()


def records_to_dataframe(records: list[dict[str, Any] | TrialRecord] | pd.DataFrame) -> pd.DataFrame:
    """Validate records or a DataFrame and return a DataFrame with exact 19-column order."""

    if isinstance(records, pd.DataFrame):
        raw_list = records.to_dict(orient="records")
    else:
        raw_list = list(records)

    validated = [validate_trial_record(rec) for rec in raw_list]
    return pd.DataFrame(validated, columns=list(TRIAL_LOG_COLUMNS))


def save_trial_log(
    records: list[dict[str, Any]] | pd.DataFrame,
    csv_path: str | Path,
    jsonl_path: str | Path | None = None,
) -> pd.DataFrame:
    """Persist validated trial records to CSV (and optional mirrored JSONL)."""

    frame = records_to_dataframe(records)
    csv_out = Path(csv_path)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_out, index=False)

    if jsonl_path is not None:
        jsonl_out = Path(jsonl_path)
        jsonl_out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(_normalize_for_json(row), sort_keys=False, ensure_ascii=True)
            for row in frame.to_dict(orient="records")
        ]
        jsonl_out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    return frame


def append_trial_log(
    records: list[dict[str, Any]] | pd.DataFrame,
    csv_path: str | Path,
    jsonl_path: str | Path | None = None,
) -> pd.DataFrame:
    """Append validated trial records to an existing trial_log CSV/JSONL (creating if absent)."""

    new_frame = records_to_dataframe(records)
    csv_out = Path(csv_path)
    if csv_out.exists():
        existing = pd.read_csv(csv_out)
        existing = records_to_dataframe(existing)
        combined = pd.concat([existing, new_frame], ignore_index=True)
    else:
        combined = new_frame

    return save_trial_log(combined, csv_path=csv_out, jsonl_path=jsonl_path)


def upsert_trials(
    records: list[dict[str, Any]] | pd.DataFrame,
    csv_path: str | Path,
    jsonl_path: str | Path | None = None,
) -> pd.DataFrame:
    """Write ``records`` into a trial log, replacing rows with the same ``trial_id``.

    A rerun of the same trial replaces its row instead of double-counting it; every
    other row, including earlier runs of a changed configuration, is kept unchanged.
    """

    new_frame = records_to_dataframe(records)
    csv_out = Path(csv_path)
    if csv_out.exists():
        # round_trip keeps every float bit-identical, so untouched rows don't churn in diffs.
        # Empty notes must stay empty rather than becoming the string "nan".
        raw = pd.read_csv(csv_out, float_precision="round_trip", dtype={"parameter_notes": str})
        existing = records_to_dataframe(raw.fillna({"parameter_notes": ""}))
        existing = existing[~existing["trial_id"].isin(new_frame["trial_id"])]
        combined = pd.concat([existing, new_frame], ignore_index=True)
    else:
        combined = new_frame
    return save_trial_log(combined, csv_path=csv_out, jsonl_path=jsonl_path)


def backfill_phase1_audit_trials(
    phase1_dir: str | Path = "results/phase1_audit",
    timestamp_utc: str | None = None,
) -> pd.DataFrame:
    """Convert audited Phase 1 baseline & ablation evaluations into trial_log records.

    Includes every distinct backtested specification executed in Ticket #4 so
    multiple-testing diagnostics (DSR) count all prior 2016-2025 development
    trials alongside Phase 3 core and sensitivity runs.
    """

    base_dir = Path(phase1_dir)
    if not base_dir.exists():
        return pd.DataFrame(columns=list(TRIAL_LOG_COLUMNS))

    ts = timestamp_utc
    prov_path = base_dir / "data_provenance.json"
    if ts is None:
        if prov_path.exists():
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            ts = str(prov.get("generated_at_utc", utc_now_iso()))
        else:
            ts = utc_now_iso()

    rows: list[dict[str, Any]] = []
    seq = 0

    ablation_path = base_dir / "ablation_no_trade_band_and_cap.csv"
    if ablation_path.exists():
        ablation = pd.read_csv(ablation_path)
        # step3_drifted_band_off has identical returns to step4_full_realistic_1d_lag_cash_sharpe
        # (differing only in whether raw or cash-excess Sharpe was printed as headline), so log
        # step0, step1, step2, and step4 once each to avoid double-counting identical backtests.
        step_meta = {
            "step0_legacy": {"lag": 0, "band": 0.05, "notes": "phase1_ablation:legacy_undrifted_35pct_smv"},
            "step1_unified_25pct_cap": {"lag": 0, "band": 0.05, "notes": "phase1_ablation:legacy_unified_25pct_cap"},
            "step2_drifted_band_on": {"lag": 1, "band": 0.05, "notes": "phase1_ablation:realistic_drifted_band_on"},
            "step4_full_realistic_1d_lag_cash_sharpe": {
                "lag": 1,
                "band": 0.0,
                "notes": "phase1_ablation:realistic_equal_footing_band_off",
            },
        }
        for _, row in ablation.iterrows():
            step = str(row["step"])
            if step not in step_meta:
                continue
            meta = step_meta[step]
            seq += 1
            strat = str(row["strategy"])
            ce_sr = float(row.get("dated_cash_excess_sharpe", row.get("cash_excess_sharpe", np.nan)))
            daily_sr = ce_sr / np.sqrt(252.0) if np.isfinite(ce_sr) else np.nan
            cfg_hash = compute_config_hash(
                {
                    "phase": "phase1_audit",
                    "step": step,
                    "cost_bps": 5.0,
                    "execution_lag_days": meta["lag"],
                    "no_trade_band_l1": meta["band"],
                }
            )
            rows.append(
                build_trial_record(
                    trial_id=f"P1-2016_2025-{seq:04d}",
                    timestamp_utc=ts,
                    ticket="#4",
                    phase="phase1_audit",
                    window="2016_2025",
                    strategy_id=f"{strat}__{step}",
                    category="diagnostic",
                    config_hash=cfg_hash,
                    cost_bps=5.0,
                    execution_lag_days=int(meta["lag"]),
                    no_trade_band_l1=float(meta["band"]),
                    parameter_notes=str(meta["notes"]),
                    net_cagr=float(row["annualized_return"]),
                    ann_vol=float(row["annualized_volatility"]),
                    cash_excess_sharpe=ce_sr,
                    daily_sharpe_excess=daily_sr,
                    max_drawdown=float(row["max_drawdown"]),
                    cvar_5pct=float(row["cvar_5pct"]),
                    avg_turnover=float(row["average_turnover"]),
                )
            )

    static_path = base_dir / "static_spy_qqq_benchmark_comparison.csv"
    if static_path.exists():
        static_df = pd.read_csv(static_path)
        skip_dups = {"sample_mean_variance_legacy_35pct", "sample_mean_variance_audited_25pct"}
        for _, row in static_df.iterrows():
            port = str(row["portfolio"])
            mode = str(row["mode"])
            if port in skip_dups:
                continue
            seq += 1
            is_legacy = mode == "legacy"
            lag = 0 if is_legacy else 1
            band = 0.05 if is_legacy else 0.0
            ce_sr = float(row["cash_excess_sharpe"])
            daily_sr = ce_sr / np.sqrt(252.0) if np.isfinite(ce_sr) else np.nan
            cfg_hash = compute_config_hash(
                {
                    "phase": "phase1_audit",
                    "mode": mode,
                    "portfolio": port,
                    "cost_bps": 5.0,
                    "execution_lag_days": lag,
                    "no_trade_band_l1": band,
                }
            )
            rows.append(
                build_trial_record(
                    trial_id=f"P1-2016_2025-{seq:04d}",
                    timestamp_utc=ts,
                    ticket="#4",
                    phase="phase1_audit",
                    window="2016_2025",
                    strategy_id=f"{port}__{mode}",
                    category="benchmark" if port.startswith("static_") else "diagnostic",
                    config_hash=cfg_hash,
                    cost_bps=5.0,
                    execution_lag_days=lag,
                    no_trade_band_l1=band,
                    parameter_notes=f"phase1_static_comparison:{mode}",
                    net_cagr=float(row["annualized_return"]),
                    ann_vol=float(row["annualized_volatility"]),
                    cash_excess_sharpe=ce_sr,
                    daily_sharpe_excess=daily_sr,
                    max_drawdown=float(row["max_drawdown"]),
                    cvar_5pct=float(row["cvar_5pct"]),
                    avg_turnover=float(row["average_turnover"]),
                )
            )

    return records_to_dataframe(rows)
