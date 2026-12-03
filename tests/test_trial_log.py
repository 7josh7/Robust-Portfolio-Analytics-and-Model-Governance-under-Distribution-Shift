"""Tests for unified trial-log persistence."""

from __future__ import annotations

import pandas as pd
import pytest

from src import trial_log


def _trial(trial_id: str, config_hash: str, sharpe: float) -> dict:
    return trial_log.build_trial_record(
        trial_id=trial_id,
        timestamp_utc="2026-12-02T00:00:00Z",
        ticket="#12",
        phase="b0_feasibility",
        window="2016_2025",
        strategy_id="b0_core_trend",
        category="diagnostic",
        config_hash=config_hash,
        cost_bps=5.0,
        execution_lag_days=0,
        no_trade_band_l1=0.0,
        parameter_notes="",
        net_cagr=0.05,
        ann_vol=0.10,
        cash_excess_sharpe=sharpe,
        daily_sharpe_excess=float("nan"),
        max_drawdown=-0.1,
        cvar_5pct=float("nan"),
        avg_turnover=float("nan"),
    )


def test_upsert_replaces_a_rerun_trial_and_keeps_every_other_trial(tmp_path):
    csv_path, jsonl_path = tmp_path / "trial_log.csv", tmp_path / "trial_log.jsonl"
    trial_log.save_trial_log([_trial("P3-0001", "a" * 16, 0.5)], csv_path, jsonl_path)

    trial_log.upsert_trials([_trial("B0-0001", "b" * 16, 0.7)], csv_path, jsonl_path)
    trial_log.upsert_trials([_trial("B0-0001", "b" * 16, 0.9)], csv_path, jsonl_path)  # same run again
    trial_log.upsert_trials([_trial("B0-0002", "c" * 16, 0.4)], csv_path, jsonl_path)  # changed config

    saved = pd.read_csv(csv_path)
    assert list(saved["trial_id"]) == ["P3-0001", "B0-0001", "B0-0002"]
    assert saved.loc[saved["trial_id"] == "B0-0001", "cash_excess_sharpe"].item() == pytest.approx(0.9)
    assert len(jsonl_path.read_text(encoding="utf-8").splitlines()) == 3


def test_upsert_leaves_untouched_rows_bit_identical(tmp_path):
    csv_path = tmp_path / "trial_log.csv"
    trial_log.save_trial_log([_trial("P3-0001", "a" * 16, 0.12345678901234567)], csv_path)
    before = csv_path.read_text(encoding="utf-8").splitlines()[1]

    trial_log.upsert_trials([_trial("B0-0001", "b" * 16, 0.7)], csv_path)

    assert csv_path.read_text(encoding="utf-8").splitlines()[1] == before
