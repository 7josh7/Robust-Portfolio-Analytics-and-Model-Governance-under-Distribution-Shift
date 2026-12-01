from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import BacktestConfig
from src.data import DEFAULT_UNIVERSE, load_or_download_tbill_series

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_DIR = REPO_ROOT / "data" / "frozen_2007_2025"
PRICES_PATH = FROZEN_DIR / "etf_prices_2003_2025.parquet"
TBILL_PATH = FROZEN_DIR / "tbill_daily_2003_2025.parquet"
MANIFEST_PATH = FROZEN_DIR / "manifest.json"
CONFIG_BASE_PATH = REPO_ROOT / "configs" / "base.yaml"
CONFIG_2016_2025_PATH = REPO_ROOT / "configs" / "frozen_2x2_2016_2025.yaml"
CONFIG_2007_2015_PATH = REPO_ROOT / "configs" / "frozen_2x2_2007_2015.yaml"
SPEC_PATH = REPO_ROOT / "docs" / "research" / "frozen_experiment_spec.md"
PHASE3_RESULTS_DIR = REPO_ROOT / "results" / "phase3_2x2"
EXPECTED_TICKERS = [*DEFAULT_UNIVERSE, "SHY", "BIL"]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_frozen_dataset_files_and_manifest_checksums() -> None:
    assert PRICES_PATH.exists(), f"Missing frozen ETF price snapshot: {PRICES_PATH}"
    assert TBILL_PATH.exists(), f"Missing frozen T-bill snapshot: {TBILL_PATH}"
    assert MANIFEST_PATH.exists(), f"Missing frozen manifest: {MANIFEST_PATH}"

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest["files"]

    assert files["etf_prices_2003_2025.parquet"]["sha256"] == _sha256_file(PRICES_PATH)
    assert files["tbill_daily_2003_2025.parquet"]["sha256"] == _sha256_file(TBILL_PATH)
    assert manifest["download_timestamp_utc"]
    assert "provenance" in manifest
    assert "jump_and_outlier_audit" in manifest
    assert "tbill_vs_bil_crosscheck" in manifest
    assert "reconciliation_vs_raw_prices" in manifest


def test_frozen_etf_prices_coverage_inception_and_missingness() -> None:
    prices = pd.read_parquet(PRICES_PATH)
    prices.index = pd.to_datetime(prices.index)

    assert prices.index.is_monotonic_increasing
    assert not prices.index.has_duplicates
    assert list(prices.columns) == EXPECTED_TICKERS
    assert prices.index.min() <= pd.Timestamp("2003-01-03")
    assert prices.index.max() >= pd.Timestamp("2025-12-30")

    for ticker in DEFAULT_UNIVERSE:
        first_valid = prices[ticker].first_valid_index()
        assert first_valid is not None
        assert first_valid <= pd.Timestamp("2007-04-11"), (
            f"{ticker} inception {first_valid} is after 2007-04-11"
        )
        post_inception = prices.loc[first_valid:, ticker]
        missing_frac = float(post_inception.isna().mean())
        assert missing_frac <= 0.01, f"{ticker} post-inception missingness {missing_frac:.4f} > 0.01"
        assert (post_inception.dropna() > 0.0).all()

    for extra_ticker in ("SHY", "BIL"):
        first_valid = prices[extra_ticker].first_valid_index()
        assert first_valid is not None
        post_inception = prices.loc[first_valid:, extra_ticker]
        assert float(post_inception.isna().mean()) <= 0.01

    # Younger ETFs must preserve NaNs prior to inception (no backfilling)
    assert prices.loc[prices.index < pd.Timestamp("2007-04-11"), "HYG"].isna().all()
    assert prices.loc[prices.index < pd.Timestamp("2007-05-30"), "BIL"].isna().all()


def test_frozen_tbill_series_integrity_and_bil_tracking() -> None:
    tbill = pd.read_parquet(TBILL_PATH)
    tbill.index = pd.to_datetime(tbill.index)
    prices = pd.read_parquet(PRICES_PATH)
    prices.index = pd.to_datetime(prices.index)

    assert list(tbill.columns) == ["discount_yield_pct", "cash_return", "source"]
    assert tbill.index.equals(prices.index)
    assert not tbill["discount_yield_pct"].isna().any()
    assert not tbill["cash_return"].isna().any()
    assert not tbill["source"].isna().any()

    # Realistic yields and daily returns (March 2020 COVID flight-to-safety briefly dipped to -0.105%)
    assert float(tbill["discount_yield_pct"].min()) >= -0.20
    assert float(tbill["discount_yield_pct"].max()) <= 10.0
    assert float((tbill["discount_yield_pct"] >= 0.0).mean()) >= 0.99
    assert float(tbill["cash_return"].min()) >= -1e-4
    assert float(tbill["cash_return"].max()) <= 1e-3

    # Compatible with load_or_download_tbill_series reading column 0 as discount yield %
    loaded = load_or_download_tbill_series(TBILL_PATH, series_id="DTB3", start="2003-01-01", end="2025-12-31")
    pd.testing.assert_series_equal(
        loaded.rename("discount_yield_pct"),
        tbill["discount_yield_pct"],
        atol=1e-12,
        rtol=1e-12,
    )

    # Cross-check compounded cash_return against BIL ETF total return over 2007-06-01..2025-12-30
    bil_ret = prices["BIL"].pct_change().loc["2007-06-01":"2025-12-30"].dropna()
    cash_aligned = tbill["cash_return"].reindex(bil_ret.index).dropna()
    common = bil_ret.index.intersection(cash_aligned.index)
    bil_cagr = float((1.0 + bil_ret.loc[common]).prod() ** (252.0 / len(common)) - 1.0)
    cash_cagr = float((1.0 + cash_aligned.loc[common]).prod() ** (252.0 / len(common)) - 1.0)
    spread_bps = (cash_cagr - bil_cagr) * 10_000.0
    # T-bill gross yield should exceed BIL net-of-fee return by roughly BIL's ~14 bps expense ratio (allow 0..40 bps)
    assert 0.0 <= spread_bps <= 40.0, f"Unexpected T-bill vs BIL spread: {spread_bps:.2f} bps/yr"


def test_frozen_yaml_configs_load_and_match_protocol() -> None:
    assert CONFIG_2016_2025_PATH.exists(), f"Missing {CONFIG_2016_2025_PATH}"
    assert CONFIG_2007_2015_PATH.exists(), f"Missing {CONFIG_2007_2015_PATH}"

    base_cfg = BacktestConfig.from_yaml(CONFIG_BASE_PATH)
    cfg_dev = BacktestConfig.from_yaml(CONFIG_2016_2025_PATH)
    cfg_stress = BacktestConfig.from_yaml(CONFIG_2007_2015_PATH)

    assert cfg_dev.start_date == "2012-01-01"
    assert cfg_dev.end_date == "2025-12-31"
    assert cfg_stress.start_date == "2003-01-01"
    assert cfg_stress.end_date == "2015-12-31"

    for cfg in (cfg_dev, cfg_stress):
        assert cfg.raw_data_path == "data/frozen_2007_2025/etf_prices_2003_2025.parquet"
        assert cfg.cash_data_path == "data/frozen_2007_2025/tbill_daily_2003_2025.parquet"
        assert cfg.train_window == 756
        assert cfg.val_window == 252
        assert cfg.rebalance_freq == 21
        assert cfg.bounds == (0.0, 0.25)
        assert cfg.sample_mv_upper_bound == 0.25
        assert cfg.cap_inverse_vol is True
        assert cfg.no_trade_band_l1 == 0.0
        assert cfg.full_rebalance_band_l1 == 0.0
        assert cfg.execution_mode == "realistic"
        assert cfg.drift_weights is True
        assert cfg.execution_lag_days == 1
        assert cfg.allow_cash_sleeve is True
        assert cfg.transaction_cost_bps == 5.0
        assert cfg.point_in_time_universe is True
        assert cfg.min_asset_history_days == 504
        assert cfg.refresh_data is False

        # Exact DRMV grids match configs/base.yaml
        assert cfg.drmv_target_method == base_cfg.drmv_target_method
        assert cfg.drmv_target_scale == base_cfg.drmv_target_scale
        assert cfg.drmv_alpha_bar_rule == base_cfg.drmv_alpha_bar_rule
        assert cfg.drmv_p_norm == base_cfg.drmv_p_norm
        assert cfg.drmv_calibration_mode == base_cfg.drmv_calibration_mode
        assert cfg.drmv_objective_mode == base_cfg.drmv_objective_mode
        assert cfg.drmv_alpha_bar_scale_grid == base_cfg.drmv_alpha_bar_scale_grid
        assert cfg.drmv_paper_reference_alpha_bar_scale_grid == base_cfg.drmv_paper_reference_alpha_bar_scale_grid
        assert cfg.drmv_delta_grid == base_cfg.drmv_delta_grid
        assert cfg.drmv_covariance_methods == base_cfg.drmv_covariance_methods

    # Only start_date and end_date may differ between the two frozen window configs
    dev_dict = cfg_dev.to_dict()
    stress_dict = cfg_stress.to_dict()
    differing_keys = {k for k in dev_dict if dev_dict[k] != stress_dict[k]}
    assert differing_keys == {"start_date", "end_date"}


def test_frozen_experiment_spec_contains_all_required_sections_and_schemas() -> None:
    assert SPEC_PATH.exists(), f"Missing frozen experiment spec: {SPEC_PATH}"
    text = SPEC_PATH.read_text(encoding="utf-8")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    required_tokens = [
        # Hypotheses & mandate
        "H_1",
        "H_2",
        "H_3",
        "10%",
        "15%",
        "20%",
        # Exact 2x2 strategy IDs
        "always_eligible_capped_iv",
        "always_eligible_drmv",
        "trend_12m_capped_iv",
        "trend_12m_drmv",
        # Exact external benchmark IDs
        "cash_tbill",
        "equal_weight",
        "shrinkage_min_var",
        "static_60_40",
        # Core signal, budget, cap, and execution rules
        "252",
        "0.25",
        "no_trade_band_l1",
        "min_asset_history_days",
        "out-of-regime",
        "2011",
        # Stress windows
        "2008",
        "2018",
        "2020",
        "2022",
        # Bootstrap & DSR protocol
        "n_boot=2000",
        "avg_block=21.0",
        "seed=7",
        "Jobson-Korkie-Memmel",
        "Deflated Sharpe Ratio",
        # Exact 19-column trial_log schema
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
        "parameter_notes",
        "net_cagr",
        "ann_vol",
        "cash_excess_sharpe",
        "daily_sharpe_excess",
        "max_drawdown",
        "cvar_5pct",
        "avg_turnover",
        # Exact dataset SHA-256 provenance from manifest.json
        manifest["files"]["etf_prices_2003_2025.parquet"]["sha256"],
        manifest["files"]["tbill_daily_2003_2025.parquet"]["sha256"],
    ]

    missing = [token for token in required_tokens if token not in text]
    assert not missing, f"frozen_experiment_spec.md is missing required entries: {missing}"


def test_guardrail_2007_2015_results_logged_with_verified_manifest() -> None:
    if not PHASE3_RESULTS_DIR.exists():
        return
    eval_2007_files = [
        p for p in PHASE3_RESULTS_DIR.rglob("*")
        if p.is_file() and "2007" in p.name
    ]
    if not eval_2007_files:
        return

    trial_log_path = PHASE3_RESULTS_DIR / "trial_log.csv"
    metadata_path = PHASE3_RESULTS_DIR / "run_metadata.json"
    assert trial_log_path.exists(), (
        "Governance violation: 2007-2015 results exist without results/phase3_2x2/trial_log.csv"
    )
    assert metadata_path.exists(), (
        "Governance violation: 2007-2015 results exist without results/phase3_2x2/run_metadata.json"
    )

    tlog = pd.read_csv(trial_log_path)
    windows = set(tlog["window"].astype(str))
    assert "2007_2015_apr" in windows, "Missing 2007_2015_apr entries in trial_log.csv"

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    verified = metadata.get("dataset_checksums_verified", {})
    for fname, file_meta in manifest["files"].items():
        assert verified.get(fname) == file_meta["sha256"], (
            f"run_metadata.json checksum for {fname} does not match frozen manifest.json"
        )


