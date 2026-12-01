from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READING_LOG_PATH = ROOT / "docs" / "research" / "phase2b_local_drive_reading_log.md"


def _read_log() -> str:
    assert READING_LOG_PATH.exists(), f"Missing reading log at {READING_LOG_PATH}"
    return READING_LOG_PATH.read_text(encoding="utf-8")


def test_reading_log_covers_all_six_shortlisted_works_with_verified_metadata() -> None:
    text = _read_log()

    expected_metadata_markers = [
        # 1a: Robert Carver
        "Robert Carver",
        "Systematic Trading",
        "2015",
        "Harriman House",
        "9780857194459",
        # 1b: Ernest Chan (BOTH 1st ed. 2008/2009 and 2nd ed. 2021)
        "Ernest P. Chan",
        "Quantitative Trading",
        "2009",
        "978-0-470-28488-9",
        "2021",
        "9781119800064",
        # 1c: GF Securities
        "广发证券",
        "大类资产配置体系：基于预期不确定性优化",
        "2017-02-13",
        "马普凡",
        "严佳炜",
        # 1d: Huatai Securities
        "华泰证券",
        "基于CSCV框架的回测过拟合概率",
        "2019-06-17",
        "林晓明",
        "陈烨",
        # 2a: Grinold & Kahn (Chinese 2nd ed.)
        "Grinold",
        "Kahn",
        "主动投资组合管理",
        "978-7-111-47472-2",
        "2014",
        # 2b: Bohai Securities CTA report
        "渤海证券",
        "初识量化趋势交易体系",
        "2016-12-29",
        "潘炳红",
    ]
    missing = [m for m in expected_metadata_markers if m not in text]
    assert not missing, f"Missing verified metadata markers in reading log: {missing}"


def test_reading_log_extracts_verified_methods_and_page_citations_for_all_six_works() -> None:
    text = _read_log()

    required_technical_citations = [
        # 1a: Carver (2015) exact rules & chapters/pages
        "Chapter 7",
        "Chapter 9",
        "Chapter 10",
        "Chapter 11",
        "Chapter 14",
        "Appendix D",
        "2.5",          # FDM / IDM cap
        "7.5%",         # Ch. 14 unlevered ETF achievable vol target (pp. 229-230)
        "position inertia",
        # 1b: Chan (2009 / 2021) backtest bias & execution checks
        "look-ahead bias",
        "survivorship bias",
        "data-snooping",
        "Example 3.6",
        "Example 3.7",
        "681",          # 2nd ed. p. 61 MinTRL for SR=1 -> true SR>=0
        "2,739",        # 2nd ed. p. 61 MinTRL for SR=1.5 -> true SR>=1
        "1%",           # Ch. 5 ADV order size cap (1e p. 87 / 2e p. 101)
        # 1c: GF Securities (2017) ellipsoidal chi-squared & activation rule
        "5.35",         # p. 29 chi^2_{0.50}(6)
        "pp. 28",       # pp. 28-30 uncertainty set formulation
        "p. 32",        # conditional activation rule
        "2014.1.1",     # empirical sample
        # 1d: Huatai (2019) CSCV procedure & empirical cases
        "12,870",       # C(16, 8)
        "50ETF",        # Case 3 dual-MA timing
        "XGBoost",      # Case 1 ML stock selection
        # 2a: Grinold & Kahn (2nd ed., 2014 trans.)
        "第6章",
        "第10章",
        "第14章",
        "第17章",
        "IR = IC",
        "16",           # Ch. 17 p. 651: 16 years needed for t=2 at IR=0.5
        # 2b: Bohai CTA (2016)
        "BOLL",
        "ATR",
        "MACD",
        "50%",          # max margin cap p. 7
        "2.5%",         # copper sub-strategy margin p. 7
    ]
    missing = [m for m in required_technical_citations if m.lower() not in text.lower()]
    assert not missing, f"Missing extracted method/citation markers: {missing}"


def test_reading_log_compares_huatai_cscv_against_bailey_et_al_2014() -> None:
    text = _read_log()

    required_cscv_comparison_markers = [
        "## 3.",
        "Bailey",
        "2014",
        "2017",
        "10.21314/JCF.2016.322",
        "stochastic dominance",
        "probability of loss",
        "performance degradation",
        "p. 7",
        "descending",
        "ascending",
    ]
    missing = [m for m in required_cscv_comparison_markers if m.lower() not in text.lower()]
    assert not missing, f"Missing Huatai vs. Bailey et al. comparison markers: {missing}"


def test_reading_log_evaluates_us_etf_transferability_across_cta_and_asset_allocation() -> None:
    text = _read_log()
    assert "## 4." in text, "Missing Section 4 transferability analysis"
    sec4 = text.split("## 4.", 1)[1].split("## 5.", 1)[0]

    required_transferability_markers = [
        "long-only",
        "margin",
        "QDII",
        "no leverage",
        "shorting",
        "1-day execution lag",
        "25%",
        "no_trade_band_l1",
        "Treasury bills",
        "10%",
        "Bohai",
        "GF Securities",
        "Carver",
        "Chan",
        "Grinold",
    ]
    missing = [m for m in required_transferability_markers if m.lower() not in sec4.lower()]
    assert not missing, f"Missing U.S. ETF transferability markers in Section 4: {missing}"


def test_reading_log_explicitly_logs_source_access_gaps() -> None:
    text = _read_log()
    assert "## 5." in text, "Missing Section 5 source access gaps log"
    sec5 = text.split("## 5.", 1)[1]

    required_gap_markers = [
        "source access gap",
        "0 extractable",
        "Grinold",
        "English",
        "raster",
        "GF Securities",
        "Bailey",
        "Bohai",
        "duplicate",
    ]
    missing = [m for m in required_gap_markers if m.lower() not in sec5.lower()]
    assert not missing, f"Missing explicit source access gap markers in Section 5: {missing}"




