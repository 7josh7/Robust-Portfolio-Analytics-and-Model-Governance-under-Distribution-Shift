# 2007–2025 Historical Dataset Snapshot Manifest

**Prepared by:** [`scripts/prepare_2007_2025_snapshot.py`](../../scripts/prepare_2007_2025_snapshot.py)  
**Verification status:** PASSED (`0` missing values, `0` non-positive prices, `0` unadjusted jump flags $\ge 25\%$)  
**Strategy evaluations run on 2007–2015 in this ticket:** **0**

---

## 1. File Artifacts & SHA-256 Integrity Checksums

| Artifact | Source & Convention | Date Range | Rows | SHA-256 Checksum |
| :--- | :--- | :--- | ---: | :--- |
| `data/prices_2007_2025.parquet` | `yfinance` (`auto_adjust=True`, split- & dividend-adjusted daily close USD) | `2007-04-11` to `2025-12-30` | 4,712 | `9e7904b96d407ba529598be96a021f2e6d7597bf020ff42d6ff3d62df27eb136` |
| `data/cash_returns_2007_2025.parquet` | FRED `DTB3` (3-month T-bill bank-discount yield converted to daily effective return via `src/data.py:discount_yield_to_daily_return`, aligned to price calendar) | `2007-04-11` to `2025-12-30` | 4,712 | `8c07c887eb06d45d262a313ff5746179a68e1b0972c37abab9b1be5bd5a910ad` |

- **Return panel:** `4,711` daily return observations from `2007-04-12` to `2025-12-30`.
- **Full-sample annualized T-bill return (`2007-04-11` to `2025-12-30`):** `1.4614%` (`0.014614`).

---

## 2. Universe Coverage & Inception-Date Verification

All 12 default ETFs (`src/data.py:DEFAULT_UNIVERSE`) were active by April 11, 2007 (`HYG` inception/first trading date), with `0` missing observations after each asset's first valid date:

| Ticker | First Valid Date (in 2007-04+ query) | Last Valid Date | Raw Observations | Missing After First | Full-Sample Ann. Vol |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `SPY` | `2007-04-02` | `2025-12-30` | 4,718 | 0 | 19.85% |
| `QQQ` | `2007-04-02` | `2025-12-30` | 4,718 | 0 | 22.34% |
| `IWM` | `2007-04-02` | `2025-12-30` | 4,718 | 0 | 24.89% |
| `EFA` | `2007-04-02` | `2025-12-30` | 4,718 | 0 | 21.80% |
| `EEM` | `2007-04-02` | `2025-12-30` | 4,718 | 0 | 28.00% |
| `TLT` | `2007-04-02` | `2025-12-30` | 4,718 | 0 | 15.27% |
| `IEF` | `2007-04-02` | `2025-12-30` | 4,718 | 0 | 7.01% |
| `LQD` | `2007-04-02` | `2025-12-30` | 4,718 | 0 | 8.92% |
| `HYG` | `2007-04-11` | `2025-12-30` | 4,712 | 0 | 11.01% |
| `GLD` | `2007-04-02` | `2025-12-30` | 4,718 | 0 | 17.49% |
| `DBC` | `2007-04-02` | `2025-12-30` | 4,718 | 0 | 19.13% |
| `VNQ` | `2007-04-02` | `2025-12-30` | 4,718 | 0 | 29.96% |

---

## 3. Reproducibility Command

To regenerate and verify the snapshot from scratch (requires network access and `yfinance`):

```bash
python scripts/prepare_2007_2025_snapshot.py --refresh
```
