# Phase 0 — Data Integrity & Provenance Audit (`research/Sandwich Part 2/`)

**Generated:** 2026-12-05 22:37 UTC via `src/audit_appwich_data.py` (Python + DuckDB, zero Excel involvement)  
**Verdict:** **DO NOT USE FULL 10-STORE `Item_on_receipt.csv` UNMODIFIED** — confirmed Microsoft Excel row-limit truncation (`1,048,575` data rows = `2²⁰ − 1`), 3 stores completely missing line items, 169,946 exact duplicate item rows, and partial receipt-to-item financial reconciliation.

---

## 1. Provenance & File Inventory

- **Identified Source:** `research/Sandwich Part 2/` is the **AppWich** multi-store US sandwich-chain POS teaching dataset (2012–2013, anonymized US store/county names such as *Power City*, *Littletown*, *Appleton County*, currency **USD `$`**). It is **not** the January 2026 Indonesian F&B Mendeley dataset (`53,820` transactions, 3 outlets, 2025).
- **Raw File Counts & Checksums:**

| File | Size (bytes) | Raw Lines | Data Rows | SHA-256 (prefix) |
| --- | ---: | ---: | ---: | --- |
| `SA1_AppWichStoreAttributes.csv` | 1,427 | 11 | **10** | `11e5f84e646c6fd6` |
| `Menu_item.csv` | 30,308 | 561 | **560** | `c727a88ae67e1632` |
| `Receipt.csv` | 71,402,680 | 575,508 | **575,507** | `3137193ddf7b42ac` |
| `Item_on_receipt.csv` | 59,225,253 | 1,048,576 | **1,048,575** | `301d6044e26d119c` |
| `Payment.csv` | 23,593,259 | 580,454 | **580,453** | `706173a2eaa6cf47` |

> **Critical Truncation Proof:** `Item_on_receipt.csv` contains **exactly `1,048,576` lines (`1,048,575` data rows = `2²⁰ − 1`)**, the exact Microsoft Excel `.xlsx` worksheet row cap. This confirms upstream truncation during an Excel export/save.

---

## 2. Store Coverage, Date Range & Truncation Impact

- **Overall Receipt Coverage:** `390,273 / 575,507` receipts (**67.81%**) have at least one line item in `Item_on_receipt.csv`.
- **Unmatched Receipts:** `185,234` (**32.19%**) have zero matching line items.
- **Orphaned Line Items:** `0` (every `Receipt_ID` in `Item_on_receipt.csv` exists in `Receipt.csv`).

| Store_Num | Store_Name | Total Receipts | Matched Receipts | Unmatched | Match % | Date Range |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 2 | Power City FreeStand | 102,148 | 97,250 | 4,898 | 95.20% | 2012-04-01 to 2013-03-24 |
| 5 | West Power StripMall | 40,681 | 38,084 | 2,597 | 93.62% | 2012-04-01 to 2013-03-24 |
| 7 | Power City StripMall | 65,959 | 62,462 | 3,497 | 94.70% | 2012-04-01 to 2013-03-24 |
| 9 | Littletown StripMall | 54,871 | 34,586 | 20,285 | 63.03% **(PARTIAL)** | 2012-04-01 to 2013-03-24 |
| 11 | River City StripMall | 41,360 | 39,260 | 2,100 | 94.92% | 2012-04-01 to 2013-03-24 |
| 14 | Rail City BigBox | 49,777 | 0 | 49,777 | 0.00% **(TRUNCATED 0%)** | 2012-04-01 to 2013-03-24 |
| 16 | Lake City StripMall | 57,499 | 55,249 | 2,250 | 96.09% | 2012-04-01 to 2013-03-24 |
| 19 | North Town StripMall | 65,560 | 63,382 | 2,178 | 96.68% | 2012-04-01 to 2013-03-24 |
| 23 | North Town BigBox | 52,562 | 0 | 52,562 | 0.00% **(TRUNCATED 0%)** | 2012-04-01 to 2013-03-24 |
| 24 | University Town BigBox | 45,090 | 0 | 45,090 | 0.00% **(TRUNCATED 0%)** | 2012-04-01 to 2013-03-24 |

- **Stores 14, 23, and 24 (all three BigBox locations)** have **0.0% line-item coverage** (`147,429` receipts completely missing from `Item_on_receipt.csv`).
- **Store 9 (Littletown StripMall)** is truncated across all 12 months at **63.03%** coverage (`20,285` receipts missing line items).
- **Stores 2, 5, 7, 11, 16, and 19** have **93.62%–96.68%** coverage (3.3%–6.4% unmatched receipts remain even in these 6 stores).

---

## 3. Primary Keys, Duplicates & Missing Values

- `Receipt.csv`: `575,507` rows, `575,507` distinct `Receipt_ID` (**unique primary key, 0 duplicates**).
- `Menu_item.csv`: `560` rows, `560` distinct `Inv_Num` (**unique primary key, 0 duplicates**).
- `Item_on_receipt.csv`: `1,048,575` rows, `878,618` distinct `(Receipt_ID, Inv_Num)` pairs, and **`169,946` exact full-row duplicates** (16.21% of all rows!).
- **Unmapped `Inv_Num` values:** `497,836` item rows reference an `Inv_Num` absent from `Menu_item.csv`.
- **NULL Counts (non-zero columns only):**
  - `Receipt.csv`: `{'Server_Title': 57558, 'Cashier_Title': 57568, 'Discount_Type': 549773}`
  - `Item_on_receipt.csv`: `none (0 NULLs)`
  - `Menu_item.csv`: `{'Size': 422}`
  - `SA1_AppWichStoreAttributes.csv`: `{'Store_Minority_Clients': 5}`

---

## 4. Financial Reconciliation & Field Semantics

Evaluated on all `388,718` matched non-return receipts (`Return = 0`):

- **`Total == Sub_Total + Tax - Discount_Amt` (±$0.02):** `388,718 / 388,718` (**100.0000%** exact reconciliation).
- **`Cost_Total == Food_Cost * Count` (±$0.02):** `388,718 / 388,718` (**100.0000%** exact reconciliation).
- **`Sales_Total == Price * Count` (±$0.02):** `388,716 / 388,718` (**99.9995%** reconciliation).
- **`Receipt.Sub_Total == SUM(Item_on_receipt.Sales_Total)` (raw, before dedup):** `199,408 / 388,718` (**51.30%**) exact; `156,688` have `Sub_Total < SUM(Sales_Total)` (inflated by exact duplicates and pre-discount combo pricing) and `32,622` have `Sub_Total > SUM(Sales_Total)`.
- **`Receipt.Sub_Total == SUM(Item_on_receipt.Sales_Total)` (after exact-row dedup):** `243,383 / 388,718` (**62.61%**) exact; `105,415` still have `Sub_Total < SUM(Sales_Total)` and `39,920` have `Sub_Total > SUM(Sales_Total)`.

### Field & Timestamp Semantics
- **`Return != 0`:** `2,357` receipts (`Sub_Total` range `$-360.0` to `$16.5`, mean `$-10.4`) representing refunds/returns.
- **Negative / zero `Price` lines:** `4,658` negative-price rows (coupons/adjustments such as `$1 OFF PREMIUM SUB`, many with unmapped `Inv_Num`) and `315` zero-price rows.
- **Currency:** **USD (`$`)** (evidenced by US states/counties, `$1 OFF` menu descriptions, and US sales tax).
- **Timestamps:** `Date` covers `2012-04-01` through `2013-03-24` (`MM/DD/YY`); `Start_Time` and `End_Time` are local store wall-clock `H:MM` / `HH:MM` (no timezone offset).
- **PII Note:** `Receipt.csv` contains real-looking employee names in `Server_Name` and `Cashier_Name`; these must be dropped on ingest.

---

## 5. Recommendations Before Running Any v2 External-Validation Benchmark

1. **Do NOT benchmark all 10 stores on `Item_on_receipt.csv`:** Stores `14, 23, 24` have 0% line items and Store `9` is truncated at 63%—any product, margin, or item-level revenue comparison across those stores would be scientifically invalid.
2. **Option A (Recommended for clean real-world validation):** Download the untruncated **January 2026 Mendeley F&B dataset** (`53,820` transactions, 3 outlets, 96 products, 2025) and run this same Phase 0 audit script on it before benchmarking.
3. **Option B (If using AppWich as a secondary stress-test):**
   - Restrict item-level analysis strictly to the **6 complete-range stores `{2, 5, 7, 11, 16, 19}`** and **only receipts with reconciled line items** (or separate receipt-level revenue from item-level product/margin tables explicitly), and document the `169,946` exact-row duplicates and upstream Excel truncation transparently in the report.

---

## 6. Part 2 — Final Dataset Audit (`Sandwich Analytics` 25-Location Export, Used in v2)

Following the truncation finding in Part 1, v2 experiments switched to the untruncated 25-location export (`research/Sandwich Analytics Transactional, Socioeconomic, and Weather Data for 25 United States Based Quick Serve Sandwich Locations/`).

### Raw File Inventory & Checksums (No Excel Row-Limit Truncation)

| File | Size (bytes) | Raw Lines | Data Rows | SHA-256 (prefix) |
| --- | ---: | ---: | ---: | --- |
| `E8_Attributes.csv` | 4,118 | 26 | **25** | `7bf8d810d418c819` |
| `E4_Menu_Items.csv` | 32,798 | 561 | **560** | `e959d5dea0bb82a2` |
| `E1_Receipts.csv` | 1,431,742,628 | 9,499,779 | **9,499,778** | `e6786af937278649` |
| `E3_Item_on_Receipt.csv` | 1,244,148,236 | 20,346,153 | **20,346,152** | `5685131c6d637915` |

### 2012 Stores `0–9` Cohort Reconciliation & Exact Denominators

- **Inclusion Scope:** Calendar year `2012-01-01` to `2012-12-31`, **Stores `0–9`** (the 10 stores with 93.2%–96.4% receipt-to-item coverage; Stores `10–24` were excluded due to 0%–27% item export coverage in 2012).
- **Cohort Receipts (`E1_Receipts.csv`):** `696,738` raw receipts − `3,929` returned receipts (`Return = True`) = **`692,809` non-return orders** loaded into `orders`.
- **Item-Matched Orders (`orders INNER JOIN order_items`):** **`659,628` orders (95.21%)** have matching positive-price line items; **`33,181` (4.79%)** non-return receipts have no matching positive-price item lines in `E3_Item_on_Receipt.csv`. This explains the exact difference between total `orders` rows (`692,809`) and item-joined order totals (`659,628`) displayed by revenue and store-comparison tools.
- **Line Items (`E3_Item_on_Receipt.csv`):** `1,446,386` cohort item lines, **0 exact full-row duplicates**, `627` non-positive price/coupon lines excluded → **`1,445,759` clean item lines** aggregated into `order_items` across **310 menu items** (with unmapped `Inv_Num` IDs labelled `Item <Inv_Num>` rather than dropped).
- **Receipt-to-Item Subtotal Reconciliation:** `412,848 / 659,628` (**62.59%**) match `Receipt.Sub_Total == SUM(Sales_Total)` within ±$0.02 (remaining differences reflect POS combo/coupon pricing). Benchmark answers are validated against this processed DuckDB cohort rather than claiming complete historical accounting records.
- **PII Handling:** Employee names (`Server_Name`, `Cashier_Name`) are excluded during ETL; zero PII is stored in `data/processed/appwich.duckdb`.
