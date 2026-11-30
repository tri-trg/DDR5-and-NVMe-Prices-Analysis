# Project Decisions & Methodological Log

This document records key technical, data cleaning, and modeling decisions made during the analysis of the DDR5 and NVMe Prices dataset (July 21 – August 18, 2026).

---

## 1. Environment & Data Ingestion

| ID | Date | Owner | Decision | Rationale & Impact |
| :--- | :--- | :--- | :--- | :--- |
| **D-01** | 2026-10-21 | Minh Trí | Standardize environment on Python 3.11 via Conda (`environment.yml`) and verify raw data via `src/fetch_data.py`. | Ensures cross-platform reproducibility across Windows/macOS/Linux and guarantees raw CSV integrity (`SHA-256: 9fb8f539...`) before running pipelines. |
| **D-02** | 2026-10-21 | Team | Retain 10 core columns out of 16 raw columns for downstream analysis. | Drops redundant scraper metadata/URL fields that carry no analytical signal, reducing memory overhead across 127,843 rows. |

---

## 2. Data Cleaning & Filtering Rules (`src/cleaning.py`)

| ID | Date | Owner | Issue / Anomaly | Decision | Affected Rows / Impact |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **D-03** | TBD | Chung Nguyên / Minh Trí | Unresolved capacity values (`0.0000`) in raw dataset. | Attempt regex extraction from product title via `src/parse_titles.py`; exclude remaining unresolved rows from unit-price (`USD/GB`, `USD/TB`) calculations. | 4,357 raw rows initially flagged with `0.0000` capacity. |
| **D-04** | TBD | Chung Nguyên / Minh Trí | Non-component hardware (laptops / mini-PCs) misclassified under `ddr5_memory`. | Filter out full-system listings using keyword exclusion rules in `src/cleaning.py` and `src/parse_titles.py`. | 17 identified rows removed to prevent extreme right-skew in DDR5 price distributions. |
| **D-05** | 2026-11-05 | Đức Khải | Extreme price outliers and confounder imbalance in 32 GB DDR5 cohorts (Q5). | Exclude 17 system-noise and 11 NAS-noise rows; evaluate outlier filter sensitivity (IQR 1.5×, IQR 3.0×, Z-score ≤ 3) and product-level median aggregation alongside stratified/brand-matched comparisons (`2x16 GB` vs `1x32 GB`). | Documented in `notebooks/02_q5_kit_comparison_clean.ipynb`. |
| **D-09** | 2026-11-09 | Minh Trí | Q4 day-to-day volatility cohort definition. | Collapse duplicate observations to a daily median, then calculate within-product × ZIP standard deviation and coefficient of variation; require at least three observed dates and exclude flagged complete-system/NAS rows. | 8,735 cohorts remain (1,335 DDR5 and 7,400 NVMe). DDR5's median standard deviation is $4.74 versus effectively $0 for NVMe; results are descriptive for the 29-day snapshot. |

---

## 3. Feature Engineering, External Data & Modeling

| ID | Date | Owner | Component | Decision | Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **D-06** | 2026-10-31 | Minh Trí | Q3: ZIP income vs. component prices | Use 2024 ACS 5-Year B19013 median household income and published MOE by five-digit ZCTA; match to price `geography_id` as text. Compare income with the geometric mean of same-title/same-date ZIP price ratios, separately for DDR5 and NVMe. | Prices are location-specific (team confirmed). Treat ZCTA as an approximation of USPS ZIP; only 12 markets support descriptive inference. Income estimates are 2020–2024 in 2024 dollars. ACS values retrieved from the Census Reporter API; MOE is shown but not propagated into association intervals. Analysis and sensitivity checks are in `notebooks/02_q3_income_prices.ipynb`. |
| **D-07** | TBD | Chung Nguyên | Temporal Cohort Windowing (Q2) | Compare first 7 days (July 21–27, 2026) vs. last 7 days (August 12–18, 2026) using median prices. | Mitigates day-of-week scraping noise and resists distortion from single-day promotional spikes. |
| **D-08** | 2026-11-09 | Đức Khải | Q6: ML target transformation, group splitting & leakage control | Train regression pipelines (`Ridge`, `HistGradientBoostingRegressor`) on $\log(\text{price\_amount})$ excluding `normalized_price_amount` and `price_per_unit_recomputed`. Split 80/20 via `GroupShuffleSplit` and tune via 5-fold `GroupKFold` grouped by `product_name` (902 train / 226 unseen test products). Map brandless titles to `GENERIC` and evaluate uncertainty via 1,000-resample product-level bootstrap CIs. | Prevents entity and target leakage across repeated daily/ZIP snapshots; log target stabilizes variance across capacities. Full pipeline, permutation importance, and ZIP/date ablation are in `notebooks/03_ml_question.ipynb`. |
| **D-10** | 2026-11-25 | Minh Trí | Original Kaggle dataset removed by publisher. | Migrate primary download source to Hugging Face (`tri-trg/ddr5-nvme-prices-2026`, CC0 1.0, same file). `src/fetch_data.py` updated: new `main()` streams from HF via `requests` with SHA-256 verification and manual-fallback message; original Kaggle downloader preserved as `_legacy_kaggle_main()` for reference. |
