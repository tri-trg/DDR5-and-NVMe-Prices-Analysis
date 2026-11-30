# DDR5 and NVMe Prices in 12 U.S. ZIP Markets Analysis (2026)

## Team Members

| Name | Owned Questions | General Tasks |
| :--- | :--- | :--- |
| Chung Nguyên | Q1, Q2 | General EDA, data cleaning (`src/cleaning.py`), slide framework |
| Minh Trí | Q3, Q4 | Repo setup, numerical EDA, Census data join, README |
| Đức Khải | Q5, Q6 | Categorical EDA, title parsing (`parse_titles.py`), ML pipeline |

## Dataset

* **Name:** DDR5 and NVMe Prices Raw Dataset (2026)
* **Original source:** CostInflation Team (Kaggle) — dataset removed from Kaggle in November 2026
* **Current source:** [tri-trg/ddr5-nvme-prices-2026 on Hugging Face](https://huggingface.co/datasets/tri-trg/ddr5-nvme-prices-2026) (CC0 1.0, same file)
* **License:** CC0 1.0

### Dataset Availability Notice

The original dataset was published on Kaggle by the CostInflation Team under a CC0 1.0 (public domain) license and was used as the data source for this project. In November 2026, the publisher removed the dataset from Kaggle, breaking the original download path in `src/fetch_data.py`.

We verified that our local copy is intact using the SHA-256 checksum embedded in the fetch script (`9fb8f539...`). Because the CC0 license permits unrestricted redistribution, we re-hosted the unmodified CSV on Hugging Face Datasets under [`tri-trg/ddr5-nvme-prices-2026`](https://huggingface.co/datasets/tri-trg/ddr5-nvme-prices-2026). The fetch script was updated to download from Hugging Face via a direct HTTPS request — no account or credentials required. The original Kaggle downloader is preserved in `src/fetch_data.py` as `_legacy_kaggle_main()` for reference. SHA-256 verification runs regardless of the download path, so integrity guarantees remain unchanged.
* **Timeframe:** July 21 – August 18, 2026 (29 days)
* **Methodology & Limitations:** The team confirms prices are location-specific. Limitations include 4,357 unresolved-capacity rows and 17 laptop/mini-PC rows mixed into DDR5. ZIP-level income is matched to Census ZCTAs, which approximate but are not identical to USPS ZIP Codes; Q3 displays ACS income margins of error but does not propagate them into association intervals.

## Research Questions

* **Q1 (Nguyên):** Brand premium/discount percentages per capacity unit (USD/GB for DDR5, USD/TB for NVMe), and rank stability.
* **Q2 (Nguyên):** Median price changes across product × ZIP cohorts between the first 7 days (July 21–27) and last 7 days (Aug 12–18).
* **Q3 (Trí):** Are higher-income ZIP markets associated with higher DDR5/NVMe prices? Uses 2024 ACS 5-year B19013 median household income and compares same-title/same-date relative prices across ZIP markets; analyzed separately for DDR5 and NVMe.
* **Q4 (Trí):** Day-to-day price volatility comparison between DDR5 and NVMe within the same ZIP codes.
* **Q5 (Khải):** Price differences between 2×16 GB kits and 1×32 GB single sticks for 32GB DDR5.
* **Q6 (Khải - ML):** Predicting listing prices of unseen products based on extracted attributes (capacity, brand, speed, form factor) with a target of `log(price_amount)`.

## Key Findings

* **Q3 (preliminary):** After matching product title and date, ZIP-level adjusted price indices vary by only about −0.046% to +0.036% for DDR5 and −0.018% to +0.041% for NVMe. Income correlations are positive but uncertain across 12 ZIPs (Pearson *r*=0.319 for DDR5 and 0.373 for NVMe; both *p*>0.05). Treat this as a descriptive association, not causal evidence. See [the Q3 notebook](notebooks/02_q3_income_prices.ipynb) for methods, sensitivity checks, and limitations.
* **Q4:** Within product × ZIP cohorts observed on at least three dates, DDR5 has higher typical volatility than NVMe: median daily-price standard deviation is **$4.74 vs. effectively $0**, and median coefficient of variation is **1.29% vs. 0%**. The directional difference is consistent across all 12 ZIP markets, but this is descriptive evidence from a 29-day snapshot. See [the Q4 notebook](notebooks/02_q4_day_to_day_volatility.ipynb) for cohort construction, tests, and ZIP-level results.
* **Q5:** Within 32 GB DDR5 listings, the crude +\$90.00 (+\$2.81/GB) price gap between `2×16 GB` kits and `1×32 GB` single modules is largely a confounder artifact driven by desktop gaming UDIMMs vs. laptop SODIMMs. After controlling for form factor, speed, and brand (apple-to-apple 5600 MT/s SODIMM cohorts), the true `2×16 GB` kit premium shrinks by 85–88% to just **+\$10.57 to +\$14.48 (+2.6% to +3.9%)**, and even reverses to **−\$6.42** in entry-level 4800 MT/s desktop UDIMMs. See [the Q5 notebook](notebooks/02_q5_kit_comparison_clean.ipynb).
* **Q6 (ML):** On 226 unseen hold-out products (23,483 rows), `HistGradientBoostingRegressor` predicts listing prices from parsed hardware specs with a row-level **MdAPE of 8.81%** (95% product-bootstrap CI: `[6.6%, 10.0%]`) and a product-level **MdAPE of 7.43%** (**4.9%** for DDR5, **8.9%** for NVMe), cutting median percentage error by **52.9%** relative to the `(category, capacity)` median baseline (**18.70%**). Grouped permutation importance shows **capacity (83.0%)** and **brand (8.8%)** dominate predictions, followed by **form factor (4.3%)** and **PCIe generation (2.9%)**. Adding `geography_id` (ZIP) and `observed_date` provides negligible gain ($\Delta\text{MAE}_{\log} = -0.0004$) because within-product variance across ZIPs and days accounts for only **0.32%** of total `log(price)` variance. See [the Q6 ML notebook](notebooks/03_ml_question.ipynb).

## How to Run

1. Recreate the environment:

    ```bash
    conda env create -f environment.yml
    conda activate ddr5-nvme
    ```

2. Download the dataset to `data/raw/` and verify the SHA-256 hash.

    ```bash
    python src/fetch_data.py
    ```

3. Execute the notebooks from the repository root in Jupyter:
   - `notebooks/01_collection_exploration.ipynb` (data collection & EDA)
   - `notebooks/02_q2_price_change_over_time.ipynb` (Q2 temporal cohorts)
   - `notebooks/02_q3_income_prices.ipynb` (Q3 ZIP income vs. prices)
   - `notebooks/02_q5_kit_comparison_clean.ipynb` (Q5 2×16 GB vs. 1×32 GB DDR5)
   - `notebooks/03_ml_question.ipynb` (Q6 ML price prediction for unseen products)
    This downloads from [Hugging Face](https://huggingface.co/datasets/tri-trg/ddr5-nvme-prices-2026) (no credentials required). If the file is already present and verified, the script exits immediately.

   Q3 retrieves 2024 ACS 5-year income estimates at runtime from the [Census Reporter API](https://api.censusreporter.org/) and requires an internet connection.
