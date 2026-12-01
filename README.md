# DDR5 and NVMe Prices in 12 U.S. ZIP Markets Analysis (2026)

## Team Members

| Name | Student ID | Owned Questions | General Tasks |
| :--- | :--- | :--- | :--- |
| Chung Nguyên | TODO | Q1, Q2 | General EDA, data cleaning (`src/cleaning.py`), slide framework |
| Minh Trí | TODO | Q3, Q4 | Repo setup, numerical EDA, Census data join, README |
| Đức Khải | TODO | Q5, Q6 | Categorical EDA, title parsing (`parse_titles.py`), ML pipeline |

## Dataset

* **Name:** DDR5 and NVMe Prices Raw Dataset (2026)
* **Original source:** CostInflation Team, published on Kaggle (<https://www.kaggle.com/datasets/costinflation/ddr5-and-nvme-prices-raw-dataset-2026>). **The dataset was removed from Kaggle**, so this link no longer works (see the notice below).
* **Current source (used by `src/fetch_data.py`):** [tri-trg/ddr5-nvme-prices-2026 on Hugging Face](https://huggingface.co/datasets/tri-trg/ddr5-nvme-prices-2026), the original raw file, unmodified (CC0 1.0)
* **License:** CC0 1.0 Universal
* **Content:** 127,843 rows × 16 columns (10 kept for analysis): 18,650 DDR5 and 109,193 NVMe listed-price observations, 12 U.S. ZIP markets, 29 dates. One row = one dated product-price observation; a product title is not a unique SKU.
* **Timeframe:** July 21 – August 18, 2026 (29 days)
* **Related public notebooks:** none known. When the dataset was chosen, the Kaggle *Code* tab showed 0 notebooks; this cannot be re-checked now that the dataset has been removed. Our six questions were formulated by the group.
* **Methodology & Limitations:** The team confirms prices are location-specific. The data card documents only that these are recorded listed prices per ZIP market and day; it does not say which retailers were observed or how they were collected. Limitations include 4,357 unresolved-capacity rows (3.41%, blank normalized price), 17 laptop/mini-PC rows and 11 NAS-appliance rows mixed into DDR5 (all 28 flagged as `is_noise` and excluded explicitly, never deleted from the raw data), only 29 days and 12 ZIPs, and DDR5 (USD/GB) and NVMe (USD/TB) prices per unit that are not comparable. ZIP-level income is matched to Census ZCTAs, which approximate but are not identical to USPS ZIP Codes; Q3 displays ACS income margins of error but does not propagate them into association intervals.

### Dataset Availability Notice

The dataset was downloaded from Kaggle at the start of the project. On **24 November 2026** we found that the author had **removed it from Kaggle**, so the original link and the automatic Kaggle download in `src/fetch_data.py` no longer work; the exact date of the removal is unknown.

After consulting the instructor, we kept using the copy we had already downloaded: the **original raw file, as downloaded at the beginning of the project, was uploaded unchanged** to the public Hugging Face repository [`tri-trg/ddr5-nvme-prices-2026`](https://huggingface.co/datasets/tri-trg/ddr5-nvme-prices-2026) (the CC0 1.0 license permits redistribution). `src/fetch_data.py` now downloads from there with a direct HTTPS request, no account or credentials required. The script verifies the **SHA-256 checksum published in the original data card** (`9fb8f539593961e0fcdabcd21a141e3cd53ca3184bf3260da399973fdb594670`), so any copy that passes the check is byte-for-byte identical to the file originally released by CostInflation; a file that fails the check is deleted. The original Kaggle downloader is kept in `src/fetch_data.py` as `_legacy_kaggle_main()` for reference only. See decision D-10 in [`DECISIONS.md`](DECISIONS.md).

## Research Questions

* **Q1 (Nguyên):** Brand premium/discount percentages per capacity unit (USD/GB for DDR5, USD/TB for NVMe), and rank stability.
* **Q2 (Nguyên):** Median price changes across product × ZIP cohorts between the first 7 days (July 21–27) and last 7 days (Aug 12–18).
* **Q3 (Trí):** Are higher-income ZIP markets associated with higher DDR5/NVMe prices? Uses 2024 ACS 5-year B19013 median household income and compares same-title/same-date relative prices across ZIP markets; analyzed separately for DDR5 and NVMe.
* **Q4 (Trí):** Day-to-day price volatility comparison between DDR5 and NVMe within the same ZIP codes.
* **Q5 (Khải):** Price differences between 2×16 GB kits and 1×32 GB single sticks for 32GB DDR5.
* **Q6 (Khải - ML):** Predicting listing prices of unseen products based on extracted attributes (capacity, brand, speed, form factor) with a target of `log(price_amount)`.

## Key Findings

* **Q1:** At the same capacity tier, form factor and speed (DDR5) or PCIe generation (NVMe), the brands with the clearest **premium** per unit are **Kingston +13.7%** and **G.SKILL +13.1%** (DDR5, USD/GB, 221 products) and **Samsung +29.9%** (NVMe, USD/TB, 907 products); the clearest **discount** is **Patriot** in both categories (−16.4% DDR5, −21.4% NVMe). Many brands cannot be told apart from the market average (12 of 27 ranked NVMe brands). Controls change many headline numbers, and brand adds only about 0.12–0.18 R² on top of capacity, form factor and speed/PCIe. The ranking is reliable at the ends but not between neighbouring ranks (split-half ρ 0.80 for NVMe, 0.63 for DDR5). See [the Q1 notebook](notebooks/02_q1_brand_premium.ipynb).
* **Q2:** For the same product in the same ZIP market, **DDR5 became about +4.4% more expensive** between the first 7 and the last 7 days (95% product-level CI [+2.1, +8.7]%; 387 cohorts, 49 products; the sign and size, +3.4% to +4.4%, survive every sensitivity check), while the typical **NVMe price did not change** (median 0%). A naive market median misleadingly suggests an NVMe fall of 2–3%: it is a product-mix effect, which is why Q2 follows the same product. See [the Q2 notebook](notebooks/02_q2_price_change_over_time.ipynb).
* **Q3 (preliminary, re-check after the `is_noise` rule change, D-11):** After matching product title and date, ZIP-level adjusted price indices vary by only about −0.046% to +0.036% for DDR5 and −0.018% to +0.041% for NVMe. Income correlations are positive but uncertain across 12 ZIPs (Pearson *r*=0.319 for DDR5 and 0.373 for NVMe; both *p*>0.05). Treat this as a descriptive association, not causal evidence. See [the Q3 notebook](notebooks/02_q3_income_prices.ipynb) for methods, sensitivity checks, and limitations.
* **Q4:** Within product × ZIP cohorts observed on at least three dates, DDR5 has higher typical volatility than NVMe: median daily-price standard deviation is **$4.74 vs. effectively $0**, and median coefficient of variation is **1.29% vs. 0%**. The directional difference is consistent across all 12 ZIP markets, but this is descriptive evidence from a 29-day snapshot. See [the Q4 notebook](notebooks/02_q4_day_to_day_volatility.ipynb) for cohort construction, tests, and ZIP-level results.
* **Q5:** Within 32 GB DDR5 listings, the crude +\$90.00 (+\$2.81/GB) price gap between `2×16 GB` kits and `1×32 GB` single modules is largely a confounder artifact driven by desktop gaming UDIMMs vs. laptop SODIMMs. After controlling for form factor, speed, and brand (apple-to-apple 5600 MT/s SODIMM cohorts), the true `2×16 GB` kit premium shrinks by 85–88% to just **+\$10.57 to +\$14.48 (+2.6% to +3.9%)**, and even reverses to **−\$6.42** in entry-level 4800 MT/s desktop UDIMMs. See [the Q5 notebook](notebooks/02_q5_kit_comparison_clean.ipynb).
* **Q6 (ML):** On 226 unseen hold-out products (23,483 rows), `HistGradientBoostingRegressor` predicts listing prices from parsed hardware specs with a row-level **MdAPE of 8.81%** (95% product-bootstrap CI: `[6.6%, 10.0%]`) and a product-level **MdAPE of 7.43%** (**4.9%** for DDR5, **8.9%** for NVMe), cutting median percentage error by **52.9%** relative to the `(category, capacity)` median baseline (**18.70%**). Grouped permutation importance shows **capacity (83.0%)** and **brand (8.8%)** dominate predictions, followed by **form factor (4.3%)** and **PCIe generation (2.9%)**. Adding `geography_id` (ZIP) and `observed_date` provides negligible gain ($\Delta\text{MAE}_{\log} = -0.0004$) because within-product variance across ZIPs and days accounts for only **0.32%** of total `log(price)` variance. See [the Q6 ML notebook](notebooks/03_ml_question.ipynb).

## How to Run

1. Recreate the environment:

    ```bash
    conda env create -f environment.yml
    conda activate ddr5-nvme
    ```

2. Download the dataset to `data/raw/` and verify the SHA-256 hash. The script downloads from [Hugging Face](https://huggingface.co/datasets/tri-trg/ddr5-nvme-prices-2026) (no credentials required) and exits immediately if the file is already present and verified.

    ```bash
    python src/fetch_data.py
    ```

3. Execute the notebooks from the repository root in Jupyter, in this order:
   - `notebooks/01_collection_exploration.ipynb` (data collection & EDA)
   - `notebooks/02_q1_brand_premium.ipynb` (Q1 brand premium)
   - `notebooks/02_q2_price_change_over_time.ipynb` (Q2 temporal cohorts)
   - `notebooks/02_q3_income_prices.ipynb` (Q3 ZIP income vs. prices)
   - `notebooks/02_q4_day_to_day_volatility.ipynb` (Q4 day-to-day volatility)
   - `notebooks/02_q5_kit_comparison_clean.ipynb` (Q5 2×16 GB vs. 1×32 GB DDR5)
   - `notebooks/03_ml_question.ipynb` (Q6 ML price prediction for unseen products)

   Q3 retrieves 2024 ACS 5-year income estimates at runtime from the [Census Reporter API](https://api.censusreporter.org/) and requires an internet connection.

## Project Documents

* [`DECISIONS.md`](DECISIONS.md): methodological decisions (data source change, cleaning rules, cohort definitions, modeling)
* [`LLM_USAGE.md`](LLM_USAGE.md): record of LLM tool use
