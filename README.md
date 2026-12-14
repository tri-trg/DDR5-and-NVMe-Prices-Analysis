# DDR5 and NVMe Prices in 12 U.S. ZIP Markets Analysis (2026)

## Team Members

| Name | Student ID | Owned Questions | General Tasks |
| :--- | :--- | :--- | :--- |
| Chung Nguyên | 24127466 | Q1, Q2 | General EDA, data cleaning (`src/cleaning.py`), slide framework |
| Minh Trí | 24127135 | Q3, Q4 | Repo setup, numerical EDA, Census data join, README |
| Đức Khải | 24127407 | Q5, Q6 | Categorical EDA, title parsing (`parse_titles.py`), ML pipeline |

## Dataset

* **Name:** DDR5 and NVMe Prices Raw Dataset (2026)
* **Original source:** CostInflation Team, published on Kaggle (<https://www.kaggle.com/datasets/costinflation/ddr5-and-nvme-prices-raw-dataset-2026>). **The dataset was removed from Kaggle**, so this link no longer works (see the notice below).
* **Current source (used by `src/fetch_data.py`):** [tri-trg/ddr5-nvme-prices-2026 on Hugging Face](https://huggingface.co/datasets/tri-trg/ddr5-nvme-prices-2026), the original raw file, unmodified (CC0 1.0)
* **License:** CC0 1.0 Universal
* **Content:** 127,843 rows × 16 columns (10 kept for analysis): 18,650 DDR5 and 109,193 NVMe listed-price observations, 12 U.S. ZIP markets, 29 dates. One row = one dated product-price observation; a product title is not a unique SKU.
* **Timeframe:** July 21 – August 18, 2026 (29 days)
* **Related public notebooks:** none known. When the dataset was chosen, the Kaggle *Code* tab showed 0 notebooks; this cannot be re-checked now that the dataset has been removed. Our six questions were formulated by the group.
* **Methodology & Limitations:** The team confirms prices are location-specific. The data card documents only that these are recorded listed prices per ZIP market and day; it does not say which retailers were observed or how they were collected. Limitations include 4,357 unresolved-capacity rows (3.41%, blank normalized price), 17 laptop/mini-PC rows and 11 NAS-appliance rows mixed into DDR5 (all 28 flagged as `is_noise` and excluded explicitly, never deleted from the raw data), only 29 days and 12 ZIPs, and DDR5 (USD/GB) and NVMe (USD/TB) prices per unit that are not comparable. ZIP-level income is matched to Census ZCTAs, which approximate but are not identical to USPS ZIP Codes; Q3 displays ACS MOEs and includes a conditional MOE-perturbation sensitivity, but the conventional slope intervals do not account for income-estimate uncertainty.

### Dataset Availability Notice

The dataset was downloaded from Kaggle at the start of the project. On **24 November 2026** we found that the author had **removed it from Kaggle**, so the original link and the automatic Kaggle download in `src/fetch_data.py` no longer work; the exact date of the removal is unknown.

After consulting the instructor, we kept using the copy we had already downloaded: the **original raw file, as downloaded at the beginning of the project, was uploaded unchanged** to the public Hugging Face repository [`tri-trg/ddr5-nvme-prices-2026`](https://huggingface.co/datasets/tri-trg/ddr5-nvme-prices-2026) (the CC0 1.0 license permits redistribution). `src/fetch_data.py` now downloads from there with a direct HTTPS request, no account or credentials required. The script verifies the **SHA-256 checksum published in the original data card** (`9fb8f539593961e0fcdabcd21a141e3cd53ca3184bf3260da399973fdb594670`), so any copy that passes the check is byte-for-byte identical to the file originally released by CostInflation; a file that fails the check is deleted. The original Kaggle downloader is kept in `src/fetch_data.py` as `_legacy_kaggle_main()` for reference only. See decision D-10 in [`DECISIONS.md`](DECISIONS.md).

## Research Questions

* **Q1 (Nguyên):** Brand premium/discount percentages per capacity unit (USD/GB for DDR5, USD/TB for NVMe), and rank stability.
* **Q2 (Nguyên):** Median price changes across product × ZIP cohorts between the first 7 days (July 21–27) and last 7 days (Aug 12–18).
* **Q3 (Trí):** Are higher-income ZIP markets associated with higher DDR5/NVMe prices? Uses 2024 ACS 5-year B19013 median household income and compares same-title/same-date relative prices across ZIP markets; analyzed separately for DDR5 and NVMe.
* **Q4 (Trí):** Day-to-day price volatility comparison between DDR5 and NVMe within the same ZIP codes.
* **Q5 (Khải):** For 32 GB DDR5 memory, is a `2×16 GB` kit or a `1×32 GB` single stick more cost-effective on total price (USD) and unit price (USD/GB), after controlling for form factor, speed, and brand?
* **Q6 (Khải - ML):** Can we predict `log(price_amount)` for unseen DDR5 and NVMe products from parsed hardware attributes, what is the median % error reduction vs. a `(category, capacity)` baseline, which attributes drive price most, and do ZIP and date add meaningful information?

## Key Findings

* **Q1:** At the same capacity tier, form factor and speed (DDR5) or PCIe generation (NVMe), the brands with the clearest **premium** per unit are **Kingston +13.7%** and **G.SKILL +13.1%** (DDR5, USD/GB, 221 products) and **Samsung +29.9%** (NVMe, USD/TB, 907 products); the clearest **discount** is **Patriot** in both categories (−16.4% DDR5, −21.4% NVMe). Many brands cannot be told apart from the market average (12 of 27 ranked NVMe brands). Controls change many headline numbers, and brand adds only about 0.12–0.18 R² on top of capacity, form factor and speed/PCIe. The ranking is reliable at the ends but not between neighbouring ranks (split-half ρ 0.80 for NVMe, 0.63 for DDR5). See [the Q1 notebook](notebooks/02_q1_brand_premium.ipynb).
* **Q2:** For the same product in the same ZIP market, **DDR5 became about +4.4% more expensive** between the first 7 and the last 7 days (95% product-level CI [+2.1, +8.7]%; 387 cohorts, 49 products; the sign and size, +3.4% to +4.4%, survive every sensitivity check), while the typical **NVMe price did not change** (median 0%). A naive market median misleadingly suggests an NVMe fall of 2–3%: it is a product-mix effect, which is why Q2 follows the same product. See [the Q2 notebook](notebooks/02_q2_price_change_over_time.ipynb).
* **Q3 (Trí):** **No clear income–price relationship was detected** across the 12 ZIP/ZCTA markets. After matching product title and date, adjusted price indices span **−0.0457% to +0.0361%** for DDR5 and **−0.0179% to +0.0407%** for NVMe. Correlations are positive but uncertain (Pearson *r*=0.319, *p*=0.312 for DDR5; *r*=0.373, *p*=0.232 for NVMe), and both conventional slope intervals include zero. A 10,000-draw MOE perturbation sensitivity gives positive conditional slope ranges (**+0.00133 to +0.00301** percentage points per $10,000 for DDR5; **+0.00159 to +0.00276** for NVMe), but these are not confidence intervals and do not supersede the inconclusive conventional intervals. See [the Q3 notebook](notebooks/02_q3_income_prices.ipynb) for assumptions, results, and limitations.
* **Q4 (Trí):** Using only consecutive calendar-day observations, **15.16% of DDR5 vs. 11.16% of NVMe price pairs changed**; the 2,000-resample product-title bootstrap 95% interval for the difference is **+0.245 to +7.674 percentage points**. Among product × ZIP cohorts with at least three adjacent-day return pairs (1,008 DDR5; 6,249 NVMe), median return standard deviation is **0.716% vs. 0%** (bootstrap difference interval **+0.340 to +1.018 percentage points**). NVMe's less frequent price changes were somewhat larger when they occurred (median absolute change 2.52% vs. 2.15% for DDR5), and mean return SDs are similar (1.32% vs. 1.27%). Thus, DDR5 changed more often and had higher typical volatility, but not every DDR5 listing was more volatile. The prior whole-period price-level SD/CV remains a secondary descriptive measure. Product-cluster intervals do not account for shared date shocks or serial dependence; this is a 29-day snapshot, not evidence about long-run market volatility. See [the Q4 notebook](notebooks/02_q4_day_to_day_volatility.ipynb) for the calculations and limitations.
* **Q5 (Khải):** Across **9,607 clean 32 GB DDR5 rows** (**91 unique products**: 84 `2×16 GB` kits / 9,018 rows vs. 7 `1×32 GB` sticks / 589 rows), the crude **+\$90.00** (**+\$2.81/GB**, row-level 95% bootstrap CI `[+$81.17, +$90.00]`) premium for `2×16 GB` kits is largely a confounder artifact: **91.0%** of `2×16 GB` rows are desktop UDIMMs (`83.8%` at 6000–6800 MT/s), whereas **80.1%** of `1×32 GB` rows (5 of 7 products) are laptop SODIMMs. Stratifying yields **+\$47.82** in desktop UDIMMs and **+\$30.00** (`[+$30.00, +$32.95]`) in laptop SODIMMs, and reverses to **−\$6.42** in 4800 MT/s UDIMMs. Within exact brand- and speed-matched 5600 MT/s SODIMM pairs, the kit premium shrinks by **85–88%** to **+\$10.57** (Crucial, `+2.6%`, CI `[+$10.04, +$14.00]`) and **+\$14.48** (Corsair, `+3.9%`, CI `[+$14.48, +$14.49]`), while Kingston 6000 UDIMM (**+\$242.74**) reflects unparsed CL30 vs. CL36 latency tiering. Results survive IQR 1.5×, IQR 3.0×, and `|Z| ≤ 3` outlier rules (crude `+$90.00`, SODIMM 5600 `+$30.00`, UDIMM `+$37.82`–`+$47.82`) and product-level median aggregation (`n = 91`: **+\$91.50**, CI `[+$37.82, +$139.45]`). Limitations: row-level CIs assume independent snapshots and only 7 `1×32 GB` titles exist in this 29-day catalog (descriptive, not causal). See [the Q5 notebook](notebooks/02_q5_kit_comparison_clean.ipynb).
* **Q6 (Khải - ML):** On **123,475 clean rows** (**1,128 unique products**, excluding 28 `is_noise` and 4,340 `is_unresolved` rows), predicting `log(price_amount)` without `normalized_price_amount` or `price_per_unit_recomputed` and using an 80/20 `GroupShuffleSplit` by `product_name` (902 train / **226 unseen test products**, 0 overlap; tuned via 5-fold `GroupKFold`), `HistGradientBoostingRegressor` achieves a hold-out test row-level **MdAPE of 8.81%** (95% product-bootstrap CI `[6.6%, 10.0%]`; log-MAE `0.118`, log-RMSE `0.172`) and product-level **MdAPE of 7.43%** (**4.9%** DDR5 vs. 9.3% baseline; **8.9%** NVMe vs. 20.2% baseline). This is a **52.9% relative MdAPE reduction** (95% product-bootstrap CI `[39.1%, 66.9%]`) over the `(category, capacity)` median baseline (**18.70%** row-level / **17.60%** product-level) and improves on `Ridge` (**10.72%**), raising predictions within ±10% from **30.1% to 58.0%**. Grouped permutation importance (10 repeats on test) is dominated by **capacity (83.0%)** and **brand (8.8%)**, followed by **form factor (4.3%)**, **PCIe generation (2.9%)**, and DDR5 timings/kit/RGB (~1.0% overall). Adding `geography_id` (ZIP) and `observed_date` in 5-fold `GroupKFold` shifts CV log-MAE by only **−0.0002 to −0.0004** (vs. fold SD `±0.0238`; daily test MdAPE stays **6.8%–9.7%** without date), consistent with within-product variance across ZIPs and days being just **0.32%** of total `log(price)` variance (ZIP + day dummies explain **0.001%**). Limitations: 1,128 unique titles over 29 days; largest misses reflect unparsed sub-brand/internal hardware tiers (e.g., WD Green vs. WD Black, NAND/DRAM cache, ECC R-DIMM). See [the Q6 ML notebook](notebooks/03_ml_question.ipynb).

## Repository Structure

```text
DDR5-and-NVMe-Prices-Analysis/
├── README.md
├── environment.yml
├── LLM_USAGE.md
├── DECISIONS.md
├── data/
│   ├── raw/                     # large raw CSV (not committed; fetched via src/fetch_data.py)
│   └── processed/               # intermediate outputs (not committed)
├── src/                         # reusable Python modules
│   ├── fetch_data.py
│   ├── io.py
│   ├── cleaning.py
│   └── parse_titles.py
├── notebooks/
│   ├── 01_collection_exploration.ipynb
│   ├── 02_q1_brand_premium.ipynb
│   ├── 02_q2_price_change_over_time.ipynb
│   ├── 02_q3_income_prices.ipynb
│   ├── 02_q4_day_to_day_volatility.ipynb
│   ├── 02_q5_kit_comparison_clean.ipynb
│   └── 03_ml_question.ipynb
└── slides.pdf                   # final presentation slides (to be added before submission)
```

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
