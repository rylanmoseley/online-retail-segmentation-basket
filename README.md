# Online Retail · Customer Segmentation & Market Basket Analysis

### *Can Transaction History Identify Meaningful Customer Segments and Product Relationships That Improve Marketing, Recommendations, and Promotions?*

This project analyzes **541,909 real retail transactions** from the [UCI Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online-retail) (UK-based online non-store giftware retailer, Dec 2010 – Dec 2011) using **RFM feature engineering, K-Means, Ward Hierarchical Clustering, PCA, and FP-Growth association rule mining**, evaluated strictly on an unseen 90-day chronological holdout.

---

## 1. Executive Summary & Business Answer

To ensure zero data leakage, all segmentation models and basket association rules are trained strictly on **2010-12-01 through 2011-09-09** (`12,897` invoices; `3,368` identified customers) and benchmarked once on the unseen **90-day holdout (`2011-09-10` through 2011-12-08; `6,832` invoices)**.

### Primary Business Question Answered:
> **Can transaction history identify meaningful customer segments and product relationships that improve marketing, recommendations, and promotions?**

* **Yes — Four High-Contrast Customer Segments (`K=4`) Unlock Tailored CRM Strategy:**
  * **Champions** (`14.1%` of customers, **`59.3%` of gross revenue**, median `9` orders, `11d` recency) repurchase at **`93.1%`** in the 90-day holdout — protecting margin via **zero-discount VIP early access & wholesale perks** avoids subsidizing high-frequency buyers.
  * **Loyalists** (`29.3%` of customers, **`27.7%` of revenue**, `£342` median AOV, `67d` recency) repurchase at **`66.6%`** and represent the highest-leverage **45–60 day retention & bundle** target.
  * **Promising** (`14.1%` of customers, `15d` recency, `2` median orders) repurchase at **`60.0%`** and grow their revenue share (`5.3%` → `8.6%` in holdout), making them prime candidates for **habit-building 2nd/3rd order onboarding**.
  * **At-Risk / Dormant** (`42.5%` of customers, `156d` recency, `1` median order) repurchase at **`37.2%`** and warrant **low-cost automated seasonal win-back** rather than heavy promotional spend.
* **FP-Growth Recommendations Lift In-Cart Hit@5 by `>7×` Across Unseen Carts:**
  * Evaluated across **`6,384` masked multi-SKU holdout carts**, combining `mlxtend` FP-Growth multi-item rules with 1→1 catalog rules lifts **Hit@5 from `1.71%` (Popularity Baseline) to `12.34%`** (**`+10.64` percentage points**, 95% cluster-bootstrap CI `+9.76` to `+11.51 pp`, MRR `0.076` vs. `0.010`) with **`96.2%` rule coverage**.
  * Separating **Cross-Category Complements** (e.g., *Paper Plates → Paper Napkins*, *Regency Teacup → 3-Tier Cakestand*, *Heart Chalkboard → White Hanging Heart T-Light Holder*) from **Set / Variant Bundles** (e.g., *Herb Markers*, *Regency Teacups*, *Lunch Bags*) gives Merchandising distinct **"Pairs Well With"** cart widgets vs. **"Complete the Set"** multi-buy bundles.
* **Closing Systematic Coverage Gaps (Fairness & Exclusion Audit):**
  * **`14.9%` of revenue comes from anonymous guest checkouts** (excluded from CRM), and **`~33.5%` of identified holdout buyers are cold-start new shoppers** with no pre-September RFM history. Session-level **in-cart FP-Growth recommendations** directly serve anonymous checkouts (`3.8%` vs. `0.0%` Hit@5, `92.4%` rule coverage), while automated welcome flows cover cold-start buyers.

---

## 2. Quantitative Model Benchmarks

### Customer Repurchase Prediction (90-Day Holdout ROC AUC)

Models calibrated on an earlier chronological split (`2011-06-12` → `2011-09-10`) and evaluated once on `2011-09-10` → `2011-12-08` (`3,368` customers):

| Model | Features | Holdout ROC AUC | Delta vs. Recency (95% CI) |
| :--- | :--- | :---: | :---: |
| **Baseline: Recency Only** | `log1p(Recency)` | `0.684` | — |
| **K-Means Segments (`K=4`)** | One-hot segment indicators | **`0.712`** | **`+0.028`** (`+0.011` to `+0.045`) |
| **Full Continuous RFM** | `log1p(Recency, Frequency, Monetary)` | **`0.736`** | **`+0.052`** (`+0.035` to `+0.068`) |
| **RFM + Behavioral Depth** | `RFM + AvgOrderValue + DistinctSKUs` | **`0.740`** | `+0.056` |

*Top 20% of customers ranked by Full RFM capture **`65.5%`** of all future 90-day holdout revenue (vs. `54.3%` using Recency alone).*

### In-Cart Recommendation Retrieval (`6,384` Masked Holdout Carts)

| Policy | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Mean Reciprocal Rank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Popularity Baseline** | `0.42%` | `1.32%` | `1.71%` | `3.04%` | `0.010` |
| **1→1 Association Rules + Fallback** | **`4.35%`** | `8.90%` | **`12.36%`** | `16.29%` | — |
| **FP-Growth Hybrid + Fallback** | `4.34%` | **`8.91%`** | `12.34%` | **`16.34%`** | **`0.076`** |

### Projected 90-Day Financial Impact (at 40% Gross Margin)

| Scenario | CRM Net Profit (£) | Cart Cross-Sell Net (£) | Total 90-Day Incremental Profit (£) |
| :--- | :---: | :---: | :---: |
| **Conservative** | £12,968 | £932 | **£13,900** |
| **Base Case** | £27,392 | £2,188 | **£29,580** |
| **Optimistic** | £47,769 | £4,005 | **£51,774** |

---

## 3. Repository Structure

| Notebook / Module | Purpose |
| :--- | :--- |
| [01 · Data Audit & EDA](notebooks/01_data_audit_and_eda.ipynb) | Clean 541,909 raw UCI transactions, audit returns/anonymous checkouts, and visualize Pareto concentration, weekday/hour ordering rhythms, and international markets. |
| [02 · Customer Segmentation](notebooks/02_customer_segmentation.ipynb) | Engineer RFM & behavioral features, compare `K=2..7` K-Means vs. Ward Hierarchical Clustering & PCA (`93.1%` variance in 2 PCs), benchmark holdout ROC/Gains, and audit targeting exclusions. |
| [03 · Market Basket Analysis](notebooks/03_market_basket_analysis.ipynb) | Mine multi-item & pair rules via `mlxtend` FP-Growth, classify Set Bundles vs. Cross-Category Complements, draw the co-purchase network, benchmark Hit@K (`K=1..10`), and map segment × product affinities. |
| [04 · Business Strategy & ROI](notebooks/04_business_strategy_and_roi.ipynb) | Translate findings into a segment CRM playbook, curated bundle/cross-sell tables, 90-day profit/sensitivity scenarios, 100% revenue coverage mapping, and A/B test guardrails. |
| [05 · Executive Summary](notebooks/05_executive_summary.ipynb) | Presentation-ready executive summary with key charts and stakeholder action plan. |
| [retail/](retail/) | Shared modular Python package (`data.py`, `segments.py`, `baskets.py`, `plotting.py`). |
| [scripts/run_notebooks.py](scripts/run_notebooks.py) | Reproducible CLI runner to execute all 5 notebooks sequentially (`--in-place`). |
| [project.txt](project.txt) | Original project specification and business question brief. |

---

## 4. How to Reproduce

The notebooks use Python 3.13. Download the [UCI Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online-retail) (DOI: [10.24432/C5BW33](https://doi.org/10.24432/C5BW33), CC BY 4.0) and place the workbook at `data/Online Retail.xlsx`.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_notebooks.py --in-place
```
