# Online Retail · Customer targeting and cart recommendations

**Business question.** Can transaction history identify customer segments and product relationships useful enough to test in marketing and merchandising?

| Notebook | Decision it supports |
| --- | --- |
| [01 · Data audit](notebooks/01_data_audit.ipynb) | Identify eligible merchandise sales and measure CRM identity coverage. |
| [02 · Customer segmentation](notebooks/02_customer_segments.ipynb) | Compare RFM segments, check stability and future outcomes, and assess who can be scored. |
| [03 · Market basket analysis](notebooks/03_market_basket.ipynb) | Check whether product rules hold up on later invoices and beat popular items in a masked-cart benchmark. |
| [04 · Business decision and rollout](notebooks/04_decision_and_rollout.ipynb) | Translate the evidence into pilot decisions, owners, release controls and experiment economics. |

## Findings and decisions

- **Cart recommendations.** Start with a shadow test, then compare rules plus popularity fallback against popularity alone. In a 90-day holdout of 6,384 masked carts, hit@5 rose from **1.71% to 12.37%** (paired gain **10.67 percentage points**, 95% interval **9.79 to 11.54**). Merchandising should review the 15 shortlisted pairs for complementarity, seasonality, and availability before online use.
- **CRM.** Keep recency-based audience ranking and test segment-specific messages at equal contact volume. Two stable RFM segments had **82.5% and 51.0%** 90-day repurchase rates. Segment ranking scored **0.650 AUC** versus **0.656** for recency. The full RFM score (**0.723 AUC**) merits a fresh time split before a targeting test.
- **Release criterion.** The backtest supports choosing experiments. Ship based on randomized incremental contribution after costs and returns, with explicit coverage, consent, and customer experience guardrails.

## Reproduce

The notebooks use Python 3.13. Download the [UCI Online Retail archive](https://archive.ics.uci.edu/dataset/352/online-retail), then put the extracted workbook at `data/Online Retail.xlsx`. The supplied `online+retail.zip` contains that workbook. Cite Daqing Chen (2015), *Online Retail*, UCI Machine Learning Repository, CC BY 4.0. [Dataset DOI](https://doi.org/10.24432/C5BW33).

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_notebooks.py
```

The runner executes in order and saves executed copies in `outputs/executed/`. Use `--in-place` to refresh the committed notebook outputs. Use `--inline` on a restricted machine that blocks Jupyter kernel sockets. For an interactive run, launch `jupyter lab` from the project root and run the notebooks in order. The outputs include plots, evidence summaries and offline handoff files. The raw workbook and generated data artifacts are ignored by Git.

## Git workflow in this workspace

The managed workspace mounts an empty, read-only `.git` directory. Local Git metadata is stored in `.git-local/.git`, with the project directory as the working tree. The original brief is on `main` and the analysis is on `analysis/online-retail`.

```bash
git --git-dir=.git-local/.git --work-tree=. status -sb
git --git-dir=.git-local/.git --work-tree=. log --oneline --all --decorate
git --git-dir=.git-local/.git --work-tree=. diff main...analysis/online-retail --stat
```
