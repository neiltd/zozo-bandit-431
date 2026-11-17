# ZOZOTOWN Open Bandit: does a bandit recommender beat random?

MGMTMSA 431 Internet Customer Analytics, final project. Team: Yang Liu, Sharon Kim, Mo, Neil.

ZOZOTOWN, Japan's largest online fashion store, ran a 7-day A/B test in November 2019 on a three-slot recommendation widget. 10% of traffic got a **Random** policy (control) and 90% got a **Bernoulli Thompson Sampling** bandit (treatment). We use the full Open Bandit Dataset (26.9M rows) to ask whether the bandit raises clicks, why, and whether the slot matters.

The team plan lives in the Google Doc "431 Internet Customer Project Plan". This repo holds the code.

## How to run

```sh
pip install pandas pyarrow statsmodels scipy matplotlib jupyter
jupyter notebook notebooks/01_zozo_ab_test_V1.ipynb
```

The first cell downloads the data (413 MB zip, 11 GB unzipped, from research.zozo.com) and builds `data/obd_slim.parquet` (192 MB). That takes a few minutes and only happens once. You need about 12 GB of free disk. A full run of the notebook takes about 7 minutes. `data/` is git-ignored, so never commit data.

## Files

| Path | What it is |
|---|---|
| `notebooks/01_zozo_ab_test_V1.ipynb` | V1 analysis: data checks, A/B test, why the bandit wins, reward forgone, slot effect |
| `src/build_notebook.py` | Generates the notebook. Edit this or the notebook, but say which in your commit |
| `src/prep_data.py` | Raw CSVs to one slim parquet file (drops the ~80 affinity columns) |
| `get_data.sh` | Downloads and unzips the raw data |

## V1 findings (Neil, Nov 16)

1. **H1 holds.** The bandit gets 32–43% more clicks than Random in every campaign, on all 7 days. Adjusted odds ratio 1.37 (95% CI 1.34 to 1.40).
2. **H2 holds.** Almost all of the lift comes from *which* items the bandit shows: it puts 5 items in 39–64% of slots. It doesn't personalize.
3. **H3 is rejected.** The slot barely matters. The exception is the right slot for men's (about 13% lower odds, p ≈ 0.008).
4. Keeping 10% of traffic on Random cost ZOZO about 4,000 clicks over the week. That's the price of a clean control group.

## Data notes (read before you build on this)

- **Duplicates.** 4,947 exact duplicate rows, and 98% of them are clicks (one click logged two or three times). We drop them, so our click rates sit slightly below the paper's. The lift barely changes.
- **Row count.** The bandit "all items" file has 12,357,200 rows, not the paper's 12,168,084.
- **Timestamps are UTC.** The 7 days are full UTC days; Japan time makes the first and last days partial.
- **Hashed user features differ between files.** One user_feature level has a different hash under Random than under the bandit. Map levels (by share) before comparing segments across policies.
- **Tiny bandit propensities** (down to 0.000001) matter for off-policy evaluation weights.

## Open work (claim one in the group chat)

- [ ] Heterogeneity: lift by user segment (user_feature_0–3) and item price (item_feature_0), with Benjamini–Hochberg
- [ ] Off-policy evaluation: estimate the bandit's CTR from Random logs (DM, IPW, DR with `obp`)
- [ ] Business value: agree on the click-to-order and order-value assumptions
- [ ] Acquisition and retention framing for the report
- [ ] Report (PDF, at most 8 pages of executive summary + 3 of appendix): Question, Hypothesis, Method, Findings, Recommendation

## Submission (from Bruin Learn)

- **PDF report only** on Bruin Learn, at most 11 pages (8 executive summary + 3 appendix). Due **Tue Dec 15, 11:59pm**.
- **Notebook and data go to the TA by email.** The data is too big to attach, so the notebook downloads it itself. Confirm with the TA that this is fine.
- Every member gets the same grade.

## Working together

- Branch per task (`git checkout -b heterogeneity`), then open a pull request into `main`.
- New analysis goes in a new notebook (`02_...`, `03_...`) so we don't fight over one file.
- Data source: Saito, Aihara, Matsutani and Narita (2021), *Open Bandit Dataset and Pipeline*, arXiv 2008.07146. License CC BY 4.0.
