# ZOZOTOWN Open Bandit: does a bandit recommender beat random?

MGMTMSA 431 Internet Customer Analytics, final project. Team: Yang Liu, Sharon Kim, Mo, Neil.

ZOZOTOWN, Japan's largest online fashion store, ran a 7-day A/B test in November 2019 on a three-slot recommendation widget. 10% of traffic got a **Random** policy (control) and 90% got a **Bernoulli Thompson Sampling** bandit (treatment). We use the full Open Bandit Dataset (26.9M rows) to ask whether the bandit raises clicks, why, and whether the slot matters.

The team plan lives in the Google Doc "431 Internet Customer Project Plan". This repo holds the code.

## How to run

```sh
pip install pandas pyarrow statsmodels scipy matplotlib jupyter
jupyter notebook notebooks/01_zozo_ab_test_V1.ipynb
```

The first cell downloads the data (413 MB zip, 11 GB unzipped, from research.zozo.com) and builds `data/obd_slim.parquet` (192 MB). That takes a few minutes and only happens once. You need about 12 GB of free disk. A full run of the notebook takes about 7 minutes. `data/` is git-ignored, so never commit data. Run order: notebooks 01, 02, 03, then `python src/make_report.py` from the project folder.

## Files

| Path | What it is |
|---|---|
| `notebooks/01_zozo_ab_test_V1.ipynb` | Data checks, A/B test, why the bandit wins, reward forgone, slot effect |
| `notebooks/02_heterogeneity_V1.ipynb` | Lift by user segment, per-segment vs global item lists (held-out days), item price |
| `notebooks/03_ope_V1.ipynb` | Off-policy evaluation: predict the bandit's CTR from Random logs (IPW, SNIPW, DM, DR) |
| `report/V1/` | Report V1, written as a complete final draft (.docx + PDF, 7 pages) and its charts, built by `src/make_report.py` |
| `src/zozo.py` | Shared helpers, including the user-feature hash fix |
| `src/build_notebook.py` | Generates the notebook. Edit this or the notebook, but say which in your commit |
| `src/prep_data.py` | Raw CSVs to one slim parquet file (drops the ~80 affinity columns) |
| `get_data.sh` | Downloads and unzips the raw data |

## V1 findings (Neil, Nov 16–17)

1. **H1 holds.** The bandit gets 32–43% more clicks than Random in every campaign, on all 7 days. Adjusted odds ratio 1.37 (95% CI 1.34 to 1.40).
2. **H2 holds.** Almost all of the lift comes from *which* items the bandit shows: it puts 5 items in 39–64% of slots. It doesn't personalize.
3. **H4 is rejected.** The slot barely matters. The exception is the right slot for men's (about 13% lower odds, p ≈ 0.008).
4. Keeping 10% of traffic on Random cost ZOZO about 4,000 clicks over the week, about ¥0.7 million (range ¥0.4–1.1 million). The bandit's extra clicks are worth about ¥7.2 million a week (¥3.6–10.8 million). Sources: ZOZO's ¥8,973 average order value for Oct–Dec 2019 and a 2% click-to-order rate (range 1–3%); see report appendix A5.
5. **H3 is rejected: the gain isn't equal for everyone.** In the all-items campaign the bandit *lowers* clicks by 31% for one segment (user_feature_0 = L2, 11% of users). Per-segment top-3 lists beat one global list by about 29% on held-out days there (not in men's or women's).
6. **H5 holds: off-policy evaluation works.** Random logs alone predict the bandit's CTR within 1% (all, women's) and 6–8% (men's). The reverse (from bandit logs) rests on extreme weights.
7. Item price (item_feature_0) is unrelated to clicks.

## Data notes (read before you build on this)

- **Duplicates.** 4,947 exact duplicate rows, and 98% of them are clicks (one click logged two or three times). We drop them, so our click rates sit slightly below the paper's. The lift barely changes.
- **Row count.** The bandit "all items" file has 12,357,200 rows, not the paper's 12,168,084.
- **Timestamps are UTC.** The 7 days are full UTC days; Japan time makes the first and last days partial.
- **Hashed user features differ between files.** One user_feature level has a different hash under Random than under the bandit. Map levels (by share) before comparing segments across policies.
- **Tiny bandit propensities** (down to 0.000001) matter for off-policy evaluation weights.

## Open work (claim one in the group chat)

V1 of every part is done. Room to improve:
- [x] Business value: average order value now from ZOZO's own results (¥8,973, Oct–Dec 2019); click-to-order is 2% with a 1–3% range from public benchmarks. A better click-to-order source (a recommender-specific study) would still help
- [ ] Segments: user_feature_2 and 3, and a contextual-bandit simulation instead of simple top-3 lists
- [ ] OPE: try the `obp` package's estimators and a richer DM model (then DR differs from DM)
- [ ] Report: tighten wording, add a short executive summary at the top, check page limits (now 5 + 2 pages)

## Submission (from Bruin Learn)

- **PDF report only** on Bruin Learn, at most 11 pages (8 executive summary + 3 appendix). Due **Tue Dec 15, 11:59pm**.
- **Notebook and data go to the TA by email.** The data is too big to attach, so the notebook downloads it itself. Confirm with the TA that this is fine.
- Every member gets the same grade.

## Working together

- Branch per task (`git checkout -b heterogeneity`), then open a pull request into `main`.
- New analysis goes in a new notebook (`02_...`, `03_...`) so we don't fight over one file.
- Data source: Saito, Aihara, Matsutani and Narita (2021), *Open Bandit Dataset and Pipeline*, arXiv 2008.07146. License CC BY 4.0.
