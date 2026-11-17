# ZOZOTOWN Open Bandit: does a bandit recommender beat random?

MGMTMSA 431 Internet Customer Analytics, final project. Team: Yang Liu, Sharon Kim, Mo, Neil.

ZOZOTOWN, Japan's largest online fashion store, ran a 7-day A/B test in November 2019 on a three-slot recommendation widget. 10% of traffic got a **Random** policy (control) and 90% got a **Bernoulli Thompson Sampling** bandit (treatment). We use the full Open Bandit Dataset (26.9M rows) to ask whether the bandit raises clicks, why, and whether the slot matters.

The team plan lives in the Google Doc "431 Internet Customer Project Plan". This repo holds the code.

## How to run

```sh
pip install pandas pyarrow statsmodels scipy matplotlib jupyter
jupyter notebook notebooks/01_zozo_ab_test_V1.ipynb
```

The first cell downloads the data (413 MB zip, 11 GB unzipped, from research.zozo.com) and builds `data/obd_slim.parquet` (192 MB). That takes a few minutes and only happens once. You need about 12 GB of free disk. A full run of the notebook takes about 7 minutes. `data/` is git-ignored, so never commit data. Run order: notebooks 01, 02, 03, 04, then `python src/make_report.py` from the project folder (it exports the PDF through Microsoft Word for real Times New Roman, and falls back to LibreOffice).

## Files

| Path | What it is |
|---|---|
| `notebooks/01_zozo_ab_test_V1.ipynb` | Data checks, A/B test, why the bandit wins, reward forgone, slot effect |
| `notebooks/02_heterogeneity_V1.ipynb` | Lift by user segment, per-segment vs global item lists (held-out days), item price |
| `notebooks/03_ope_V1.ipynb` | Off-policy evaluation: predict the bandit's CTR from Random logs (IPW, SNIPW, DM, DR); see the caveat cell |
| `notebooks/04_robustness_V1.ipynb` | Day-level test, clustered odds ratio, no-profile vs profiled visitors, L2 by day, BH without duplicates, Cochran's Q with I², greedy vs bandit |
| `report/V1/` | Report V1, written as a complete final draft (.docx + PDF, 7 pages) and its charts, built by `src/make_report.py` |
| `src/zozo.py` | Shared helpers, including the user-feature hash fix |
| `src/build_notebook.py`, `build_notebooks_02_03.py`, `build_notebook_04.py` | Generate the notebooks. Edit these or the notebooks, but say which in your commit |
| `src/prep_data.py` | Raw CSVs to one slim parquet file (drops the ~80 affinity columns) |
| `get_data.sh` | Downloads and unzips the raw data |

## V1 findings (Neil, Nov 16–17; revised after review by the course-tutor, QA and editing agents)

Numbering matches the report.

1. **H1 holds.** The bandit gets 32–43% more clicks than Random in every campaign, on 21 of 21 campaign-days (day-level p < 0.001). Odds ratio 1.37 (95% CI 1.32 to 1.43, clustered by campaign-day).
2. **H2 holds.** The lift comes from *which* items the bandit shows: item mix explains all of it (all items, women's) and 78% (men's). Five items take 39–64% of slots. On held-out days a greedy top-3 list beats the bandit in all items (0.55% vs 0.48%), but the bandit beats it in men's: the lecture's greedy vs Thompson Sampling trade-off.
3. **H3 is rejected.** In all items, segment L2 (user_feature_0, 11% of traffic) gets 31% *fewer* clicks under the bandit, on 6 of 7 days. Per-segment top-3 lists beat one global list by about 29% on held-out days there (not in men's or women's at top-3; women's +10% at top-5).
4. **H4 is rejected for all items.** Visitors with no profile data (an acquisition proxy) gain 36% vs 47% for profiled visitors (p = 0.01). Women's leans the same way (p = 0.08), men's shows no difference.
5. **H5 is not supported.** The slot barely matters. The exception is the right slot for men's (about 13% lower odds, p = 0.008).
6. Off-policy evaluation (notebook 03) is a supporting check, not a hypothesis: with a bandit that ignores user features it equals the item-mix calculation, so it replicates Saito et al. rather than testing anything new.
7. Value: the bandit's extra clicks are worth about ¥7.2M a week in order value (¥3.6–10.8M); the Random slice cost about ¥0.7M. Based on ZOZO's ¥8,973 average order value (Oct–Dec 2019) and a 2% click-to-order rate (1–3%).

## Data notes (read before you build on this)

- **Duplicates.** 4,947 exact duplicate rows, and 98% of them are clicks (one click logged two or three times). We drop them, so our click rates sit slightly below the paper's. The lift barely changes.
- **Row count.** The bandit "all items" file has 12,357,200 rows, not the paper's 12,168,084.
- **Timestamps are UTC.** The 7 days are full UTC days; Japan time makes the first and last days partial.
- **Hashed user features differ between files.** One user_feature level has a different hash under Random than under the bandit. Map levels (by share) before comparing segments across policies.
- **Tiny bandit propensities** (down to 0.000001) matter for off-policy evaluation weights.

## Open work (claim one in the group chat)

The report is a complete final draft (7 pages of 11). These would make it stronger:
- [ ] **Real pre-launch OPE.** Simulate Bernoulli Thompson Sampling on Nov 24–27 only (`obp` package), score it on Nov 28–30. This would turn notebook 03 from a replication into a real test
- [ ] **Discrete choice.** A conditional logit of which of the 3 shown items gets clicked (plus "no click"), with segment-by-item terms. It's the course's core method and tests H3 directly
- [ ] **Cluster by page view.** Build a pseudo-view ID (timestamp + campaign + policy + user features) and cluster or bootstrap by view
- [ ] **Better click-to-order source.** The 2% rests on a visit-level estimate; a recommender-specific study would help
- [ ] **Paired bootstrap for Table 1.** Segment-minus-global difference on the same held-out rows
- [ ] Segments: user_feature_2 and 3

## Submission (from Bruin Learn)

- **PDF report only** on Bruin Learn, at most 11 pages (8 executive summary + 3 appendix). Due **Tue Dec 15, 11:59pm**.
- **Notebook and data go to the TA by email.** The data is too big to attach, so the notebook downloads it itself. Confirm with the TA that this is fine.
- Every member gets the same grade.

## Working together

- Branch per task (`git checkout -b heterogeneity`), then open a pull request into `main`.
- New analysis goes in a new notebook (`02_...`, `03_...`) so we don't fight over one file.
- Data source: Saito, Aihara, Matsutani and Narita (2021), *Open Bandit Dataset and Pipeline*, arXiv 2008.07146. License CC BY 4.0.
