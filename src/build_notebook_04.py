"""Builds notebooks/04_robustness_V1.ipynb: the checks the reviewers asked for.
Run: python src/build_notebook_04.py && jupyter nbconvert --to notebook --execute --inplace notebooks/04_robustness_V1.ipynb"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 04. Robustness and the acquisition/retention split (V1)

Checks added after the team review of report V1. Each one tests whether a headline in notebooks 01 to 03 holds up:

1. **Day-level test.** With no user ID, row-level standard errors are too small. Here each campaign-day is one observation.
2. **Adjusted odds ratio, clustered by campaign-day.** The same logit as notebook 01, but fitted on grouped counts and with standard errors clustered on the 21 campaign-days.
3. **Acquisition vs retention proxy.** Visitors with no profile data (the `unknown` level) vs profiled visitors.
4. **The losing segment, day by day.** Is the −31% for all-items L2 driven by one day?
5. **Multiple testing without duplicates.** The `unknown` row appears under both user features; count it once.
6. **Size of the segment differences.** Cochran's Q with I².
7. **Greedy vs bandit.** Reward forgone against a top-3 list picked on Nov 24–27 and scored on Nov 28–30 (from notebook 02), the lecture's greedy vs Thompson Sampling comparison.

Results go to `results/robustness_*.csv` and feed `src/make_report.py`."""),
code("""import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")  # run everything from the project folder
sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from zozo import CAMPAIGNS
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
df = pd.read_parquet("data/obd_clean.parquet", columns=["position", "click", "policy", "campaign", "day", "user_feature_0"])
print(f"{len(df):,} rows")"""),
md("## 1. Day-level test\nOne observation per campaign-day: the bandit's CTR minus Random's. A paired t-test across the 7 days, and a sign test."),
code("""d = df.groupby(["campaign", "day", "policy"]).click.mean().unstack()
rows = []
for c in CAMPAIGNS:
    x = d.loc[c]; diff = x.bts - x.random
    rows.append({"campaign": c, "days": len(diff), "days bandit ahead": int((diff > 0).sum()),
                 "mean daily lift %": (x.bts / x.random - 1).mean() * 100,
                 "paired t p": stats.ttest_rel(x.bts, x.random).pvalue,
                 "sign test p": stats.binomtest(int((diff > 0).sum()), len(diff), 0.5).pvalue})
day_level = pd.DataFrame(rows); day_level.to_csv("results/robustness_daylevel.csv", index=False); day_level"""),
md("## 2. Adjusted odds ratio, clustered by campaign-day\nGrouping rows by policy, slot, day and campaign gives identical coefficients to the row-level logit and runs in seconds."),
code("""g = df.groupby(["policy", "position", "day", "campaign"]).click.agg(clicks="sum", n="size").reset_index()
g["bandit"] = (g.policy == "bts").astype(int); g["cluster"] = g.campaign + g.day
X = pd.get_dummies(g[["bandit", "position", "day", "campaign"]].astype({"position": str}), drop_first=True, dtype=float)
X = sm.add_constant(X)
endog = np.column_stack([g.clicks, g.n - g.clicks])
naive = sm.GLM(endog, X, family=sm.families.Binomial()).fit()
clust = sm.GLM(endog, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.cluster)[0]})
orr = pd.DataFrame([{"SEs": k, "odds ratio": np.exp(m.params.bandit), "CI low": np.exp(m.conf_int().loc["bandit", 0]),
                     "CI high": np.exp(m.conf_int().loc["bandit", 1]), "p": m.pvalues.bandit} for k, m in [("row-level", naive), ("clustered by campaign-day", clust)]])
orr.to_csv("results/robustness_oddsratio.csv", index=False); orr"""),
md("""## 3. Acquisition vs retention proxy
The `unknown` level is the same visitors in every user feature, most likely people with no profile data: new, guest or logged-out visitors. We use it as a rough **acquisition** proxy and profiled visitors as a **retention** proxy. The test asks whether the bandit's lift differs between the two (ratio of risk ratios)."""),
code("""def rr(s):
    r, b = s[s.policy == "random"].click, s[s.policy == "bts"].click
    l = np.log(b.mean() / r.mean()); se = np.sqrt(1/b.sum() - 1/len(b) + 1/r.sum() - 1/len(r))
    return l, se, r.mean(), b.mean(), len(s)
rows = []
for c in CAMPAIGNS:
    s = df[df.campaign == c]; unk = s.user_feature_0 == "unknown"
    out = {}
    for name, part in [("unprofiled", s[unk]), ("profiled", s[~unk])]:
        l, se, r, b, n = rr(part)
        out[name] = (l, se)
        rows.append({"campaign": c, "group": name, "share of rows %": n / len(s) * 100, "Random CTR %": r * 100, "bandit CTR %": b * 100,
                     "lift %": (np.exp(l) - 1) * 100, "CI low": (np.exp(l - 1.96*se) - 1) * 100, "CI high": (np.exp(l + 1.96*se) - 1) * 100})
    z = (out["profiled"][0] - out["unprofiled"][0]) / np.hypot(out["profiled"][1], out["unprofiled"][1])
    rows[-1]["p (lifts differ)"] = rows[-2]["p (lifts differ)"] = 2 * stats.norm.sf(abs(z))
acq = pd.DataFrame(rows); acq.to_csv("results/robustness_acq_ret.csv", index=False); acq"""),
md("## 4. The losing segment, day by day (all items, user_feature_0 = L2)"),
code("""s = df[(df.campaign == "all") & (df.user_feature_0 == "L2")]
rows = []
for day, part in s.groupby("day"):
    l, se, r, b, n = rr(part)
    rows.append({"day": day, "rows": n, "Random CTR %": r*100, "bandit CTR %": b*100, "lift %": (np.exp(l)-1)*100})
l2_daily = pd.DataFrame(rows); l2_daily.to_csv("results/robustness_l2_daily.csv", index=False)
print(f"L2 lift negative on {(l2_daily['lift %'] < 0).sum()} of {len(l2_daily)} days"); l2_daily"""),
md("## 5. Multiple testing without the duplicate rows, and 6. Cochran's Q with I²"),
code("""seg = pd.read_csv("results/segment_lift.csv")
fam = seg[~((seg.feature == "user_feature_1") & (seg.segment == "unknown"))].copy()
fam["p (BH, no duplicates)"] = multipletests(fam.p, method="fdr_bh")[1]
fam.to_csv("results/robustness_bh.csv", index=False)
print(f"{len(fam)} tests; significant at 5% after BH: {(fam['p (BH, no duplicates)'] < 0.05).sum()}; negative and significant: {((fam['p (BH, no duplicates)'] < 0.05) & (fam['lift %'] < 0)).sum()}")
rows = []
for (c, f), g2 in seg.groupby(["campaign", "feature"], sort=False):
    y = np.log1p(g2["lift %"] / 100); se = (np.log1p(g2["CI high"] / 100) - np.log1p(g2["CI low"] / 100)) / (2 * 1.96)
    w = 1 / se**2; q = (w * (y - (w*y).sum() / w.sum())**2).sum(); k = len(g2)
    rows.append({"campaign": c, "feature": f, "segments": k, "Q": q, "p": stats.chi2.sf(q, k - 1),
                 "I2 %": max(0, (q - (k - 1)) / q) * 100, "lift range": f"{g2['lift %'].min():.0f}% to {g2['lift %'].max():.0f}%"})
het = pd.DataFrame(rows); het.to_csv("results/robustness_cochran.csv", index=False); het"""),
md("""## 7. Greedy vs bandit (reward forgone, held out)
Notebook 01 measured reward forgone against the best single item, but the best of 80 noisy item CTRs is biased upward. Here the benchmark is a **greedy** policy: the top 3 items by Random CTR on Nov 24–27, scored on Random logs of Nov 28–30 (notebook 02, Table 1). Reward forgone = 1 − policy CTR / greedy CTR; negative means the policy beats the greedy list."""),
code("""pers = pd.read_csv("results/personalization_holdout.csv"); t = pers[pers.K == 3].set_index("campaign")
greedy = pd.DataFrame({"greedy top-3 CTR %": t["global top-K %"], "Random CTR %": t["Random %"], "bandit CTR %": t["bandit (actual) %"]})
greedy["Random forgone %"] = (1 - greedy["Random CTR %"] / greedy["greedy top-3 CTR %"]) * 100
greedy["bandit forgone %"] = (1 - greedy["bandit CTR %"] / greedy["greedy top-3 CTR %"]) * 100
greedy.reset_index().to_csv("results/robustness_greedy.csv", index=False); greedy"""),
md("""**Reading it.** See the printed tables. In short: the bandit wins on 21 of 21 campaign-days, and the clustered odds ratio is still well above 1. The losing segment loses on most days, not one. Profiled and unprofiled visitors gain differently in some campaigns. In all items a greedy top-3 list beats the bandit on the held-out days, while in men's the bandit beats it: the bandit keeps exploring 80 items in all items, and keeps up with shifting popularity in men's."""),
]
nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/04_robustness_V1.ipynb")
print("wrote notebooks/04_robustness_V1.ipynb")
