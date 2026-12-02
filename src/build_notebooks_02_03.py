"""Builds notebooks/02_heterogeneity_V1.ipynb and notebooks/03_ope_V1.ipynb.
Run from the project folder after notebook 01 (which builds data/obd_slim.parquet):
python src/build_notebooks_02_03.py && jupyter nbconvert --to notebook --execute --inplace notebooks/02_*.ipynb notebooks/03_*.ipynb
"""
import nbformat as nbf


def build(path, cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = [nbf.v4.new_markdown_cell(s.strip()) if k == "md" else nbf.v4.new_code_cell(s.strip())
                   for k, s in cells]
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, path)


SETUP = """
import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")  # run everything from the project folder
sys.path.insert(0, "src")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests
from zozo import load, align_user_features, item_context, CAMPAIGNS, UF
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
BLUE, GRAY, RED = "#2b6cb0", "#a0aec0", "#c53030"
os.makedirs("results", exist_ok=True)
if not os.path.exists("data/obd_clean.parquet"):
    align_user_features(load()).to_parquet("data/obd_clean.parquet")
df = pd.read_parquet("data/obd_clean.parquet")
print(f"{len(df):,} rows")
"""

# ---------------------------------------------------------------- 02
build("notebooks/02_heterogeneity_V1.ipynb", [
("md", """
# 02. Who gains from the bandit, and would personalization do better? (V1)

Notebook 01 found that the bandit wins by showing a few popular items to everyone (H2). If that's true, users whose taste differs from the crowd should gain less, or even lose. This notebook tests that, then asks the business question that follows: would picking items **per user segment** beat one global list?

**Data step.** The hashed user features don't match between the Random and bandit files. The mismatched level is the same visitors in all four (35% of all-items rows, 29% of men's, 23% of women's; 30% overall) features, so it looks like users with no profile data. `align_user_features()` in `src/zozo.py` maps it within each campaign and labels it `unknown`; the other levels become L1, L2, … by size. Segments are compared **within** a campaign only, because hashes also differ across campaigns.
"""),
("code", SETUP),
("code", """
# The 'unknown' level is the same users in every feature
pd.crosstab(df.user_feature_0 == "unknown", df.user_feature_3 == "unknown")
"""),
("md", "## 1. Lift by user segment"),
("code", """
rows = []
for c in CAMPAIGNS:
    s = df[df.campaign == c]
    for f in ["user_feature_0", "user_feature_1"]:
        for lv, g in s.groupby(f):
            r, b = g[g.policy == "random"].click, g[g.policy == "bts"].click
            if len(r) < 2000 or r.sum() < 10:
                continue
            # log risk ratio and its standard error
            lrr = np.log(b.mean() / r.mean())
            se = np.sqrt(1/b.sum() - 1/len(b) + 1/r.sum() - 1/len(r))
            rows.append({"campaign": c, "feature": f, "segment": lv, "user share %": len(r)/(s.policy=="random").sum()*100,
                         "random CTR %": r.mean()*100, "bandit CTR %": b.mean()*100,
                         "lift %": (np.exp(lrr)-1)*100, "CI low": (np.exp(lrr-1.96*se)-1)*100,
                         "CI high": (np.exp(lrr+1.96*se)-1)*100, "p": 2*stats.norm.sf(abs(lrr/se))})
seg = pd.DataFrame(rows)
seg["p (BH)"] = multipletests(seg.p, method="fdr_bh")[1]
seg.to_csv("results/segment_lift.csv", index=False)
seg.round(3)
"""),
("code", """
# Does the lift differ across segments? Test: lift in each segment vs. the campaign's other users
het = []
for (c, f), g in seg.groupby(["campaign", "feature"]):
    w = 1 / ((np.log1p(g["CI high"]/100) - np.log1p(g["CI low"]/100)) / (2*1.96))**2
    y = np.log1p(g["lift %"]/100)
    q = (w * (y - (w*y).sum()/w.sum())**2).sum()   # Cochran's Q
    het.append({"campaign": c, "feature": f, "segments": len(g), "Cochran Q": q, "p (same lift everywhere)": stats.chi2.sf(q, len(g)-1)})
pd.DataFrame(het).round(4)
"""),
("code", """
s = seg[(seg.campaign == "all") & (seg.feature == "user_feature_0")].sort_values("user share %", ascending=False)
fig, ax = plt.subplots(figsize=(6.9, 2.8))
cols = [RED if h < 0 else BLUE for h in s["CI high"]]
ax.barh(s.segment, s["lift %"], color=cols, xerr=[s["lift %"]-s["CI low"], s["CI high"]-s["lift %"]], capsize=3)
ax.axvline(0, color="black", lw=0.8)
for y, (lift, sh) in enumerate(zip(s["lift %"], s["user share %"])):
    ax.text(max(lift, 0) + 3, y, f"{sh:.0f}% of users", va="center", fontsize=8)
ax.set_xlabel("bandit lift over Random (%)"); ax.invert_yaxis()
ax.set_title("All items: the bandit hurts one segment (user_feature_0 = L2)", loc="left")
plt.tight_layout(); plt.show()
"""),
("md", """
**Reading it.** The lift is not the same for everyone (Cochran's Q test). The clearest case is the all-items campaign: users in user_feature_0 = L2 (about 11% of users) click **less** under the bandit than under Random. The popular items the bandit pushes don't suit them, so for them the bandit is worse than chance. Men's and women's campaigns show smaller differences between segments.
"""),
("md", """
## 2. Would per-segment item lists beat one global list?

A fair test has to avoid picking winners and grading them on the same data. So we learn on the Random logs from **Nov 24–27** and evaluate on the Random logs from **Nov 28–30**. Because Random shows every item with equal probability, the held-out click rate of the rows that happen to show a policy's chosen items is an unbiased estimate (IPW) of that policy's click rate.

- **Global top-K:** the K items with the highest click rate, the same for everyone.
- **Segment top-K:** the K best items within each user_feature_0 segment (falls back to the global list for segments with fewer than 5,000 training rows).
- **Bandit (actual):** the bandit's real click rate on the same held-out days.
"""),
("code", """
train = ["2019-11-24", "2019-11-25", "2019-11-26", "2019-11-27"]
def policy_value(te, top_of):
    \"\"\"IPW value of 'show uniformly from top_of(row's segment)' on uniform-random logs, with a 95% CI.\"\"\"
    sel = pd.concat([g[g.item_id.isin(top_of(lv))] for lv, g in te.groupby("user_feature_0")])
    # weight each segment by its share of held-out traffic
    w = te.user_feature_0.value_counts(normalize=True)
    m = sel.groupby("user_feature_0").click.agg(["mean", "size"])
    v = (m["mean"] * w.reindex(m.index)).sum()
    se = np.sqrt(((w.reindex(m.index)**2) * m["mean"]*(1-m["mean"]) / m["size"]).sum())
    return v*100, (v-1.96*se)*100, (v+1.96*se)*100, int(sel.click.sum())

rows = []
for c in CAMPAIGNS:
    s = df[df.campaign == c]; R = s[s.policy == "random"]
    tr, te = R[R.day.isin(train)], R[~R.day.isin(train)]
    bandit = s[(s.policy == "bts") & ~s.day.isin(train)].click.mean()*100
    for K in [3, 5]:
        glob = tr.groupby("item_id").click.mean().nlargest(K).index
        seg_top = {lv: (g.groupby("item_id").click.mean().nlargest(K).index if len(g) >= 5000 else glob)
                   for lv, g in tr.groupby("user_feature_0")}
        gv = policy_value(te, lambda lv: glob)
        sv = policy_value(te, lambda lv: seg_top.get(lv, glob))
        rows.append({"campaign": c, "K": K, "Random %": te.click.mean()*100, "bandit (actual) %": bandit,
                     "global top-K %": gv[0], "global CI": f"{gv[1]:.3f}–{gv[2]:.3f}",
                     "segment top-K %": sv[0], "segment CI": f"{sv[1]:.3f}–{sv[2]:.3f}",
                     "segment vs global %": (sv[0]/gv[0]-1)*100,
                     "global held-out clicks": gv[3], "segment held-out clicks": sv[3]})
pers = pd.DataFrame(rows); pers.to_csv("results/personalization_holdout.csv", index=False)
pers.round(3)
"""),
("code", """
# Paired comparison: segment lists minus one global list, scored on the SAME held-out rows.
# The difference is a linear combination of clicks, so its variance counts the overlap
# between the two lists (rows showing items on both lists cancel). Assumes impressions are independent.
def paired_diff(te, glob, seg_top):
    w = te.user_feature_0.value_counts(normalize=True)
    d = var = 0.0
    for lv, g in te.groupby("user_feature_0"):
        S, Gl = set(seg_top.get(lv, glob)), set(glob)
        cell = g.groupby("item_id").click.agg(["sum", "size"])
        inS, inG = cell.index.isin(list(S)), cell.index.isin(list(Gl))
        coef = inS / cell["size"][inS].sum() - inG / cell["size"][inG].sum()
        pj = cell["sum"] / cell["size"]
        d += w[lv] * (coef * cell["sum"]).sum()
        var += w[lv]**2 * (coef**2 * cell["size"] * pj * (1 - pj)).sum()
    se = np.sqrt(var)
    return d*100, (d - 1.96*se)*100, (d + 1.96*se)*100

prow = []
for c in CAMPAIGNS:
    s = df[df.campaign == c]; R = s[s.policy == "random"]
    tr, te = R[R.day.isin(train)], R[~R.day.isin(train)]
    for K in [3, 5]:
        glob = tr.groupby("item_id").click.mean().nlargest(K).index
        seg_top = {lv: (g.groupby("item_id").click.mean().nlargest(K).index if len(g) >= 5000 else glob)
                   for lv, g in tr.groupby("user_feature_0")}
        diff, lo, hi = paired_diff(te, glob, seg_top)
        row = {"campaign": c, "K": K, "diff pp": diff, "diff CI low": lo, "diff CI high": hi}
        for day, t in te.groupby("day"):   # each held-out day on its own
            gv, sv = policy_value(t, lambda lv: glob), policy_value(t, lambda lv: seg_top.get(lv, glob))
            row[f"segment vs global % {day[5:]}"] = (sv[0]/gv[0] - 1)*100
        prow.append(row)
paired = pd.DataFrame(prow); paired.to_csv("results/personalization_paired.csv", index=False)
paired.round(3)
"""),
("md", """
**Reading it.** `diff pp` is segment minus global in percentage points of CTR, with a 95% interval that accounts for both lists being scored on the same rows. An interval above zero means the segment lists win on these held-out days. The per-day columns show whether the gain holds on each of Nov 28, 29 and 30 or rests on one day. Three days is a short holdout, so read the size of the gain as rough.
"""),
("md", """
**Reading it.** In the all-items campaign (80 items, the most varied audience), per-segment top-3 lists get about 29% more clicks than the global list on held-out days (0.71% vs 0.55%), and the segment list's interval sits entirely above the bandit's real click rate (0.48%). The segment and global intervals overlap, so the gain is likely but not certain. In the men's and women's campaigns (34 and 46 items), segment lists don't help; one global list is as good. The estimates rest on a few thousand held-out views per list, so the confidence intervals are wide. Treat the size of the gain as rough, and the direction as the finding.
"""),
("md", "## 3. Item price"),
("code", """
rows = []
for c in CAMPAIGNS:
    x = item_context(c).set_index("item_id").item_feature_0
    s = df[df.campaign == c]
    ctr = s[s.policy == "random"].groupby("item_id").click.mean()
    share = s[s.policy == "bts"].item_id.value_counts(normalize=True)
    r1 = stats.spearmanr(x.reindex(ctr.index), ctr); r2 = stats.spearmanr(x.reindex(share.index), share)
    rows.append({"campaign": c, "items": len(x), "corr(price feature, item CTR)": r1.statistic, "p": r1.pvalue,
                 "corr(price feature, bandit's share)": r2.statistic, "p ": r2.pvalue})
pd.DataFrame(rows).round(3)
"""),
("md", """
**Reading it.** item_feature_0 is the only numeric item feature (standardized; the dataset documentation and our plan treat it as price). It has no link to an item's click rate or to how often the bandit shows it, in any campaign. Price doesn't explain who wins or loses here.
"""),
("md", """
## Summary
1. The bandit's lift varies by user segment. In the all-items campaign, it **lowers** clicks for about 11% of users.
2. Per-segment item lists beat one global list on held-out days in the all-items campaign, but not in the smaller men's and women's catalogs.
3. Item price (item_feature_0) is unrelated to clicks and to the bandit's choices.
"""),
])

# ---------------------------------------------------------------- 03
build("notebooks/03_ope_V1.ipynb", [
("md", """
# 03. Off-policy evaluation: could ZOZO have predicted the bandit's result without running it? (V1)

Running a live test costs clicks (notebook 01: about 4,000 over the week). **Off-policy evaluation (OPE)** estimates how a new policy would do using only logs from an old one. ZOZO's data lets us check OPE against the truth: estimate the bandit's click rate from the **Random** logs alone, then compare with what the bandit actually got.

**Estimators.** For a logged row with item *a* in slot *k*, the Random policy chose it with probability 1/n (n items). The bandit chose *a* in slot *k* with probability π(a|k), measured from its own logs.
- **IPW (inverse propensity weighting):** average of click × π(a|k) / (1/n). Rows the bandit would show often count more.
- **SNIPW:** IPW divided by the average weight, which lowers variance.
- **DM (direct method):** predict each item-slot click rate from the logs, then average under the bandit's item mix.
- **DR (doubly robust):** DM plus an IPW correction of DM's errors.

Here the DM model is the item × slot average, which fits the logs perfectly, so DR's correction is zero and DM = DR. Confidence intervals come from 300 bootstrap draws.
"""),
("md", """
**Caveat from the team review.** The evaluation policy here is the bandit's own item-by-slot shares over the whole week, so this is not a prediction made before launch. With uniform logging and a policy that ignores user features, IPW reduces to the item-mix calculation in notebook 01, so the two are one result, not two. Read this notebook as a replication of the benchmark in Saito et al. (2021). A real pre-launch test would simulate the bandit on Nov 24–27 only (for example with the `obp` package) and score it on Nov 28–30. That is open work in the README.
"""),
("code", SETUP),
("code", """
rng = np.random.default_rng(42)
def estimates(a, n):
    w = a.pe * n; N = a["size"].sum(); q = a["sum"] / a["size"]
    ipw = (w * a["sum"]).sum() / N
    snipw = (w * a["sum"]).sum() / (w * a["size"]).sum()
    dm = (a.pe * q).groupby(a.position).sum().mean()
    dr = dm + (w * (a["sum"] - a["size"] * q)).sum() / N
    return np.array([ipw, snipw, dm, dr])

rows = []
for c in CAMPAIGNS:
    s = df[df.campaign == c]; n = s.item_id.nunique()
    R, B = s[s.policy == "random"], s[s.policy == "bts"]
    pe = B.groupby("position").item_id.value_counts(normalize=True)
    agg = R.groupby(["position", "item_id"]).click.agg(["sum", "size"]).reset_index()
    agg["pe"] = [pe.get((p, a), 0.0) for p, a in zip(agg.position, agg.item_id)]
    point = estimates(agg, n)
    boots = []
    for _ in range(300):
        b = agg.copy(); b["size"] = rng.poisson(agg["size"])
        b["sum"] = rng.binomial(b["size"], (agg["sum"] / agg["size"]).clip(0, 1)); b = b[b["size"] > 0]
        boots.append(estimates(b, n))
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    truth = B.click.mean()
    for i, name in enumerate(["IPW", "SNIPW", "DM", "DR"]):
        rows.append({"campaign": c, "estimator": name, "estimate %": point[i]*100, "CI low": lo[i]*100, "CI high": hi[i]*100,
                     "bandit actual %": truth*100, "error %": (point[i]/truth - 1)*100,
                     "actual inside CI": lo[i] <= truth <= hi[i]})
ope = pd.DataFrame(rows); ope.to_csv("results/ope.csv", index=False)
ope.round(3)
"""),
("code", """
o = ope[ope.estimator == "SNIPW"].set_index("campaign")
fig, ax = plt.subplots(figsize=(6.9, 2.6))
x = np.arange(3)
ax.errorbar(x - 0.1, o["estimate %"], yerr=[o["estimate %"]-o["CI low"], o["CI high"]-o["estimate %"]],
            fmt="o", color=BLUE, capsize=4, label="predicted from Random logs (SNIPW, 95% CI)")
ax.scatter(x + 0.1, o["bandit actual %"], color="black", marker="D", label="bandit's actual CTR", zorder=3)
ax.set_xticks(x, ["All items", "Men's", "Women's"]); ax.set_ylabel("CTR (%)"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Random logs predict the bandit's click rate closely", loc="left")
plt.tight_layout(); plt.show()
"""),
("md", """
**Reading it.** For all items and women's, every estimator lands within 1% of the bandit's real click rate. For men's, they come in 6–8% low, and the actual rate sits at the edge of the confidence interval (just outside for IPW, just inside for the others). That matches notebook 01: in men's, item mix explains about 80% of the bandit's lift, so something beyond the item mix (likely which items it pairs with which slot over time) adds clicks that a slot-by-item average can't see.
"""),
("md", """
## The reverse direction: why keep a Random group at all?

Can we estimate Random's click rate from the **bandit's** logs? The weights become (1/n) / bandit propensity, and the bandit gives some items tiny propensities.
"""),
("code", """
rows = []
for c in CAMPAIGNS:
    s = df[df.campaign == c]; n = s.item_id.nunique()
    R, B = s[s.policy == "random"], s[s.policy == "bts"]
    w = (1/n) / B.propensity_score
    top = np.sort(w.values)[-len(w)//100:]
    rows.append({"campaign": c, "Random actual %": R.click.mean()*100,
                 "IPW from bandit logs %": (w*B.click).mean()*100,
                 "SNIPW from bandit logs %": (w*B.click).sum()/w.sum()*100,
                 "largest weight": w.max(), "share of weight in top 1% of rows %": top.sum()/w.sum()*100})
rev = pd.DataFrame(rows); rev.to_csv("results/ope_reverse.csv", index=False)
rev.round(3)
"""),
("md", """
**Reading it.** The point estimates land near the truth, but they rest on a handful of rows: the top 1% of rows carry close to 40% of the total weight, and single rows get weights in the tens of thousands. One or two extra clicks among those rows would swing the answer. Logs from a policy that explores evenly (Random) make OPE reliable; logs from a policy that has mostly stopped exploring (the bandit) don't. That's the business case for keeping a small random slice of traffic.
"""),
("md", """
## Summary
1. From the Random logs alone, OPE predicts the bandit's click rate within 1% (all items, women's) and 6–8% (men's).
2. The reverse (bandit logs to Random) works on average but leans on a few extreme weights.
3. Implication for ZOZO: a small, permanent random slice makes it possible to test new recommenders offline before risking live traffic.
"""),
])
print("written")
