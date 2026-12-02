"""Builds notebooks/01_zozo_ab_test_V1.ipynb. Run from the project folder:
python src/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/01_zozo_ab_test_V1.ipynb
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# ZOZOTOWN Open Bandit: A/B test of two recommendation policies (V1)

MGMTMSA 431 Internet Customer Analytics, team project (Yang Liu, Sharon Kim, Mo, Neil). V1 by Neil, November 16, 2026.

**Question.** ZOZOTOWN tested two ways to fill a three-slot recommendation widget for 7 days in November 2019: a uniform **Random** policy (control) and a **Bernoulli Thompson Sampling** bandit (treatment). Does the bandit raise click-through, why, and does the slot (left, center, right) matter?

**Stakeholder and course fit.** We take ZOZOTOWN's view. Recommendations are how a store turns a visit into engagement with products, which feeds both acquisition (first clicks and orders) and retention (reasons to come back). The course method is the A/B test, and the policies are the ones from the experiments lecture: equal allocation (Random) against Thompson Sampling, judged on reward forgone and on finding the best option.

**Hypotheses.**
- H1: Thompson Sampling gets a higher click-through rate than Random in every campaign.
- H2: Its gain comes from showing better items, not from matching items to users (Bernoulli TS ignores user features).
- H5 (the report's numbering): Under Random, the center slot gets more clicks than the edges for the same item. H3 and H4 (segments, profiled vs unprofiled visitors) are in notebooks 02 and 04.

**What V1 covers:** the data-quality checks from the project plan, the core A/B test, why the bandit wins, reward forgone, and the slot effect. **What it leaves for the team:** user-segment heterogeneity and off-policy evaluation (section 6).

Plan and background: the team's Google Doc "431 Internet Customer Project Plan".
""")

md("""
## 0. From raw data to the analysis table

The course asks for one notebook that goes from raw data to output. The cell below downloads the data (413 MB zip, 11 GB unzipped) if it isn't there yet, then keeps the columns we need in one parquet file (`src/prep_data.py`). It only runs once.
""")

code("""
import os, subprocess
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")  # run everything from the project folder
if not os.path.exists("data/raw/extracted/open_bandit_dataset"):
    subprocess.run(["sh", "get_data.sh"], check=True)
if not os.path.exists("data/obd_slim.parquet"):
    subprocess.run(["python", "src/prep_data.py"], check=True)
print("data ready")
""")

code("""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep

pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
BLUE, GRAY = "#2b6cb0", "#a0aec0"
CAMPAIGNS = ["all", "men", "women"]

df = pd.read_parquet("data/obd_slim.parquet")
df["policy"] = df["policy"].astype(str); df["campaign"] = df["campaign"].astype(str)
df["day"] = df["timestamp"].str[:10]          # timestamps are UTC; 7 full UTC days
print(f"{len(df):,} rows")
""")

md("""
## 1. Data quality

The data is tidy log data, so cleaning means checking that the experiment ran the way it should. Each row is one item shown in one slot, with a 0/1 click.
""")

code("""
paper = {("random","all"):1_374_327, ("random","men"):452_949, ("random","women"):864_585,
         ("bts","all"):12_168_084, ("bts","men"):4_077_727, ("bts","women"):7_765_497}
q = df.groupby(["policy","campaign"]).agg(rows=("click","size"), items=("item_id","nunique"),
        item_min=("item_id","min"), item_max=("item_id","max"))
q["paper_rows"] = [paper[i] for i in q.index]
q["dup_rows"] = [df[(df.policy==p)&(df.campaign==c)].duplicated().sum() for p,c in q.index]
q["nulls"] = df.isna().sum().sum()
print("click in {0,1}:", set(df.click.unique()), "| position in {1,2,3}:", set(df.position.unique()))
print("time window (UTC):", df.timestamp.min(), "to", df.timestamp.max())
q
""")

md("""
**Reading it.** Every check passes except two small ones:
- The bandit "all" file has 12,357,200 rows, 189,116 more than the paper's Table 1. We use the file and footnote the gap.
- There are 4,947 exact duplicate rows (same microsecond timestamp, item, slot and user), and 98% of the extra copies are clicks. They look like one click logged two or three times. We keep one row per impression, so our click rates run slightly below the paper's (for example 0.335% vs 0.347% for Random, all items). The cell below shows the lift barely moves either way.
""")

code("""
def lift_table(d):
    t = d.groupby(["campaign","policy"]).click.mean().unstack()*100
    return t.assign(lift=lambda x: (x.bts/x.random-1)*100)
before_tbl = lift_table(df)
dups = df.duplicated()
print(f"duplicate rows: {dups.sum():,}; share that are clicks: {df[dups].click.mean():.0%}")
df = df[~dups].reset_index(drop=True)
display(pd.concat({"with duplicates": before_tbl, "duplicates dropped": lift_table(df)}, axis=1).round(3))
""")

md("""
### 1.1 Randomization checks

If traffic was split at random, the Random share should be steady every day (a **sample-ratio** check), and the user mix should look the same under both policies (**covariate balance**). With millions of rows, any tiny gap is "significant", so the useful number is the size of the gap.
""")

code("""
split = (df.groupby(["campaign","day"]).policy.apply(lambda s: (s=="random").mean()*100).unstack(0))
display(split.round(2))

rows = []
for c in CAMPAIGNS:
    s = df[df.campaign==c]
    for f in ["user_feature_0","user_feature_1","user_feature_2","user_feature_3"]:
        # one level is hashed differently in the Random and bandit files, so compare the
        # sorted level shares (largest level vs largest level, and so on), not the raw hashes
        sh = {pol: s[s.policy==pol][f].astype(str).value_counts(normalize=True).sort_values(ascending=False).values
              for pol in ["random","bts"]}
        k = min(len(sh["random"]), len(sh["bts"]))
        rows.append({"campaign":c, "feature":f, "max share gap (pct pts)": abs(sh["bts"][:k]-sh["random"][:k]).max()*100})
pd.DataFrame(rows).pivot(index="feature", columns="campaign", values="max share gap (pct pts)").round(2)
""")

md("""
**Reading it.** Random gets 10% of traffic every day in every campaign, and the user mix looks the same under both policies. The split looks random, so a straight comparison of click rates is fair.

**Watch out:** the hashed user features don't use the same codes in both files. For example, a user_feature_0 level holding 35% of users has one hash under Random and a different hash under the bandit. Anyone doing segment analysis across policies has to map levels first (matching by share works here).
""")

code("""
p = df.groupby(["policy","campaign"]).propensity_score.agg(["min","median","max"])
p["1/items"] = [1/df[df.campaign==c].item_id.nunique() for _,c in p.index]
print("bandit rows with propensity < 0.001:", f"{((df.policy=='bts')&(df.propensity_score<1e-3)).mean()*100:.2f}%")
p
""")

md("""
Random propensities equal exactly 1 / items, as designed. Some bandit propensities are tiny (down to 0.000001). That only matters for off-policy evaluation, where they create extreme weights.
""")

md("## 2. The A/B test: does the bandit raise clicks?")

code("""
res = []
for c in CAMPAIGNS:
    s = df[df.campaign==c]; b = s[s.policy=="bts"].click; r = s[s.policy=="random"].click
    z, pval = proportions_ztest([b.sum(), r.sum()], [len(b), len(r)])
    lo, hi = confint_proportions_2indep(b.sum(), len(b), r.sum(), len(r), compare="ratio")
    res.append({"campaign":c, "random CTR %":r.mean()*100, "bandit CTR %":b.mean()*100,
                "lift %":(b.mean()/r.mean()-1)*100, "lift CI low":(lo-1)*100, "lift CI high":(hi-1)*100,
                "p-value":pval, "random rows":len(r), "bandit rows":len(b)})
ab = pd.DataFrame(res).set_index("campaign"); ab
""")

code("""
fig, ax = plt.subplots(figsize=(6.9, 3))
x = np.arange(3); w = 0.36
for i, (pol, col) in enumerate([("random", GRAY), ("bts", BLUE)]):
    rates, errs = [], []
    for c in CAMPAIGNS:
        y = df[(df.campaign==c)&(df.policy==pol)].click
        rates.append(y.mean()*100); errs.append(1.96*np.sqrt(y.mean()*(1-y.mean())/len(y))*100)
    ax.bar(x+(i-0.5)*w, rates, w, yerr=errs, color=col, label={"random":"Random","bts":"Thompson Sampling"}[pol], capsize=3)
ax.set_xticks(x, ["All items","Men's","Women's"]); ax.set_ylabel("click-through rate (%)")
ax.legend(frameon=False); ax.set_title("The bandit gets 32–43% more clicks in every campaign", loc="left")
plt.tight_layout(); plt.show()
""")

md("""
### 2.1 Robustness: is it the same every day?

The z-test treats every row as independent, but the same user can see many recommendations, so its standard errors are too small. Treating each day as one observation is a blunt but honest check.
""")

code("""
daily = df.groupby(["campaign","day","policy"]).click.mean().unstack()*100
daily["lift %"] = (daily.bts/daily.random-1)*100
summary = []
for c in CAMPAIGNS:
    d = daily.loc[c]
    t = stats.ttest_rel(d.bts, d.random)
    summary.append({"campaign":c, "days bandit wins": f"{(d.bts>d.random).sum()} of {len(d)}",
                    "mean daily lift %": d["lift %"].mean(), "paired t p-value (7 days)": t.pvalue})
display(pd.DataFrame(summary).set_index("campaign"))

fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.6), sharey=True)
for ax, c in zip(axes, CAMPAIGNS):
    d = daily.loc[c]; days = pd.to_datetime(d.index).strftime("%a")
    ax.plot(days, d.random, color=GRAY, marker="o", ms=3, label="Random")
    ax.plot(days, d.bts, color=BLUE, marker="o", ms=3, label="Thompson Sampling")
    ax.set_title({"all":"All items","men":"Men's","women":"Women's"}[c], fontsize=10); ax.tick_params(axis="x", labelsize=8)
axes[0].set_ylabel("CTR (%)"); axes[0].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.show()
""")

code("""
m = smf.logit("click ~ C(policy, Treatment('random')) + C(position) + C(day) + C(campaign)", data=df).fit(disp=0)
coef = m.params.filter(like="policy"); se = m.bse.filter(like="policy")
print(f"policy odds ratio, adjusted for slot, day and campaign: {np.exp(coef.iloc[0]):.3f} "
      f"(95% CI {np.exp(coef.iloc[0]-1.96*se.iloc[0]):.3f} to {np.exp(coef.iloc[0]+1.96*se.iloc[0]):.3f})")
""")

md("""
**Reading it.** The bandit wins on every day in every campaign (21 of 21), and adjusting for slot, day and campaign doesn't change the answer. The lift is real and stable.
""")

md("""
## 3. Why does the bandit win?

Bernoulli Thompson Sampling ignores who the user is. It learns which items get clicked and shows those more. So the question is whether its gain comes only from **which items** it shows. Test: take the bandit's item mix, give each item the click rate it earned under Random, and see how much of the lift that explains.
""")

code("""
rows = []
for c in CAMPAIGNS:
    s = df[df.campaign==c]
    item_ctr_random = s[s.policy=="random"].groupby("item_id").click.mean()
    mix = s[s.policy=="bts"].item_id.value_counts(normalize=True)
    expected = (mix * item_ctr_random.reindex(mix.index)).sum()
    r, b = s[s.policy=="random"].click.mean(), s[s.policy=="bts"].click.mean()
    rows.append({"campaign":c, "random CTR %":r*100, "bandit items at random CTRs %":expected*100,
                 "bandit actual %":b*100, "share of lift from item mix %":(expected-r)/(b-r)*100,
                 "top-5 items' share of bandit slots %":mix.nlargest(5).sum()*100})
mixres = pd.DataFrame(rows).set_index("campaign"); mixres
""")

code("""
s = df[df.campaign=="all"]
mix = s[s.policy=="bts"].item_id.value_counts(normalize=True).sort_values(ascending=False)*100
fig, ax = plt.subplots(figsize=(6.9, 2.6))
ax.bar(range(len(mix)), mix.values, color=[BLUE]*5+[GRAY]*(len(mix)-5))
ax.axhline(100/80, color="black", lw=0.8, ls="--"); ax.text(len(mix)-1, 100/80+0.4, "Random: 1.25% each", ha="right", fontsize=8)
ax.set_xlabel("items, ranked by how often the bandit showed them"); ax.set_ylabel("share of slots (%)")
ax.set_title("All items: the bandit puts 5 of 80 items in ~40% of slots", loc="left")
plt.tight_layout(); plt.show()
""")

md("""
**Reading it.** The bandit's item mix explains all of its lift for all items and women's, and about 80% for men's. It wins by finding the few items people click and showing them far more often, not by matching items to users. For ZOZO, that means a simple "most-clicked" list would capture most of this gain, and personalization is the untested next step.
""")

md("""
### 3.1 Reward forgone: the lecture's yardstick on real data

The experiments lecture compared equal allocation with greedy and Thompson Sampling in simulation, using **reward forgone** (the share of achievable clicks lost compared with always showing the best option) and whether the policy **finds the best option**. ZOZO ran the same contest for real. We use Random's per-item click rates as the "true" rates. Caveat: with three slots, "always show the best item" isn't fully possible, so this is an upper bound.
""")

code("""
rows = []
for c in CAMPAIGNS:
    s = df[df.campaign==c]
    true_ctr = s[s.policy=="random"].groupby("item_id").click.agg(["mean","size"])
    best_item, best = true_ctr["mean"].idxmax(), true_ctr["mean"].max()
    mix = s[s.policy=="bts"].item_id.value_counts(normalize=True)
    top3_true = true_ctr["mean"].nlargest(3).index
    rows.append({"campaign":c, "best item CTR % (Random)":best*100,
                 "reward forgone, Random %":(1-s[s.policy=="random"].click.mean()/best)*100,
                 "reward forgone, bandit %":(1-s[s.policy=="bts"].click.mean()/best)*100,
                 "bandit's most-shown item":mix.idxmax(), "Random's best item":best_item,
                 "bandit's top 3 overlap with Random's top 3":len(set(mix.nlargest(3).index)&set(top3_true))})
pd.DataFrame(rows).set_index("campaign")
""")

md("""
**Reading it.** Compare with the lecture's simulation table (equal allocation forgoes 33% of reward on the 1%-2%-3% menu). Note that Random's per-item rates rest on only 10,000 to 25,000 views per item, so "Random's best item" is itself noisy; check the confidence intervals before claiming the bandit missed it.
""")

md("""
## 4. Does the slot matter?

Under the Random policy, items land in slots at random, so any click gap between left, center and right is caused by the slot. The logit includes item fixed effects as a precision control.
""")

code("""
r = df[df.policy=="random"]
display((r.groupby(["campaign","position"]).click.mean().unstack()*100).rename(columns={1:"left",2:"center",3:"right"}))
rows = []
for c in CAMPAIGNS:
    m = smf.logit("click ~ C(position) + C(item_id)", data=r[r.campaign==c]).fit(disp=0, cov_type="HC1")
    for k, name in [("C(position)[T.2]","center vs left"), ("C(position)[T.3]","right vs left")]:
        rows.append({"campaign":c, "comparison":name, "odds ratio":np.exp(m.params[k]), "p-value":m.pvalues[k]})
pd.DataFrame(rows).set_index(["campaign","comparison"])
""")

md("""
**Reading it.** The slot makes almost no difference. The one exception is the right slot in the men's campaign, with about 13% lower odds of a click (p ≈ 0.008). That just survives a Bonferroni correction for 6 tests (0.05 / 6 = 0.0083), so it's a real but narrow finding. This is a null result worth reporting: on this widget, ZOZO can't gain much by moving items between slots.
""")

md("## 5. What it's worth")

code("""
v = ab[["random CTR %","bandit CTR %"]].copy()
v["extra clicks per 1M recommendations"] = (v["bandit CTR %"]-v["random CTR %"])/100*1e6
v
""")

code("""
for c in CAMPAIGNS:
    s = df[df.campaign==c]; n_r = (s.policy=="random").sum()
    lost = n_r*(ab.loc[c,"bandit CTR %"]-ab.loc[c,"random CTR %"])/100
    print(f"{c}: keeping Random on 10% of traffic cost about {lost:,.0f} clicks over 7 days")
""")

md("""
The line above is the price ZOZO paid to keep a clean control group: the experiment cost of learning, in the lecture's language. The data has clicks only, so turning this into revenue needs assumptions (click-to-order rate, order value) that we must state in the report. Placeholder for the team to agree on.
""")

md("""
## 6. Findings so far and next steps

**Findings (V1)**
1. The bandit lifts click-through by 32–43% in all three campaigns. It wins on all 7 days and survives adjustment for slot, day and campaign.
2. Almost all of the lift comes from which items it shows. It concentrates on a handful of popular items and doesn't personalize.
3. H5 is not supported: slot position has almost no causal effect on clicks, except possibly a weaker right slot for men.
4. The experiment looks clean: a steady 10/90 split and balanced users across policies.

**Next steps (open for the team)**
- **Acquisition and retention framing:** the report must tie clicks to acquiring or keeping customers. Agree on the wording early.
- **Heterogeneity (plan §2):** does the lift differ by user segment (user_feature_0–3, 9 to 16 levels each) and item price (item_feature_0)? Policy × segment interactions with Benjamini–Hochberg. Given finding 2, segments where the popular items fit poorly should show a smaller lift.
- **Off-policy evaluation (plan §3):** estimate the bandit's CTR from Random logs only and compare with its real 0.478%. Done in notebook 03.
- **Business value (§5):** agree on the conversion and order-value assumptions.
- **Report:** 8-page executive summary + 3-page appendix, due Tue Dec 15, 11:59pm.

Caveat: there is no user ID, so we can't cluster standard errors by user. The day-level check in 2.1 is our robustness answer.
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/01_zozo_ab_test_V1.ipynb")
print("written")
