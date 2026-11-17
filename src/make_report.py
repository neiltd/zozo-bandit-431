"""Builds the V1 report (Word + PDF) from the data and the notebooks' results/*.csv.
Run from the project folder after notebooks 01-03: python src/make_report.py
Uses Neil's house style helpers (doc-style skill, house_doc.py)."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

sys.path.insert(0, "src")
sys.path.insert(0, os.path.expanduser("~/.claude/skills/doc-style/scripts"))
from zozo import CAMPAIGNS
from house_doc import (new_doc, title_block, h1, h2, para, bullet, caption, figure, save,
                       apply_chart_style, chart_figsize)
import house_doc
from docx.shared import Inches


def table(doc, header, rows, widths_in=None, body_pt=9.5):
    """house_doc.table, plus fixed column widths that LibreOffice respects."""
    t = house_doc.table(doc, header, rows, widths_in, body_pt)
    if widths_in:
        t.autofit = False
        for col, w in zip(t.columns, widths_in):
            col.width = Inches(w)
    return t

OUT = Path("report/V1"); FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
NAME = "MGMTMSA 431_Final Project_V1"
apply_chart_style(plt)
BLUE, GRAY, RED, BLACK = "#2b6cb0", "#a0aec0", "#c53030", "#1a202c"
LABEL = {"all": "All items", "men": "Men's", "women": "Women's"}

# ------------------------------------------------------------------ numbers
df = pd.read_parquet("data/obd_clean.parquet", columns=["item_id", "position", "click", "policy", "campaign", "day"])
seg = pd.read_csv("results/segment_lift.csv")
pers = pd.read_csv("results/personalization_holdout.csv")
ope = pd.read_csv("results/ope.csv")
rev = pd.read_csv("results/ope_reverse.csv")

ab = {}
for c in CAMPAIGNS:
    s = df[df.campaign == c]; r = s[s.policy == "random"].click; b = s[s.policy == "bts"].click
    lrr = np.log(b.mean() / r.mean()); se = np.sqrt(1/b.sum() - 1/len(b) + 1/r.sum() - 1/len(r))
    item_r = s[s.policy == "random"].groupby("item_id").click.mean()
    mix = s[s.policy == "bts"].item_id.value_counts(normalize=True)
    exp_ctr = (mix * item_r.reindex(mix.index)).sum()
    days = s.groupby(["day", "policy"]).click.mean().unstack()
    ab[c] = dict(r=r.mean(), b=b.mean(), nr=len(r), nb=len(b), rows=len(s),
                 lift=np.exp(lrr) - 1, lo=np.exp(lrr - 1.96*se) - 1, hi=np.exp(lrr + 1.96*se) - 1,
                 mix_share=(exp_ctr - r.mean()) / (b.mean() - r.mean()), exp=exp_ctr, top5=mix.nlargest(5).sum(),
                 days_won=int((days.bts > days.random).sum()), best=item_r.max(), mix=mix, daily=days)
A = pd.DataFrame(ab).T

slot = []
for c in CAMPAIGNS:
    R = df[(df.campaign == c) & (df.policy == "random")]
    m = smf.logit("click ~ C(position) + C(item_id)", data=R).fit(disp=0, cov_type="HC1")
    rates = R.groupby("position").click.mean() * 100
    for k, name in [(2, "Center vs left"), (3, "Right vs left")]:
        key = f"C(position)[T.{k}]"
        slot.append([LABEL[c], name, f"{rates[1]:.3f}%", f"{rates[k]:.3f}%", f"{np.exp(m.params[key]):.2f}", f"{m.pvalues[key]:.3f}"])

# business value: whole widget on the bandit vs whole widget on Random, per week of traffic
value = {c: A.loc[c, "rows"] * (A.loc[c, "b"] - A.loc[c, "r"]) for c in CAMPAIGNS}
extra_week = sum(value.values())
cost_control = sum(A.loc[c, "nr"] * (A.loc[c, "b"] - A.loc[c, "r"]) for c in CAMPAIGNS)
p = lambda x, d=1: f"{x*100:.{d}f}%"

# ------------------------------------------------------------------ charts
def savefig(fig, name):
    path = FIG / name; fig.savefig(path); plt.close(fig); return path

fig, ax = plt.subplots(figsize=chart_figsize(2.6))
x = np.arange(3); w = 0.36
for i, (pol, col, lab) in enumerate([("r", GRAY, "Random (control)"), ("b", BLUE, "Thompson Sampling (treatment)")]):
    n = A[f"n{pol}"].astype(float); m = A[pol].astype(float)
    ax.bar(x + (i - .5)*w, m*100, w, color=col, label=lab, yerr=1.96*np.sqrt(m*(1-m)/n)*100, capsize=3)
for j, c in enumerate(CAMPAIGNS):
    ax.text(j + w/2, A.loc[c, "b"]*100 + 0.04, f"+{A.loc[c,'lift']*100:.0f}%", ha="center", fontsize=9)
ax.set_xticks(x, [LABEL[c] for c in CAMPAIGNS]); ax.set_ylabel("click-through rate (%)"); ax.set_ylim(0, 0.8)
ax.legend(frameon=False, loc="upper left"); ax.grid(axis="x", visible=False)
c1 = savefig(fig, "c1_lift.png")

mix = A.loc["all", "mix"].sort_values(ascending=False) * 100
fig, ax = plt.subplots(figsize=chart_figsize(2.4))
ax.bar(range(len(mix)), mix.values, color=[BLUE]*5 + [GRAY]*(len(mix) - 5), width=0.8)
ax.axhline(100/80, color=BLACK, lw=0.8, ls="--"); ax.text(78, 100/80 + 0.5, "Random: 1.25% each", ha="right", fontsize=9)
ax.set_xlabel("80 items, ranked by how often the bandit showed them"); ax.set_ylabel("share of slots (%)")
ax.grid(axis="x", visible=False)
c2 = savefig(fig, "c2_concentration.png")

s0 = seg[(seg.campaign == "all") & (seg.feature == "user_feature_0")].sort_values("user share %", ascending=False)
s0 = s0[s0["user share %"] > 1]
fig, ax = plt.subplots(figsize=chart_figsize(1.9))
names = [f"{sg} ({sh:.0f}% of users)" for sg, sh in zip(s0.segment, s0["user share %"])]
ax.barh(names, s0["lift %"], color=[RED if h < 0 else BLUE for h in s0["CI high"]],
        xerr=[s0["lift %"] - s0["CI low"], s0["CI high"] - s0["lift %"]], capsize=3, height=0.6)
ax.axvline(0, color=BLACK, lw=0.8); ax.invert_yaxis(); ax.set_xlabel("bandit lift over Random (%), 95% CI")
ax.grid(axis="y", visible=False)
c3 = savefig(fig, "c3_segments.png")

o = ope[ope.estimator == "SNIPW"].set_index("campaign")
fig, ax = plt.subplots(figsize=chart_figsize(2.3))
ax.errorbar(x - 0.08, o["estimate %"], yerr=[o["estimate %"] - o["CI low"], o["CI high"] - o["estimate %"]],
            fmt="o", color=BLUE, capsize=4, label="predicted from Random logs only (95% CI)")
ax.scatter(x + 0.08, o["bandit actual %"], color=BLACK, marker="D", s=28, label="bandit's actual click rate", zorder=3)
ax.set_xticks(x, [LABEL[c] for c in CAMPAIGNS]); ax.set_ylabel("click-through rate (%)"); ax.set_ylim(0.4, 0.75)
ax.legend(frameon=False, loc="upper left"); ax.grid(axis="x", visible=False)
c4 = savefig(fig, "c4_ope.png")

fig, axes = plt.subplots(1, 3, figsize=chart_figsize(2.2), sharey=True)
for axx, c in zip(axes, CAMPAIGNS):
    d = A.loc[c, "daily"]; lab = pd.to_datetime(d.index).strftime("%d")
    axx.plot(lab, d.random*100, color=GRAY, marker="o", ms=3, label="Random")
    axx.plot(lab, d.bts*100, color=BLUE, marker="o", ms=3, label="Thompson Sampling")
    axx.set_title(LABEL[c], fontsize=10); axx.set_xlabel("Nov 2019")
axes[0].set_ylabel("CTR (%)"); axes[0].legend(frameon=False, fontsize=9)
cA = savefig(fig, "cA_daily.png")

# ------------------------------------------------------------------ document
doc = new_doc(line_spacing=1.0)
title_block(doc, ["MGMTMSA 431 Internet Customer Analytics",
                  "Who wins when a recommender learns? Evidence from ZOZOTOWN's bandit experiment"],
            "Mohamed Ali, Thanapol Doungsaeng, Sharon Kim, Yang Liu, November 2026", size=13)

h1(doc, "1. Question")
para(doc, "ZOZOTOWN, Japan's largest online fashion store, shows a small recommendation widget with three item slots. "
     "Which items fill those slots decides which products a visitor discovers, and discovery is how a store turns a visit into a first order "
     "(acquisition) and gives a customer a reason to come back (retention). In November 2019, ZOZO tested two ways to fill the widget: "
     "showing items at random, and a Thompson Sampling bandit that learns from clicks which items to show more often.")
para(doc, "We take ZOZO's view and ask three questions. Does the bandit win more clicks than random recommendations? Why does it win, and does it win "
     "for every customer? And what should ZOZO do next with its recommender?")

h1(doc, "2. Data")
para(doc, f"We use the full Open Bandit Dataset [1], which ZOZO released from this experiment. It has {len(df)/1e6:.1f} million rows after cleaning. "
     "Each row is one item shown in one slot, with whether the visitor clicked, the probability that the policy picked that item for that slot (the propensity score), "
     "four hashed user features and the item's identity. The test ran for 7 days (November 24 to 30, 2019) in three separate campaigns: all items (80 items), "
     "men's (34) and women's (46). Each impression was randomly routed to the bandit (90% of traffic) or to Random (10%).")
para(doc, "Public A/B test data from a real company is rare, so finding and preparing this dataset was a large part of the work. Three problems needed fixing. "
     "4,947 rows were exact duplicates, nearly all of them repeated click records, so we kept one row per impression. "
     "One level of every user feature, covering about 35% of users and most likely customers with no profile data, carries a different hash in the Random and bandit files. "
     "We matched it by its share before comparing segments. And the timestamps are in UTC, which gives exactly 7 full days. "
     "The experiment itself looks clean: Random received between 9.9% and 10.1% of traffic on every day in every campaign, "
     "and the user mix differs by at most 0.15 percentage points between the two groups (Appendix A1).")

h1(doc, "3. Hypotheses")
table(doc, ["", "Hypothesis", "Why we expect it"], [
    ["H1", "The bandit gets a higher click-through rate than Random in every campaign.", "It learns which items people click and shows them more."],
    ["H2", "Its gain comes from which items it shows, not from matching items to users.", "Bernoulli Thompson Sampling ignores user features."],
    ["H3", "The gain is the same for every customer segment.", "If H2 holds and everyone sees the same popular items, customers whose taste differs from the crowd should gain less. We test equal gains as the null."],
    ["H4", "Under Random, the center slot gets more clicks than the edges.", "A common belief about layout; Random places items in slots at random, so this is testable causally."],
    ["H5", "Random logs alone can predict the bandit's result before launch.", "Off-policy evaluation, the method companies use to vet a recommender offline."],
], widths_in=[0.4, 3.2, 3.3])

h1(doc, "4. Method")
para(doc, "The experiment randomly assigned impressions to the two policies, so a direct comparison of click rates is a causal estimate of the bandit's effect, "
     "the A/B test framework from the course. For each campaign we compare click-through rates with a two-proportion test and report the relative lift with a 95% "
     "confidence interval. The same user can see many recommendations and the data has no user ID, so row-level standard errors are too small; as a check we treat "
     "each day as one observation (7 per campaign) and fit a logistic regression with slot, day and campaign controls.", lead="A/B test (H1).")
para(doc, "We take the bandit's actual item mix and give each item the click rate it earned under Random. If that counterfactual click rate matches the bandit's "
     "real one, the bandit's gain comes entirely from item choice. We also score both policies with the lecture's yardstick, reward forgone: "
     "the share of clicks lost compared with always showing the best item.", lead="Item mix (H2).")
para(doc, "We estimate the lift separately for each level of the two main user features within each campaign, correct the p-values for multiple testing "
     "(Benjamini–Hochberg), and test whether the lifts are equal with Cochran's Q. To ask whether personalization would pay, we learn the best three items per "
     "segment from the Random logs of November 24 to 27 and score that policy on the Random logs of November 28 to 30. Because Random shows every item with equal "
     "probability, this held-out score is an unbiased (inverse propensity weighted) estimate of the policy's click rate.", lead="Segments (H3).")
para(doc, "Under Random, we regress click on slot with item fixed effects and robust standard errors.", lead="Slot (H4).")
para(doc, "We estimate the bandit's click rate from Random logs only, with four estimators: inverse propensity weighting (IPW), self-normalized IPW (SNIPW), "
     "the direct method (DM) and doubly robust (DR), with bootstrap intervals, and compare each with the bandit's logged click rate.", lead="Off-policy evaluation (H5).")

h1(doc, "5. Findings")
h2(doc, "5.1 The bandit wins everywhere (H1 supported)")
caption(doc, "Chart 1. The bandit raises click-through by 32% to 43% in all three campaigns")
figure(doc, c1)
para(doc, f"The lift is {p(A.loc['all','lift'],0)} for all items (95% CI {p(A.loc['all','lo'],0)} to {p(A.loc['all','hi'],0)}), "
     f"{p(A.loc['men','lift'],0)} for men's and {p(A.loc['women','lift'],0)} for women's. The bandit beats Random on all 7 days in all 3 campaigns "
     "(Appendix A2), and adjusting for slot, day and campaign gives an odds ratio of 1.37 (95% CI 1.34 to 1.40).")

h2(doc, "5.2 It wins by finding popular items, not by personalizing (H2 supported)")
caption(doc, "Chart 2. All items: the bandit puts 5 of its 80 items into 39% of all slots")
figure(doc, c2)
para(doc, f"Given the bandit's item mix and Random's per-item click rates, we would expect a click rate of {p(A.loc['all','exp'],3)} for all items, against the bandit's actual "
     f"{p(A.loc['all','b'],3)}. Item choice explains the entire lift for all items and women's, and {p(A.loc['men','mix_share'],0)} for men's. "
     f"The top five items take {p(A.loc['all','top5'],0)} to {p(A.loc['men','top5'],0)} of the bandit's slots. Measured as reward forgone against the best single item, "
     "Random gives up 55% of achievable clicks for all items and the bandit 36%: the bandit cuts the cost of learning, as the course's simulations predicted, but still explores.")

h2(doc, "5.3 Not every customer gains, and one segment loses (H3 rejected)")
l2 = seg[(seg.campaign == "all") & (seg.feature == "user_feature_0") & (seg.segment == "L2")].iloc[0]
caption(doc, "Chart 3. All items: the bandit lowers clicks for one segment of users (user_feature_0)")
figure(doc, c3)
para(doc, f"The lift differs across segments in five of six campaign-feature tests (Cochran's Q, p < 0.05). The sharpest case is the all-items campaign: "
     f"users in segment L2, about {l2['user share %']:.0f}% of that campaign's traffic, click {abs(l2['lift %']):.0f}% less under the bandit than under Random "
     f"(95% CI {l2['CI low']:.0f}% to {l2['CI high']:.0f}%), while the largest segment gains {seg.iloc[0]['lift %']:.0f}%. The popular items the bandit pushes to everyone don't suit them, "
     "so for these customers the bandit is worse than chance. The features are hashed, so we can't say who these users are, but ZOZO can.")
pa = pers[(pers.campaign == "all") & (pers.K == 3)].iloc[0]
caption(doc, "Table 1. Held-out click rates: a top-3 list per segment beats one global list only in the all-items campaign")
table(doc, ["Campaign", "Random", "Bandit (actual)", "One global top 3", "Top 3 per segment", "Segment vs global"],
      [[LABEL[r.campaign], f"{r['Random %']:.2f}%", f"{r['bandit (actual) %']:.2f}%", f"{r['global top-K %']:.2f}%",
        f"{r['segment top-K %']:.2f}%", f"{r['segment vs global %']:+.0f}%"] for _, r in pers[pers.K == 3].iterrows()],
      widths_in=[1.0, 0.9, 1.2, 1.3, 1.4, 1.1])
para(doc, f"Table 1 scores simple policies on held-out days (November 28 to 30). In the all-items campaign, showing each segment its own top three items reaches "
     f"{pa['segment top-K %']:.2f}% against {pa['global top-K %']:.2f}% for one global list, about {pa['segment vs global %']:.0f}% more, and well above the bandit's "
     f"{pa['bandit (actual) %']:.2f}%. The intervals for the segment and global lists overlap, so the size of the gain is uncertain, but the direction matches 5.3. "
     "In the smaller men's and women's catalogs, per-segment lists do no better than one global list.")
para(doc, "Item price (item_feature_0) is unrelated to an item's click rate and to how often the bandit shows it, in every campaign (all Spearman p > 0.2).")

h2(doc, "5.4 The slot barely matters (H4 rejected)")
para(doc, "For the same item, the center slot does not beat the edges in any campaign (center vs left odds ratios 0.96 to 0.98, all p > 0.3). "
     "The one difference is the right slot in the men's campaign, with 13% lower odds of a click (p = 0.008), which survives a Bonferroni correction for six tests "
     "(Appendix A3). Moving items between slots won't raise clicks on this widget.")

h2(doc, "5.5 ZOZO could have predicted the result offline (H5 supported)")
caption(doc, "Chart 4. Random logs alone predict the bandit's click rate within 1% for all items and women's")
figure(doc, c4)
om = ope[(ope.campaign == "men") & (ope.estimator == "SNIPW")].iloc[0]
para(doc, f"Using only the Random logs, every estimator predicts the bandit's click rate within 1% for all items and women's. For men's, the estimates come in "
     f"{abs(om['error %']):.0f}% low, with the actual value at the edge of the interval, consistent with item mix explaining only about 80% of the men's lift. "
     "The reverse direction shows why the random slice matters: estimating Random's click rate from the bandit's logs puts close to 40% of the total weight on just 1% of rows, because the bandit "
     "has nearly stopped showing some items (Appendix A4). Offline evaluation needs logs from a policy that keeps exploring.")

AOV = 8973                        # ZOZO FY2019 Q3 (Oct-Dec 2019) average order value, IR deck Apr 27 2020, slide 15
CR_LO, CR_MID, CR_HI = 0.01, 0.02, 0.03
def yen(clicks, cr): return clicks * cr * AOV / 1e6
h1(doc, "6. Recommendations")
para(doc, f"Over the test week, the widget served {len(df)/1e6:.1f} million item views. Running all of them on the bandit instead of Random would add about "
     f"{extra_week:,.0f} clicks a week, roughly 1,500 per million views. Keeping 10% of traffic on Random cost about {cost_control:,.0f} clicks over the week. "
     f"The data has no orders, so revenue needs two outside numbers. ZOZO reported an average order value of ¥{AOV:,} for October to December 2019, the quarter of the test [2]. "
     f"For click-to-order we use {CR_MID:.0%}, close to the 2.1% visit-to-order rate estimated for ZOZOTOWN [3], with a range of {CR_LO:.0%} to {CR_HI:.0%}, the usual e-commerce range [4]. "
     f"On that basis the bandit's extra clicks are worth about ¥{yen(extra_week, CR_MID):.1f} million a week (¥{yen(extra_week, CR_LO):.1f} to {yen(extra_week, CR_HI):.1f} million), "
     f"and the control group cost about ¥{yen(cost_control, CR_MID):.1f} million (¥{yen(cost_control, CR_LO):.1f} to {yen(cost_control, CR_HI):.1f} million). "
     "A click on a recommendation is not a visit, so these are rough orders of magnitude, not forecasts.")
bullet(doc, "Keep the bandit as the default for the whole widget. Its gain is large, consistent every day, and comes at a modest learning cost.", lead="1. Ship the bandit.")
bullet(doc, "In the all-items campaign, the bandit's single list for everyone loses clicks for about 11% of users. A contextual bandit, or simply a separate item list "
       "per segment, should recover them and lift the campaign further. Test it first on the all-items campaign, where the catalog and audience are broadest; "
       "in the smaller men's and women's catalogs, one global list is enough.", lead="2. Personalize where the audience is diverse.")
bullet(doc, "A small random slice (even below 10%) is what made the offline prediction in 5.5 possible. With it, ZOZO can screen new recommenders on past logs "
       "before risking live traffic, and only run live tests on the candidates that look best.", lead="3. Keep a permanent random slice for offline testing.")
bullet(doc, "Slot position doesn't change clicks, so design effort is better spent on which items appear than on where.", lead="4. Don't optimize slot order.")

h1(doc, "7. Limitations")
bullet(doc, "Clicks are a leading indicator of acquisition and retention, not a measure of them: the data has no orders, revenue or return visits.")
bullet(doc, "There is no user ID, so standard errors can't be clustered by user. The day-level check and the size of the effects make the main conclusions robust to this.")
bullet(doc, "User features are hashed, so segments can't be described, and the personalization test rests on a few thousand held-out views per list.")
bullet(doc, "The experiment ran for one week in November 2019, just before Black Friday sales; effects may differ at other times of year.")

# ------------------------------------------------------------------ appendix
doc.add_page_break()
h1(doc, "Appendix")
h2(doc, "A1. Data checks")
table(doc, ["Check", "Result"], [
    ["Rows (raw / after removing duplicates)", f"26,892,285 / {len(df):,}"],
    ["Duplicate rows", "4,947, of which 98% are clicks (one click logged two or three times); lift changes by under 0.5 points"],
    ["Rows vs the paper's Table 1", "Match, except bandit all items: 12,357,200 in the file vs 12,168,084 in the paper"],
    ["Random share of traffic, by day and campaign", "9.9% to 10.1% on all 21 campaign-days"],
    ["User balance between policies", "Largest gap in any user-feature level: 0.15 percentage points"],
    ["Random propensities", "Exactly 1 / items (0.0125, 0.0294, 0.0217)"],
    ["Bandit propensities", "Down to 0.000001; 0.64% of bandit rows below 0.001"],
    ["Hashed user features", "The ~35% 'unknown' level has a different hash in each policy file and campaign; matched by share"],
], widths_in=[2.6, 4.3])

h2(doc, "A2. Daily click-through rates")
caption(doc, "Chart A2. The bandit beats Random on every day in every campaign (21 of 21)")
figure(doc, cA)
table(doc, ["Campaign", "Random rows", "Bandit rows", "Random CTR", "Bandit CTR", "Lift (95% CI)", "Days won"],
      [[LABEL[c], f"{int(A.loc[c,'nr']):,}", f"{int(A.loc[c,'nb']):,}", p(A.loc[c,'r'],3), p(A.loc[c,'b'],3),
        f"{p(A.loc[c,'lift'],1)} ({p(A.loc[c,'lo'],1)} to {p(A.loc[c,'hi'],1)})", f"{A.loc[c,'days_won']} of 7"] for c in CAMPAIGNS],
      widths_in=[0.9, 1.0, 1.0, 0.9, 0.9, 1.6, 0.7])

h2(doc, "A3. Slot effect under Random (logit with item fixed effects, robust SEs)")
table(doc, ["Campaign", "Comparison", "Left CTR", "Other slot CTR", "Odds ratio", "p-value"], slot,
      widths_in=[1.0, 1.3, 1.0, 1.2, 1.0, 1.0])

h2(doc, "A4. Off-policy evaluation details")
table(doc, ["Campaign", "Estimator", "Estimate", "95% CI", "Bandit actual", "Error"],
      [[LABEL[r.campaign], r.estimator, f"{r._2:.3f}%", f"{r._3:.3f} to {r._4:.3f}", f"{r._5:.3f}%", f"{r._6:+.1f}%"]
       for r in ope.itertuples(index=False) if r.estimator in ("IPW", "SNIPW", "DR")],
      widths_in=[1.0, 1.0, 1.0, 1.5, 1.2, 0.9])
para(doc, "DM equals DR here because the direct-method model is the item-by-slot average, which fits the Random logs exactly, so DR's correction term is zero. "
     "Reverse direction (Random's rate from bandit logs): " + "; ".join(
         f"{LABEL[r.campaign]} {r._2:.3f}% IPW vs {r._1:.3f}% actual, largest weight {r._4:,.0f}" for r in rev.itertuples(index=False)) + ".")

h2(doc, "A5. Code, data and sources")
para(doc, "All code, from download to every number in this report, is in the team repository (notebooks 01 to 03 and src/make_report.py). "
     "The notebooks download the data from research.zozo.com themselves; the data is licensed CC BY 4.0.")
for ref in [
    "[1] Saito, Y., Aihara, S., Matsutani, M. and Narita, Y. (2021). Open Bandit Dataset and Pipeline. NeurIPS Datasets and Benchmarks Track. arXiv:2008.07146.",
    "[2] ZOZO, Inc. (2020). Financial Results Presentation, FY2019 Q4 (April 27, 2020), slide 15: average order value by quarter. corp.zozo.com/en/ir/files/pdf/2003_4Q_web_E.pdf",
    "[3] ECDB. ZOZOTOWN transaction KPIs (conversion rate 2.1%, modelled estimate for 2025). ecdb.com/resources/sample-data/retailer/zozo/transaction-kpis",
    "[4] Stripe. Improving conversion rates for Japanese ecommerce sites (average e-commerce conversion of about 1% to 3%). stripe.com/resources/more/improving-ecommerce-conversion-rates-in-japan",
]:
    para(doc, ref)

docx, pdf = save(doc, OUT / f"{NAME}.docx")
print(docx, pdf)
