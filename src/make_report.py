"""Builds the report (Word + PDF) from the data and the notebooks' results/*.csv.
Run from the project folder after notebooks 01-04: python src/make_report.py
Uses the house style helpers in src/house_doc.py."""
import os, sys, subprocess
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import confint_proportions_2indep

sys.path.insert(0, "src")
from zozo import CAMPAIGNS
from house_doc import (new_doc, title_block, h1, h2, para, caption, figure, save,
                       apply_chart_style, chart_figsize)
import house_doc
from docx.shared import Inches
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def table(doc, header, rows, widths_in=None, body_pt=9.5):
    """house_doc.table, plus fixed column widths that LibreOffice respects and a header row that repeats across pages."""
    t = house_doc.table(doc, header, rows, widths_in, body_pt)
    if widths_in:
        t.autofit = False
        for col, w in zip(t.columns, widths_in):
            col.width = Inches(w)
    trPr = t.rows[0]._tr.get_or_add_trPr(); h = OxmlElement("w:tblHeader"); h.set(qn("w:val"), "true"); trPr.append(h)
    for row in t.rows:
        cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true"); row._tr.get_or_add_trPr().append(cs)
    return t

OUT = Path("report/V1"); FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
NAME = "MGMTMSA 431_Final Project_V1.3"
apply_chart_style(plt)
BLUE, GRAY, RED, BLACK = "#2b6cb0", "#a0aec0", "#c53030", "#1a202c"
LABEL = {"all": "All items", "men": "Men's", "women": "Women's"}
MINUS = "−"
def sg(x, d=0):
    """Signed number with a true minus sign."""
    s = f"{x:+.{d}f}"; return s.replace("-", MINUS)
def ng(x, d=0):
    """Number with a true minus sign, no plus."""
    return f"{x:.{d}f}".replace("-", MINUS)

# ------------------------------------------------------------------ numbers
df = pd.read_parquet("data/obd_clean.parquet", columns=["item_id", "position", "click", "policy", "campaign", "day"])
seg = pd.read_csv("results/segment_lift.csv")
pers = pd.read_csv("results/personalization_holdout.csv")
ope = pd.read_csv("results/ope.csv")
rev = pd.read_csv("results/ope_reverse.csv")
dayl = pd.read_csv("results/robustness_daylevel.csv").set_index("campaign")
orr = pd.read_csv("results/robustness_oddsratio.csv").set_index("SEs")
acq = pd.read_csv("results/robustness_acq_ret.csv")
l2d = pd.read_csv("results/robustness_l2_daily.csv")
bh = pd.read_csv("results/robustness_bh.csv")
coch = pd.read_csv("results/robustness_cochran.csv")
greedy = pd.read_csv("results/robustness_greedy.csv").set_index("campaign")
paired = pd.read_csv("results/personalization_paired.csv")

ab = {}
for c in CAMPAIGNS:
    s = df[df.campaign == c]; r = s[s.policy == "random"].click; b = s[s.policy == "bts"].click
    lo, hi = confint_proportions_2indep(b.sum(), len(b), r.sum(), len(r), compare="ratio")
    item_r = s[s.policy == "random"].groupby("item_id").click.mean()
    mix = s[s.policy == "bts"].item_id.value_counts(normalize=True)
    exp_ctr = (mix * item_r.reindex(mix.index)).sum()
    days = s.groupby(["day", "policy"]).click.mean().unstack()
    ab[c] = dict(r=r.mean(), b=b.mean(), nr=len(r), nb=len(b), rows=len(s),
                 lift=b.mean() / r.mean() - 1, lo=lo - 1, hi=hi - 1,
                 mix_share=(exp_ctr - r.mean()) / (b.mean() - r.mean()), exp=exp_ctr, top5=mix.nlargest(5).sum(),
                 days_won=int((days.bts > days.random).sum()), mix=mix, daily=days)
A = pd.DataFrame(ab).T

slot, slot_or = [], []
for c in CAMPAIGNS:
    R = df[(df.campaign == c) & (df.policy == "random")]
    m = smf.logit("click ~ C(position) + C(item_id)", data=R).fit(disp=0, cov_type="HC1")
    rates = R.groupby("position").click.mean() * 100
    ci = np.exp(m.conf_int())
    for k, name in [(2, "Center vs left"), (3, "Right vs left")]:
        key = f"C(position)[T.{k}]"
        slot_or.append(dict(c=c, k=k, OR=np.exp(m.params[key]), lo=ci.loc[key, 0], hi=ci.loc[key, 1], p=m.pvalues[key]))
        slot.append([LABEL[c], name, f"{rates[1]:.3f}%", f"{rates[k]:.3f}%", f"{np.exp(m.params[key]):.2f}",
                     f"{ci.loc[key, 0]:.2f} to {ci.loc[key, 1]:.2f}", f"{m.pvalues[key]:.3f}"])
SO = pd.DataFrame(slot_or)
center = SO[SO.k == 2]; menR = SO[(SO.c == "men") & (SO.k == 3)].iloc[0]

# business value: whole widget on the bandit vs whole widget on Random, per week of traffic
extra_week = sum(A.loc[c, "rows"] * (A.loc[c, "b"] - A.loc[c, "r"]) for c in CAMPAIGNS)
cost_control = sum(A.loc[c, "nr"] * (A.loc[c, "b"] - A.loc[c, "r"]) for c in CAMPAIGNS)
AOV = 8973                        # ZOZO FY2019 Q3 (Oct-Dec 2019) average order value, IR deck Apr 27 2020, slide 15
CR_LO, CR_MID, CR_HI = 0.01, 0.02, 0.03
def yen(clicks, cr): return clicks * cr * AOV / 1e6
p = lambda x, d=1: f"{x*100:.{d}f}%"

l2 = seg[(seg.campaign == "all") & (seg.feature == "user_feature_0") & (seg.segment == "L2")].iloc[0]
big = seg[(seg.campaign == "all") & (seg.feature == "user_feature_0")].sort_values("user share %").iloc[-1]
l2_neg = int((l2d["lift %"] < 0).sum())
n_bh = len(bh); n_sig = int((bh["p (BH, no duplicates)"] < 0.05).sum())
n_q = int((coch.p < 0.05).sum()); i2_lo, i2_hi = coch[coch.p < 0.05]["I2 %"].min(), coch[coch.p < 0.05]["I2 %"].max()
ACQ = acq.set_index(["campaign", "group"])
pa = pers[(pers.campaign == "all") & (pers.K == 3)].iloc[0]
pw5 = pers[(pers.campaign == "women") & (pers.K == 5)].iloc[0]
OR_row, OR_cl = orr.loc["row-level"], orr.loc["clustered by campaign-day"]
G = greedy
pp = paired[(paired.campaign == "all") & (paired.K == 3)].iloc[0]
pp_days = [pp[c] for c in paired.columns if c.startswith("segment vs global % ")]

# H4 robustness: one observation per day, and the gain in percentage points
from scipy import stats as _st
uf = pd.read_parquet("data/obd_clean.parquet", columns=["user_feature_0"]).user_feature_0
H4 = {}
for c in CAMPAIGNS:
    s = df[df.campaign == c].assign(U=(uf[df.campaign == c] == "unknown").values)
    g = s.groupby(["day", "U", "policy"]).click.mean().unstack()
    lr = np.log(g["bts"] / g["random"]).unstack()
    d = lr[False] - lr[True]
    H4[c] = dict(p_day=_st.ttest_1samp(d, 0).pvalue, days_less=int((d > 0).sum()))
def pts(c, grp): return ACQ.loc[(c, grp), "bandit CTR %"] - ACQ.loc[(c, grp), "Random CTR %"]

# H2 check: rebuild the bandit's CTR from Random's CTR for the same item on the same day in the same slot
def mix_share(c, keys):
    s = df[df.campaign == c]; R_, B_ = s[s.policy == "random"], s[s.policy == "bts"]
    ctr = R_.groupby(keys).click.mean(); m = B_.groupby(keys).size(); m = m[m.index.isin(ctr.index)]
    return ((ctr.reindex(m.index) * m).sum() / m.sum() - R_.click.mean()) / (B_.click.mean() - R_.click.mean())
MIX_ADJ = {c: mix_share(c, ["day", "position", "item_id"]) for c in CAMPAIGNS}
def mix_tv(c):
    B_ = df[(df.campaign == c) & (df.policy == "bts")]
    m = B_.groupby("day").item_id.value_counts(normalize=True).unstack(fill_value=0)
    return [0.5 * (m.iloc[i] - m.iloc[i + 1]).abs().sum() for i in range(len(m) - 1)]
TV = {c: mix_tv(c) for c in CAMPAIGNS}
def pop_corr(c):
    R_ = df[(df.campaign == c) & (df.policy == "random")]
    a = R_[R_.day < "2019-11-28"].groupby("item_id").click.mean(); b = R_[R_.day >= "2019-11-28"].groupby("item_id").click.mean()
    return a.corr(b, method="spearman")
POP = {c: pop_corr(c) for c in CAMPAIGNS}

# ------------------------------------------------------------------ charts
def savefig(fig, name):
    path = FIG / name; fig.savefig(path); plt.close(fig); return path

x = np.arange(3)
fig, ax = plt.subplots(figsize=chart_figsize(2.3)); w = 0.36
for i, (pol, col, lab) in enumerate([("r", GRAY, "Random"), ("b", BLUE, "Bandit (Thompson Sampling)")]):
    n = A[f"n{pol}"].astype(float); m = A[pol].astype(float)
    ax.bar(x + (i - .5)*w, m*100, w, color=col, label=lab, yerr=1.96*np.sqrt(m*(1-m)/n)*100, capsize=3)
for j, c in enumerate(CAMPAIGNS):
    ax.text(j + w/2, A.loc[c, "b"]*100 + 0.04, f"+{A.loc[c,'lift']*100:.0f}%", ha="center", fontsize=9)
ax.set_xticks(x, [LABEL[c] for c in CAMPAIGNS]); ax.set_ylabel("click-through rate (%)"); ax.set_ylim(0, 0.8)
ax.legend(frameon=False, loc="upper left"); ax.grid(axis="x", visible=False)
c1 = savefig(fig, "c1_lift.png")

mix = A.loc["all", "mix"].sort_values(ascending=False) * 100
fig, ax = plt.subplots(figsize=chart_figsize(2.2))
ax.bar(range(len(mix)), mix.values, color=[BLUE]*5 + [GRAY]*(len(mix) - 5), width=0.8)
ax.axhline(100/80, color=BLACK, lw=0.8, ls="--"); ax.text(78, 100/80 + 0.5, "Random: 1.25% each", ha="right", fontsize=9)
ax.set_xlabel("80 items, ranked by how often the bandit showed them"); ax.set_ylabel("share of slots (%)")
ax.grid(axis="x", visible=False)
c2 = savefig(fig, "c2_concentration.png")

s0 = seg[(seg.campaign == "all") & (seg.feature == "user_feature_0")].sort_values("user share %", ascending=False)
s0 = s0[s0["user share %"] > 1]
fig, ax = plt.subplots(figsize=chart_figsize(1.8))
names = [f"{sg_.replace('unknown', 'Group U')} ({sh:.0f}% of traffic)" for sg_, sh in zip(s0.segment, s0["user share %"])]
ax.barh(names, s0["lift %"], color=[RED if h < 0 else GRAY for h in s0["CI high"]],
        xerr=[s0["lift %"] - s0["CI low"], s0["CI high"] - s0["lift %"]], capsize=3, height=0.6)
ax.axvline(0, color=BLACK, lw=0.8); ax.invert_yaxis(); ax.set_xlabel("bandit lift over Random (%), 95% CI")
ax.grid(axis="y", visible=False)
c3 = savefig(fig, "c3_segments.png")

fig, ax = plt.subplots(figsize=chart_figsize(2.1)); w = 0.36
for i, (grp, col, lab) in enumerate([("unprofiled", GRAY, "Group U"), ("profiled", BLUE, "All other visitors")]):
    v = np.array([ACQ.loc[(c, grp), "lift %"] for c in CAMPAIGNS])
    lo = np.array([ACQ.loc[(c, grp), "CI low"] for c in CAMPAIGNS]); hi = np.array([ACQ.loc[(c, grp), "CI high"] for c in CAMPAIGNS])
    ax.bar(x + (i - .5)*w, v, w, color=col, label=lab, yerr=[v - lo, hi - v], capsize=3)
ax.set_xticks(x, [LABEL[c] for c in CAMPAIGNS]); ax.set_ylabel("bandit lift over Random (%)"); ax.set_ylim(0, 70)
ax.legend(frameon=False, loc="upper right", fontsize=9); ax.grid(axis="x", visible=False)
c4 = savefig(fig, "c4_acq_ret.png")

fig, axes = plt.subplots(1, 3, figsize=chart_figsize(1.6), sharey=True)
for axx, c in zip(axes, CAMPAIGNS):
    d = A.loc[c, "daily"]; lab = pd.to_datetime(d.index).strftime("%d")
    axx.plot(lab, d.random*100, color=GRAY, marker="o", ms=3, label="Random")
    axx.plot(lab, d.bts*100, color=BLUE, marker="o", ms=3, label="Bandit")
    axx.set_title(LABEL[c], fontsize=10); axx.set_xlabel("Nov 2019")
axes[0].set_ylabel("click-through rate (%)"); axes[0].legend(frameon=False, fontsize=9)
cA = savefig(fig, "cA_daily.png")

# ------------------------------------------------------------------ document
doc = new_doc(line_spacing=1.0)
title_block(doc, ["MGMTMSA 431 Internet Customer Analytics",
                  "Who wins when a recommender learns? Evidence from ZOZOTOWN"],
            "Mohamed Ali, Thanapol Doungsaeng, Sharon Kim, Yang Liu, December 2026", size=13)

table(doc, ["Summary"], [[
    "Question. ZOZOTOWN's bandit recommender wins more clicks on average, but does it leave some customers behind, and would personalizing pay? "
    f"Answer. On average the bandit beats random recommendations by {p(A.loc['men','lift'],0)} to {p(A.loc['all','lift'],0)}, on every day of the test. It wins by pushing the same few popular items to everyone. "
    f"In the all-items campaign that hurts one group of customers ({l2['user share %']:.0f}% of traffic), who click {abs(l2['lift %']):.0f}% less than under random recommendations. "
    f"On held-out days, a top-3 list per segment beats one list for everyone by about {pa['segment vs global %']:.0f}%, or {sg(pp['diff pp'],3)} percentage points (paired 95% CI {sg(pp['diff CI low'],3)} to {sg(pp['diff CI high'],3)}), though the holdout is only three days. Slot position barely matters on this three-item widget: for the same item, the center slot gets no more clicks than the left. "
    f"Recommendation. Keep the bandit, which adds about {round(extra_week, -3):,.0f} clicks a week over random recommendations. Test a contextual (personalized) bandit against it in the all-items campaign "
    f"with a clear adoption rule, and keep a small random slice for offline testing."]],
    widths_in=[6.9], body_pt=10)
_cell = doc.tables[-1].rows[1].cells[0]; _par = _cell.paragraphs[0]; _txt = _par.text
for _r in list(_par.runs): _r._r.getparent().remove(_r._r)
import re as _re
for _part in _re.split(r"(Question\. |Answer\. |Recommendation\. )", _txt):
    if _part:
        _run = _par.add_run(_part); house_doc._font(_run, 10, bold=_part.strip() in ("Question.", "Answer.", "Recommendation."))

h1(doc, "1. Question")
para(doc, "ZOZOTOWN, Japan's largest online fashion store, shows a small recommendation widget with three item slots. Which items fill those slots decides "
     "which products a visitor discovers. For a new visitor that is a first reason to buy (acquisition); for a returning customer it is a reason to come back (retention). "
     "In November 2019 ZOZO tested two ways to fill the widget: showing items at random, and a Thompson Sampling bandit that learns from clicks which items to show more often. "
     "We call these two policies Random and the bandit throughout. The course syllabus lists evaluating an A/B test and quantifying the value of a recommendation system as project topics; this project does both.")
para(doc, "Our question goes past the average effect. A bandit that ignores who the visitor is learns what the crowd likes. "
     "Does that leave some customers, and new customers in particular, worse off? And would recommending by customer segment do better? "
     "We first establish that the bandit wins on average, then ask who it wins for, and what ZOZO should do next.")

h1(doc, "2. Data")
para(doc, f"We use the full Open Bandit Dataset [1], which ZOZO released from this experiment. It has {len(df)/1e6:.1f} million rows after cleaning. "
     "Each row is one impression: one item shown in one slot, with whether the visitor clicked, the probability that the policy picked that item for that slot "
     "(the propensity score), four hashed user features and the item's ID. Each item also has four features. The paper lists price among them [1]; we take item feature 0, the only numeric one, to be price, though the data stores it standardized, so this is an inference. The slot is coded 1 to 3 for left, center and right. User features and item features 1 to 3 are hashed, and item feature 0 is standardized, so we can group visitors and items but not describe them (fields in Appendix A6). The click-through rate (CTR) is clicks divided by impressions. "
     "The test ran for 7 days (November 24 to 30, 2019, in UTC) in three separate campaigns: all items (80 items), men's (34) and women's (46). "
     "Traffic was split at random: 90% to the bandit and 10% to Random.")
para(doc, "Public A/B test data from a real company is rare, so preparing this dataset was a large part of the work. Two problems needed fixing. "
     "First, 4,947 rows were exact duplicates, nearly all of them repeated click records, so we kept one row per impression. "
     "Second, one level of every user feature carries a different hash in the Random and bandit files. It is the same visitors in all four features "
     "(35% of all-items traffic, 30% overall). We call it Group U. It may be visitors with no profile data (new, guest or logged-out), but the hash alone can't show that. We matched it by its share; "
     "every other level has the same hash in both files. The experiment itself looks clean: Random received between 9.9% and 10.1% of traffic on every day in every campaign, "
     "and the user mix differs by at most 0.15 percentage points between the two groups (Appendix A1).")

h1(doc, "3. Hypotheses")
table(doc, ["", "Hypothesis", "Why we expect it"], [
    ["H1", "The bandit gets a higher CTR than Random in every campaign.", "It learns which items people click and shows them more."],
    ["H2", "Its gain comes from which items it shows, not from matching items to users.", "ZOZO's bandit (Bernoulli Thompson Sampling) uses no user features, so it can only learn which items are popular overall."],
    ["H3", "The gain is the same for every customer segment (null).", "If H2 holds and everyone sees the same popular items, customers whose taste differs from the crowd should gain less."],
    ["H4", "Group U gains as much as all other visitors (null).", "If Group U is mostly new or logged-out visitors, their tastes may differ from the regulars whose clicks the bandit learns from."],
    ["H5", "Under Random, the center slot gets more clicks than the edges.", "A common belief about layout. Random places items in slots at random, so this is testable causally."],
], widths_in=[0.4, 3.0, 3.5])

h1(doc, "4. Method")
para(doc, "Impressions were randomly assigned to the two policies, so, as in the course's A/B test framework, a direct comparison of CTRs is a causal estimate "
     "of the bandit's effect. For each campaign we compare CTRs with a two-proportion test and report the relative lift, Lift = (CTR(bandit) − CTR(Random)) / CTR(Random), with a 95% confidence interval. "
     "The same visitor can see many impressions and the data has no user ID, so row-level standard errors are too small. We add two checks: a paired test "
     "that treats each day as one observation (7 per campaign), and a logistic regression with slot, day and campaign controls whose standard errors are clustered by campaign-day.",
     lead="A/B test (H1).")
para(doc, "We take the bandit's actual item mix and give each item the CTR it earned under Random. If that counterfactual CTR matches the bandit's "
     "real one, the gain comes entirely from item choice. We then use the lecture's comparison of equal allocation (Random), pure greedy and Thompson Sampling: "
     "we build a greedy policy that always shows the top three items from November 24 to 27, and measure each policy's reward forgone against it on November 28 to 30.",
     lead="Item mix (H2).")
para(doc, "We estimate the lift for each level of the two main user features within each campaign, adjust the p-values for multiple testing (Benjamini-Hochberg), "
     "and use Cochran's Q, a standard test of whether several estimates differ by more than chance, to check whether the lifts are equal. To ask whether personalization "
     "would pay, we pick the best three items per segment from the Random logs of November 24 to 27 and score that policy on the Random logs of November 28 to 30. These are held-out days: the lists are scored on days not used to build them. "
     "Because Random shows every item with equal probability, reweighting its held-out logs gives a consistent estimate of any new policy's CTR. "
     "This is inverse propensity weighting (IPW): each impression counts in proportion to how often the new policy would show its item, relative to how often Random did. In practice, CTR(new) = Σ_s w_s × CTR_s, where CTR_s is the click rate of held-out Random impressions in segment s whose item is on s's list, and w_s is segment s's share of held-out traffic. Because Random shows each item with probability 1/80, 1/34 or 1/46, this is the self-normalized form of IPW. A segment with fewer than 5,000 training rows uses the global list.",
     lead="Segments (H3).")
para(doc, "We compare the bandit's lift for Group U with the lift for all other visitors, test whether the two differ with impressions and then with days as the unit, "
     "and compare the gain in percentage points as well as in relative terms.", lead="Group U vs other visitors (H4).")
para(doc, "Under Random, we regress click on slot with item fixed effects, the course's fixed-effects method, and robust standard errors. "
     "Randomization already makes the slot effect causal; the item fixed effects add precision.", lead="Slot (H5).")

h1(doc, "5. Findings")
h2(doc, "5.1 The bandit wins everywhere on average (H1 supported)")
caption(doc, "Chart 1. The bandit raises CTR by 32% to 43% in all three campaigns")
figure(doc, c1)
para(doc, f"The lift is {p(A.loc['all','lift'],0)} for all items (95% CI {p(A.loc['all','lo'],0)} to {p(A.loc['all','hi'],0)}), "
     f"{p(A.loc['men','lift'],0)} for men's and {p(A.loc['women','lift'],0)} for women's. The bandit beats Random on all 7 days in all 3 campaigns "
     f"(paired t-test across days, p < 0.001 in each campaign; Appendix A2). Adjusting for slot, day and campaign gives an odds ratio of {OR_cl['odds ratio']:.2f} "
     f"(95% CI {OR_cl['CI low']:.2f} to {OR_cl['CI high']:.2f} with standard errors clustered by campaign-day). This pooled ratio averages over campaigns with different lifts.")

h2(doc, "5.2 It wins mainly by finding popular items, not by personalizing (H2 supported)")
caption(doc, "Chart 2. All items: the bandit puts 5 of its 80 items into 39% of all slots")
figure(doc, c2)
tops = sorted(A.top5.astype(float))
para(doc, f"Given the bandit's item mix and Random's per-item CTRs, we would expect a CTR of {p(A.loc['all','exp'],3)} for all items, against the bandit's actual "
     f"{p(A.loc['all','b'],3)}. Matching each bandit impression to Random's CTR for the same item on the same day in the same slot reaches {p(MIX_ADJ['all'],0)} of the lift for all items, "
     f"{p(MIX_ADJ['men'],0)} for men's and {p(MIX_ADJ['women'],0)} for women's ({p(A.loc['men','mix_share'],0)} for men's without that adjustment). "
     "This is consistent with item mix explaining most or all of the lift. It is an accounting check without a confidence interval, not a causal decomposition. "
     f"The top five items take {p(tops[0],0)} to {p(tops[-1],0)} of the bandit's slots. Item feature 0 (likely price) is unrelated to an item's CTR and to how often the bandit shows it "
     "(rank correlation, p = 0.20 to 0.85).")
para(doc, f"The lecture's trade-off between exploring and exploiting shows up clearly. Against a greedy top-3 list chosen on the first four days, Random gives up "
     f"{G.loc['all','Random forgone %']:.0f}% of clicks on the held-out days in all items. The bandit gives up only {G.loc['all','bandit forgone %']:.0f}%, but the simple greedy list "
     f"still beats it ({G.loc['all','greedy top-3 CTR %']:.2f}% vs {G.loc['all','bandit CTR %']:.2f}%). One possible reason is that with 80 items the bandit is still exploring: {p(1-A.loc['all','top5'],0)} of its slots go to items outside its top five, though that could also be moderately popular items; we did not test this directly. "
     f"In men's (34 items) the opposite happens: the bandit beats the greedy list by {abs(G.loc['men','bandit forgone %']):.0f}%. A possible reason is that popularity shifted during the week. "
     f"Two facts fit that story without proving it. The bandit's men's item mix did change, by {min(TV['men'])*100:.0f}% to {max(TV['men'])*100:.0f}% of slots from one day to the next, and men's items were the least stable in popularity "
     f"(rank correlation of item CTRs between the first four and last three days {POP['men']:.2f}, against {POP['all']:.2f} for all items). In women's the two tie.")

h2(doc, "5.3 Not every customer gains, and one segment loses (H3 rejected)")
caption(doc, "Chart 3. All items: the bandit lowers clicks for one segment (user feature 0)")
figure(doc, c3)
_small = seg[(seg.campaign == "all") & (seg.feature == "user_feature_0") & (seg["user share %"] <= 1)]
para(doc, "L1 and L2 are our labels for levels of user feature 0; ZOZO hashed the real values. The chart leaves out "
     + "; ".join(f"segment {r.segment} ({r['user share %']:.1f}% of traffic, lift {r['lift %']:.0f}%)" for _, r in _small.iterrows())
     + ", which is too small to show; its lift is the upper end of the all-items range in Appendix A3.")
para(doc, f"The lift differs across segments in {n_q} of 6 campaign-feature tests (Cochran's Q, p < 0.05), and the differences are large: between {i2_lo:.0f}% and {i2_hi:.0f}% "
     f"of the variation in lifts is real rather than noise (I²). The sharpest case is the all-items campaign. Impressions to segment L2, {l2['user share %']:.0f}% of that campaign's traffic, "
     f"get {abs(l2['lift %']):.0f}% fewer clicks under the bandit than under Random (95% CI {ng(l2['CI low'])}% to {ng(l2['CI high'])}%), while the largest segment gains {big['lift %']:.0f}%. "
     f"The loss holds on {l2_neg} of 7 days, and it survives the multiple-testing adjustment ({n_sig} of {n_bh} segment lifts are significant; this is the only negative one). "
     "A likely reason is that the popular items the bandit pushes to everyone don't suit these customers, but we can't test that: the features are hashed, so we can't say who they are. ZOZO can.")
caption(doc, "Table 1. Held-out CTRs: a top-3 list per segment beats one global list only in the all-items campaign")
table(doc, ["Campaign", "Random", "Bandit (actual)", "One global top 3", "Top 3 per segment", "Segment vs global"],
      [[LABEL[r.campaign], f"{r['Random %']:.2f}%", f"{r['bandit (actual) %']:.2f}%", f"{r['global top-K %']:.2f}%",
        f"{r['segment top-K %']:.2f}%", f"{sg(r['segment vs global %'])}%"] for _, r in pers[pers.K == 3].iterrows()],
      widths_in=[1.0, 0.9, 1.2, 1.3, 1.4, 1.1])
para(doc, f"In the all-items campaign, showing each segment its own top three items reaches {pa['segment top-K %']:.2f}% against {pa['global top-K %']:.2f}% for one global list, "
     f"about {pa['segment vs global %']:.0f}% more, and well above the bandit's {pa['bandit (actual) %']:.2f}%. Because both lists are scored on the same held-out rows, we test the difference directly: "
     f"{sg(pp['diff pp'],3)} percentage points (95% CI {sg(pp['diff CI low'],3)} to {sg(pp['diff CI high'],3)}, treating impressions as independent). "
     f"By day the gain is {', '.join(sg(v,0)+'%' for v in pp_days)} on November 28, 29 and 30, so it holds in direction every day but is small on the last. "
     "This is evidence from one short holdout, and it matches Chart 3. In the smaller men's and women's catalogs, per-segment top-3 lists "
     f"do not beat one global list (with top-5 lists, women's gains {pw5['segment vs global %']:.0f}%, but its paired interval includes zero; Table A3).")

h2(doc, "5.4 Group U gains less in relative terms, but the evidence is weak (H4: suggestive only)")
caption(doc, "Chart 4. The bandit's relative lift for Group U and for all other visitors")
figure(doc, c4)
u, pr = ACQ.loc[("all", "unprofiled")], ACQ.loc[("all", "profiled")]
uw, pw = ACQ.loc[("women", "unprofiled")], ACQ.loc[("women", "profiled")]
para(doc, f"In the all-items campaign, Group U's CTR rises {u['lift %']:.0f}% under the bandit and other visitors' rises {pr['lift %']:.0f}%. "
     f"The gap is significant when each impression counts as independent (p = {u['p (lifts differ)']:.2f}), but not when each day counts as one observation "
     f"(p = {H4['all']['p_day']:.2f}; Group U gains less on {H4['all']['days_less']} of 7 days). In percentage points the gains are almost equal "
     f"({sg(pts('all','unprofiled'),3)} vs {sg(pts('all','profiled'),3)}), because Group U clicks more to begin with. Women's leans the same way "
     f"({uw['lift %']:.0f}% vs {pw['lift %']:.0f}%, p = {uw['p (lifts differ)']:.2f} by impression, {H4['women']['p_day']:.2f} by day); men's shows no difference. So the bandit adds about as many clicks for Group U as for everyone else, "
     "but a smaller share of what they already do. If Group U is mostly new or logged-out visitors, the bandit would do a little less for acquisition than for retention, "
     "but the data can't confirm who they are. We read H4 as suggestive, not as a finding.")

h2(doc, "5.5 The slot barely matters in a three-item widget (H5 not supported)")
para(doc, f"For the same item, the center slot does not beat the left slot in any campaign (odds ratios {center.OR.min():.2f} to {center.OR.max():.2f}, all p > 0.3). "
     f"The upper ends of the 95% intervals rule out a center-slot gain larger than about {(center.hi.max()-1)*100:.0f}%. The one difference is the right slot in the men's campaign, "
     f"with {(1-menR.OR)*100:.0f}% lower odds of a click (p = {menR.p:.3f}), which just survives a Bonferroni correction for six tests (Appendix A4). "
     "Ranked lists such as search results are a different setting: people scan from the top and lower slots may sit below the fold. "
     "Here the three slots sit side by side [1, Figure 1], which may be why position changes little. Moving items between slots won't raise clicks much on this widget.")

h2(doc, "5.6 What the random slice is worth")
para(doc, "Random's logs can score any new list offline, as Table 1 does. Scoring the bandit itself from Random's logs, the off-policy benchmark of [1], lands within 1% "
     "of its actual CTR for all items and women's and 6% to 8% low for men's (Appendix A5). Because the bandit ignores user features, this is the same calculation as the item mix in 5.2, "
     "so we treat it as a replication, not a separate test. The reverse is the useful lesson: estimating Random's CTR from the bandit's logs puts close to 40% of the "
     "total weight on 1% of rows, because the bandit has nearly stopped showing some items. Offline evaluation needs logs from a policy that keeps exploring.")

h1(doc, "6. Recommendations")
para(doc, f"It beats Random in every campaign and on every day. In the all-items campaign, tune how much it explores: a greedy top-3 list beat it on the held-out days. "
     "Keep it updating daily: in men's, where item popularity moved most, it beat the fixed list.", lead="1. Keep the bandit, and tune its exploration in the all-items campaign.")
para(doc, f"In the all-items campaign one list for everyone loses clicks for segment L2 ({l2['user share %']:.0f}% of traffic), and a top-3 list per segment beat one global list by about "
     f"{pa['segment vs global %']:.0f}% on held-out days. A contextual bandit that uses the user features ZOZO already has may recover those clicks. "
     "Run it as a three-arm test against the current bandit and one global top-3 list refreshed daily, with traffic split at random. "
     "The primary metric is CTR per impression, analysed with days as the unit. Two guardrails: segment L2 must not fall below its CTR under Random, "
     "and orders per impression, from ZOZO's own order data, must not fall. Adopt the contextual bandit if, after two weeks, its gain over the current bandit "
     "has a 95% interval above zero and neither guardrail is breached. "
     "Start with the all-items campaign, where the catalog and audience are broadest.",
     lead="2. Test a contextual (personalized) bandit in the all-items campaign.")
para(doc, "The random slice is what made the held-out tests in this report possible. With it, ZOZO can screen new recommenders on past logs before risking live traffic. "
     "Whether a slice smaller than 10% is enough is worth testing.", lead="3. Keep a permanent random slice for offline testing.")
para(doc, "Slot position barely changes clicks, so design effort is better spent on which items appear than on where.", lead="4. Spend effort on items, not slot order.")
para(doc, f"Over the test week the widget served {len(df)/1e6:.1f} million impressions. Running all of them on the bandit instead of Random would add about "
     f"{round(extra_week, -3):,.0f} clicks a week, roughly 1,500 per million impressions. Keeping 10% of traffic on Random cost about {round(cost_control, -2):,.0f} clicks over the week. "
     f"These click counts are the result the data supports. The data has no orders, so any yen figure is an illustration that needs two outside numbers. ZOZO reported an average order value of ¥{AOV:,} for October to December 2019, the quarter of the test; this is a company-wide figure that also covers ZOZO's smaller businesses beyond ZOZOTOWN [2]. "
     f"We have no click-to-order rate for this widget. The closest public figure is a 2.1% visit-to-order rate for ZOZOTOWN [3]; a click on a recommendation is not a visit, "
     f"so the true rate could be higher or lower. If {CR_MID:.0%} of extra clicks led to an order ({CR_LO:.0%} to {CR_HI:.0%}, the usual e-commerce range [4]), the bandit's extra clicks would be worth about ¥{yen(extra_week, CR_MID):.1f} million a week in orders (¥{yen(extra_week, CR_LO):.1f} to {yen(extra_week, CR_HI):.1f} million), "
     f"and the Random slice cost about ¥{yen(cost_control, CR_MID):.1f} million (¥{yen(cost_control, CR_LO):.1f} to {yen(cost_control, CR_HI):.1f} million). "
     "This is order value, not ZOZO's revenue, which is mostly a commission on it, and some of these clicks would have led to orders anyway. "
     "This is a scenario, not an estimate.", lead="What it might be worth (illustration).")

h1(doc, "7. Limitations")
lim = [
    "Clicks are a leading indicator of acquisition and retention, not a measure of them: the data has no orders, revenue or return visits.",
    f"There is no user ID, so standard errors can't be clustered by user. Clustering by campaign-day roughly doubles the width of the odds-ratio interval ({OR_cl['CI low']:.2f} to {OR_cl['CI high']:.2f}, against {OR_row['CI low']:.2f} to {OR_row['CI high']:.2f} without it), but the day-level test and every main result still hold.",
    f"User features are hashed, so segments can't be described, and nothing in the data confirms who Group U is. The held-out personalization test is short: three days and {pa['segment held-out clicks']:.0f} vs {pa['global held-out clicks']:.0f} clicks in all items, with most of the gain on two of the days.",
    "The experiment ran for one week in late November 2019, a week that includes Black Friday (November 29); effects may differ at other times of year.",
]
for t_ in lim:
    house_doc.bullet(doc, t_)

h1(doc, "References")
for ref in [
    "[1] Saito, Y., Aihara, S., Matsutani, M. and Narita, Y. (2021). Open Bandit Dataset and Pipeline. NeurIPS Datasets and Benchmarks Track. arXiv:2008.07146.",
    "[2] ZOZO, Inc. (2020). Financial Results Presentation, FY2019 Q4 (April 27, 2020), slide 15: average order value by quarter. corp.zozo.com/en/ir/files/pdf/2003_4Q_web_E.pdf",
    "[3] ECDB. ZOZOTOWN transaction KPIs (visit-to-order conversion rate 2.1%, modelled estimate for 2025). ecdb.com/resources/sample-data/retailer/zozo/transaction-kpis",
    "[4] Stripe. Improving conversion rates for Japanese ecommerce sites (average e-commerce conversion of about 1% to 3%). stripe.com/resources/more/improving-ecommerce-conversion-rates-in-japan",
]:
    _p = para(doc, ref); _p.paragraph_format.space_after = house_doc.Pt(0)
    for _r in _p.runs: _r.font.size = house_doc.Pt(9.5)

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
    ["Hashed user features", "Group U (35% of all-items, 29% of men's, 23% of women's traffic) has a different hash in each policy file and campaign; matched by share. All other levels match."],
], widths_in=[2.4, 4.5])

h2(doc, "A2. Daily CTRs and the day-level test")
caption(doc, "Chart A2. The bandit beats Random on every day in every campaign (21 of 21)")
figure(doc, cA)
table(doc, ["Campaign", "Random rows", "Bandit rows", "Random CTR", "Bandit CTR", "Lift (95% CI)", "Days won", "Day-level p"],
      [[LABEL[c], f"{int(A.loc[c,'nr']):,}", f"{int(A.loc[c,'nb']):,}", p(A.loc[c,'r'],3), p(A.loc[c,'b'],3),
        f"{p(A.loc[c,'lift'],1)} ({p(A.loc[c,'lo'],1)} to {p(A.loc[c,'hi'],1)})", f"{A.loc[c,'days_won']} of 7", ("< 0.001" if dayl.loc[c,'paired t p'] < 0.001 else f"{dayl.loc[c,'paired t p']:.3f}")] for c in CAMPAIGNS],
      widths_in=[0.8, 0.9, 0.9, 0.8, 0.8, 1.5, 0.6, 0.7])
para(doc, f"Odds ratio for the bandit (logit with slot, day and campaign): {OR_row['odds ratio']:.2f}, 95% CI {OR_row['CI low']:.2f} to {OR_row['CI high']:.2f} with row-level "
     f"standard errors and {OR_cl['CI low']:.2f} to {OR_cl['CI high']:.2f} clustered by campaign-day. Segment L2 (all items) by day: "
     + ", ".join(f"{sg(v)}%" for v in l2d["lift %"]) + ".")

h2(doc, "A3. Segments: heterogeneity and top-5 lists")
table(doc, ["Campaign", "Feature", "Segments", "Cochran's Q", "p", "I²", "Lift range"],
      [[LABEL[r.campaign], r.feature.replace("user_feature_", "user feature "), r.segments, f"{r.Q:.1f}", f"{r.p:.3f}", f"{r['I2 %']:.0f}%",
        r["lift range"].replace("-", MINUS)] for _, r in coch.iterrows()],
      widths_in=[0.9, 1.1, 0.8, 1.0, 0.7, 0.6, 1.8])
para(doc, f"Benjamini-Hochberg adjustment over the {n_bh} segment lifts (Group U counted once): {n_sig} significant at 5%. Top-5 lists, held out: "
     + "; ".join(f"{LABEL[r.campaign]} segment {r['segment top-K %']:.2f}% vs global {r['global top-K %']:.2f}% ({sg(r['segment vs global %'])}%)"
                 for _, r in pers[pers.K == 5].iterrows()) + ".")

caption(doc, "Table A3. Segment lists minus one global list, scored on the same held-out rows, with each held-out day's relative gain")
table(doc, ["Campaign", "List", "Segment minus global (points)", "Paired 95% CI", "Nov 28", "Nov 29", "Nov 30"],
      [[LABEL[q.campaign], f"top {q.K}", sg(q['diff pp'], 3), f"{sg(q['diff CI low'],3)} to {sg(q['diff CI high'],3)}"]
       + [(f"{sg(q[c_],0)}%" if round(q[c_]) != 0 else "0%") for c_ in paired.columns if c_.startswith("segment vs global % ")] for _, q in paired.iterrows()],
      widths_in=[0.9, 0.7, 1.4, 1.4, 0.8, 0.8, 0.8])
h2(doc, "A4. Slot effect under Random (logit with item fixed effects, robust SEs)")
table(doc, ["Campaign", "Comparison", "Left CTR", "Other slot CTR", "Odds ratio", "95% CI", "p-value"], slot,
      widths_in=[0.9, 1.2, 0.8, 1.1, 0.9, 1.1, 0.8])

h2(doc, "A5. Off-policy evaluation details")
table(doc, ["Campaign", "Estimator", "Estimate", "95% CI", "Bandit actual", "Error"],
      [[LABEL[r.campaign], r.estimator, f"{r._2:.3f}%", f"{r._3:.3f} to {r._4:.3f}", f"{r._5:.3f}%", f"{sg(r._6, 1)}%"]
       for r in ope.itertuples(index=False) if r.estimator in ("IPW", "SNIPW", "DR")],
      widths_in=[1.0, 1.0, 1.0, 1.5, 1.2, 0.9])
para(doc, "SNIPW (self-normalized IPW) rescales the weights to sum to one. The direct method (DM) predicts clicks from each item's average CTR in each slot, and doubly robust (DR) "
     "combines DM and IPW. DM equals DR here because the DM model fits the Random logs exactly. For men's, the actual CTR falls just outside the IPW interval and just inside the others. "
     "Reverse direction (Random's CTR from bandit logs): " + "; ".join(
         f"{LABEL[r.campaign]} {r._2:.3f}% IPW vs {r._1:.3f}% actual, largest weight {r._4:,.0f}" for r in rev.itertuples(index=False)) + ".")

h2(doc, "A6. Code and data")
para(doc, "All code, from download to every number here, is in the team repository, github.com/neiltd/zozo-bandit-431 (private; the full code is sent to the TA with this report). It runs as notebooks 01 to 04, then src/make_report.py. "
     "The notebooks download the data (CC BY 4.0, 413 MB) themselves from research.zozo.com/data_release/open_bandit_dataset.zip (data page: research.zozo.com/data.html). "
     "The data comes as six log files, one per policy (Random, bandit) and campaign (all, men's, women's), each with an item file; policy and campaign come from the file, not a column.")
table(doc, ["Field", "What it holds"], [
    ["timestamp, click", "Time of the impression (UTC); 1 if the visitor clicked, else 0"],
    ["item_id, position", "Item index (the real item is hidden); slot, 1 = left, 2 = center, 3 = right"],
    ["propensity_score", "Probability that the policy picked this item for this slot"],
    ["user_feature_0 to 3", "Visitor features, hashed"],
    ["user-item_affinity_*", "One score per item for this visitor (not used)"],
    ["item_feature_0 to 3 (item file)", "Feature 0 numeric and standardized, taken to be price; 1 to 3 are categories, hashed"],
], widths_in=[2.3, 4.6], body_pt=9)

docx, pdf = save(doc, OUT / f"{NAME}.docx")


def word_pdf(docx_path, pdf_path):
    """Re-export the PDF with Microsoft Word so it embeds real Times New Roman (LibreOffice substitutes Liberation Serif)."""
    src, dst = str(Path(docx_path).resolve()), str(Path(pdf_path).resolve())
    script = (f'tell application "Microsoft Word"\n open POSIX file "{src}"\n set d to active document\n'
              f' save as d file name (POSIX file "{dst}" as text) file format format PDF\n close d saving no\nend tell')
    try:
        subprocess.run(["osascript", "-e", script], check=True, capture_output=True, timeout=180)
        return True
    except Exception as e:
        print("Word export failed, keeping the LibreOffice PDF:", e)
        return False

if sys.platform == "darwin":
    word_pdf(docx, pdf)
print(docx, pdf)
