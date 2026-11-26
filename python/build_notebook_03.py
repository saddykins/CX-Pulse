"""Builds notebooks/03_fair_branch_comparison.ipynb (run once; edit the notebook freely after)."""

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


# ---------------------------------------------------------------------------
md("""
# CX Pulse · Part 3 — Comparing Branches Fairly

## The problem
Every month the bank ranks its 10 branches by average CSAT. The top branch gets praise and the bottom branch gets a difficult meeting.

But that isn't fair. A busy city-centre branch deals with long queues, complicated problems and more complaints.
A quiet suburban branch gets mostly simple, quick visits. **The quiet branch will score higher even if its team is no better.**

## The idea in plain English
Think of two teachers. One teaches a top set, the other a class that's struggling. Comparing their exam results directly
tells you more about **the students** than about **the teaching**. A fair comparison asks:
*"Did this class do better or worse than we'd **expect**, given who was in it?"*

We do the same for branches:

> **Actual CSAT − Expected CSAT = how much better (or worse) the branch did than its cases would predict**

- **Expected CSAT** comes from the Part 1 recipe: given *these* waits, *these* problems and *these* complaints, what score would an
  **average** branch get?
- If a branch scores **above** that, its team is adding something extra. If it scores **below**, something is going wrong.

This "actual − expected" is just the **miss** (residual) from Part 1, averaged for each branch.

## The answer key
When we made up the data, we secretly gave each branch a hidden **team quality**, from +0.4 (great) to −0.4 (weak)
(`data/true_branch_quality.json`). At the end we'll check whether the fair comparison found it.
""")

code("""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf

sns.set_theme(style="whitegrid")
pd.set_option("display.precision", 2)
""")

# ---------------------------------------------------------------------------
md("""
## Step 1 · The usual league table (unfair)

**🗣️ In plain English:** rank the branches by their average CSAT, the way most banks do.
As always, we can only use the customers who answered the survey.
""")

code("""
df = pd.read_csv("../data/cx_pulse_customers.csv")
surveyed = df[df["responded_survey"] == 1].copy()

raw = surveyed.groupby("branch")["csat"].mean().sort_values(ascending=False)

ax = raw.sort_values().plot.barh(color="#999999", figsize=(7, 4))
ax.set_xlim(5, 7.5)
ax.set_xlabel("Average CSAT"); ax.set_title("The usual league table: average CSAT by branch")
plt.show()
raw.round(2)
""")

md("""
**👀 What you see:** Lakeside, Meadow and Hillview are at the top. City Centre, Northgate and Harbour are at the bottom.
On this table, the City Centre and Harbour teams look poor, and Meadow looks great.
""")

# ---------------------------------------------------------------------------
md("""
## Step 2 · But the branches don't face the same customers

**🗣️ In plain English:** compare how hard each branch's cases are.
""")

code("""
case_mix = surveyed.groupby("branch").agg(
    avg_wait_min=("wait_time_min", "mean"),
    avg_contacts=("contacts_to_resolve", "mean"),
    avg_fix_hours=("resolution_time_hrs", "mean"),
    complaint_rate=("had_complaint", "mean"),
).loc[raw.index]
case_mix["complaint_rate"] = case_mix["complaint_rate"].map("{:.0%}".format)
case_mix.round(1)
""")

md("""
**👀 What you see** (same order as the league table): the branches at the bottom have **longer waits, more repeat contacts,
slower fixes and more complaints**. Harbour and City Centre have the toughest cases. Meadow and Lakeside have the easiest.

So part of the league table is just measuring **how hard the cases are**, not how good the team is.
""")

# ---------------------------------------------------------------------------
md("""
## Step 3 · Work out each customer's expected CSAT

**🗣️ In plain English:** use the Part 1 recipe to predict each customer's CSAT **as if they'd been served by an average branch**.

**The key detail:** the recipe does **not** include the branch. It only knows the case (wait, contacts, complaint and so on).
So its prediction is "what this case would normally score". Whatever is left over is down to the branch.
""")

code("""
formula = (
    "csat ~ wait_time_min + resolution_time_hrs + contacts_to_resolve + staff_courtesy"
    " + had_complaint + tenure_years + C(channel, Treatment('Branch'))"
)
model = smf.ols(formula, data=surveyed).fit()

surveyed["expected"] = model.predict(surveyed)
surveyed["difference"] = surveyed["csat"] - surveyed["expected"]
surveyed[["customer_id", "branch", "wait_time_min", "had_complaint", "csat", "expected", "difference"]].head(6)
""")

md("""
**👀 What you see:** for each customer:
- **expected** = what the recipe predicts for their case
- **difference** = actual − expected. **Plus** = happier than their case would suggest. **Minus** = less happy.

One customer's difference is mostly random mood. But **averaged over a whole branch**, the mood cancels out and the branch's own effect shows through.
""")

# ---------------------------------------------------------------------------
md("""
## Step 4 · The fair league table

**🗣️ In plain English:** average the difference for each branch, and rank on that instead.

**How sure can we be?** Each branch has only about 100 survey answers, so small differences could be luck.
A simple rule of thumb gives a **margin of error** for each branch:

> **margin ≈ 2 × typical miss ÷ √(number of answers)**

With a typical miss of about 0.8 and 100 answers, that's 2 × 0.8 ÷ 10 ≈ **±0.16**. Branches inside that margin are shown in grey:
we can't say they're different from average.
""")

code("""
typical_miss = surveyed["difference"].std()

fair = surveyed.groupby("branch").agg(answers=("difference", "size"),
                                      actual=("csat", "mean"),
                                      expected=("expected", "mean"),
                                      difference=("difference", "mean"))
fair["margin"] = 2 * typical_miss / np.sqrt(fair["answers"])
fair["verdict"] = np.select(
    [fair["difference"] > fair["margin"], fair["difference"] < -fair["margin"]],
    ["better than expected", "worse than expected"], "about as expected")
fair = fair.sort_values("difference", ascending=False)

colors = fair["verdict"].map({"better than expected": "#3BAA6E",
                              "worse than expected": "#E5532E",
                              "about as expected": "#BBBBBB"})
ax = fair["difference"][::-1].plot.barh(color=colors[::-1], figsize=(7, 4))
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Actual − expected CSAT"); ax.set_title("The fair league table")
plt.show()
fair.round(2)
""")

md("""
**👀 What you see:**
- **City Centre** and **Harbour** jump up. Their raw CSAT is low, but they do **better than expected** given their very hard cases.
- **Meadow** comes out **at the bottom**. Its raw CSAT looked great, but with such easy cases it **should** have scored much higher.
- Branches in grey are within the margin of error: no clear evidence they're better or worse than average.
""")

# ---------------------------------------------------------------------------
md("""
## Step 5 · Side by side: the usual ranking vs the fair ranking
""")

code("""
compare = pd.DataFrame({
    "usual_rank": raw.rank(ascending=False).astype(int),
    "fair_rank": fair["difference"].rank(ascending=False).astype(int),
})
compare["change"] = (compare["usual_rank"] - compare["fair_rank"]).map(
    lambda x: f"up {x}" if x > 0 else (f"down {-x}" if x < 0 else "same"))
compare.sort_values("fair_rank")
""")

md("""
**👀 What you see:** some branches move a long way. **Harbour** jumps from last to 3rd and **City Centre** from 8th to 2nd,
while **Meadow** drops from 2nd to last. Judged on the usual table, the bank would have criticised two of its best teams and praised its weakest.
""")

# ---------------------------------------------------------------------------
md("""
## Step 6 · Check against the answer key

**🗣️ In plain English:** we secretly gave each branch a team quality. Did the fair comparison find it?
""")

code("""
truth = pd.Series(json.load(open("../data/true_branch_quality.json")), name="true_team_quality")
check = pd.DataFrame({"fair_difference": fair["difference"], "true_team_quality": truth}).sort_values(
    "true_team_quality", ascending=False)

ax = check.plot.barh(color=["#2EAFE5", "#333333"], figsize=(7, 4.5))
ax.invert_yaxis(); ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("CSAT points"); ax.set_title("Fair comparison vs the hidden truth")
plt.show()
check.round(2)
""")

md("""
**👀 What you see:** the fair comparison (blue) lines up closely with the hidden truth (black). It isn't perfect: City Centre is truly
the best team but came out a close 2nd behind Riverside. That gap (0.02) is far smaller than the margin of error, so it's just survey luck.
The pattern is right: the strong teams come out on top and the weak ones at the bottom. The usual league table got them badly wrong.

### 📣 The summary you could say in a meeting
> Ranking branches by average CSAT is unfair, because busy branches face longer queues, harder problems and more complaints.
> We used our satisfaction model to work out what each branch *should* score given its cases, and compared that with what it
> actually scored. On this fair measure, City Centre and Harbour, which sit near the bottom of the usual table, are among our
> strongest teams, and Meadow, second on the usual table, is underperforming. We should learn from City Centre and Harbour and
> support Meadow, the opposite of what the usual table suggests.

⚠️ **Honest caveats:**
- About 100 survey answers per branch isn't many, so treat small differences (the grey bars) as "about average".
- We treated waits and repeat contacts as part of the **case**. Some of that may really be the branch's fault (for example, poor
  staffing causing queues). If so, a fairer version would leave those out of the expected score. It's a judgement call, so say which you chose.

## ✏️ Try it yourself
1. Use all 5,000 customers (`df` instead of `surveyed`) and rerun. Do the margins get smaller? Do more branches leave the grey zone?
2. Remove `wait_time_min` from the formula, treating waits as the branch's responsibility. Which branches move?
3. Which branch has the biggest gap between its usual rank and its fair rank? What would you tell its manager?
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}

out = Path(__file__).resolve().parents[1] / "notebooks" / "03_fair_branch_comparison.ipynb"
nbf.write(nb, out)
print(f"Wrote {out}")
