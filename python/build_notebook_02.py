"""Builds notebooks/02_fill_the_survey_gap.ipynb (run once; edit the notebook freely after)."""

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
# CX Pulse · Part 2 — Filling the Survey Gap

## The problem
Only about **1 in 5** customers answers the satisfaction survey. For the other 4 in 5, the bank has **no idea how they feel**.
Some of them are probably very unhappy, and nobody knows.

## The idea in plain English
In Part 1 we worked out the **recipe** for CSAT from the customers who answered.

Here's the key point: the recipe only needs things the bank **already records for every customer**: how long they waited,
how many contacts it took, whether they complained, and so on. Nobody has to answer a survey for the bank to know those.

So we can **apply the recipe to the customers who didn't answer**, and get an **estimated CSAT for every single customer**.

> It's like a weather forecast. You don't need to stand in the rain to know it'll be wet:
> if you know the clouds, wind and pressure, the forecast tells you.

**That estimated score is the CX Pulse:** a satisfaction reading for 100% of customers, not just the 20% who reply.

## The answer key, again
Because we made the data up, we secretly **do** know how the non-responders feel. We'll hide it from the model, then peek at the end
to check whether the estimates were right. A real bank couldn't do this check, which is exactly why we do it here.
""")

code("""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf

sns.set_theme(style="whitegrid")
pd.set_option("display.precision", 2)
""")

# ---------------------------------------------------------------------------
md("""
## Step 1 · Split the customers

**🗣️ In plain English:** separate the customers who answered the survey from those who didn't.
""")

code("""
df = pd.read_csv("../data/cx_pulse_customers.csv")

surveyed = df[df["responded_survey"] == 1].copy()
not_surveyed = df[df["responded_survey"] == 0].copy()

print(f"Answered the survey : {len(surveyed):,}")
print(f"Didn't answer       : {len(not_surveyed):,}   <- we want to know how these customers feel")
""")

md("""
**👀 What you see:** about 1,000 customers we know about and 4,000 we don't. The 4,000 are the "survey gap".
""")

# ---------------------------------------------------------------------------
md("""
## Step 2 · Learn the recipe from the customers who answered

**🗣️ In plain English:** this is exactly the model from Part 1. It learns only from the customers who answered,
because they're the only ones whose CSAT we know.
""")

code("""
formula = (
    "csat ~ wait_time_min + resolution_time_hrs + contacts_to_resolve + staff_courtesy"
    " + had_complaint + tenure_years + C(channel, Treatment('Branch'))"
)
model = smf.ols(formula, data=surveyed).fit()
print("Recipe learned from", len(surveyed), "survey answers")
model.params.round(3)
""")

md("""
**👀 What you see:** the recipe. The first number (**Intercept**) is the starting score, and each other number is how much CSAT changes per unit.
We've left out age and products held, because Part 1 showed they make no difference.
""")

# ---------------------------------------------------------------------------
md("""
## Step 3 · Apply the recipe to everyone who didn't answer

**🗣️ In plain English:** for each non-responder, plug their details into the recipe to get their **estimated CSAT** (their CX Pulse).

`model.predict(...)` does this for all 4,000 customers in one go. First, here's what it does for **one** customer, worked out by hand.
""")

code("""
customer = not_surveyed.iloc[0]
b = model.params

print(f"Customer {customer['customer_id']} ({customer['channel']}) — never answered the survey\\n")
lines = [
    ("Starting score",              b["Intercept"],                                     None),
    ("Wait (min)",                  b["wait_time_min"] * customer["wait_time_min"],      customer["wait_time_min"]),
    ("Resolution time (hrs)",       b["resolution_time_hrs"] * customer["resolution_time_hrs"], customer["resolution_time_hrs"]),
    ("Contacts to resolve",         b["contacts_to_resolve"] * customer["contacts_to_resolve"], customer["contacts_to_resolve"]),
    ("Staff courtesy (1-5)",        b["staff_courtesy"] * customer["staff_courtesy"],    customer["staff_courtesy"]),
    ("Complained (1 = yes)",        b["had_complaint"] * customer["had_complaint"],      customer["had_complaint"]),
    ("Years with bank",             b["tenure_years"] * customer["tenure_years"],        customer["tenure_years"]),
]
channel_effect = {"App": b["C(channel, Treatment('Branch'))[T.App]"],
                  "Call Centre": b["C(channel, Treatment('Branch'))[T.Call Centre]"],
                  "Branch": 0.0}[customer["channel"]]
lines.append((f"Channel ({customer['channel']} vs Branch)", channel_effect, None))

total = 0
for label, points, value in lines:
    total += points
    shown = f"(their value: {value})" if value is not None else ""
    print(f"  {label:<28} {points:+6.2f}  {shown}")
print(f"  {'= Estimated CSAT':<28} {total:6.2f}")
print(f"\\nmodel.predict gives        : {model.predict(not_surveyed.iloc[[0]]).iloc[0]:.2f}")
""")

md("""
**👀 What you see:** start from the starting score, then add or take away points for each part of their experience.
The total is their estimated CSAT, and `model.predict` gets exactly the same answer.

Now do it for everyone:
""")

code("""
not_surveyed["pulse"] = model.predict(not_surveyed)
not_surveyed[["customer_id", "channel", "wait_time_min", "contacts_to_resolve",
              "staff_courtesy", "had_complaint", "pulse"]].head(8)
""")

md("""
**👀 What you see:** every non-responder now has a **pulse**, an estimated CSAT. The survey gap is filled.
""")

# ---------------------------------------------------------------------------
md("""
## Step 4 · Peek at the answer key: were the estimates right?

**🗣️ In plain English:** we secretly know these customers' real CSAT. Compare it with the estimates.
""")

code("""
miss = not_surveyed["csat"] - not_surveyed["pulse"]
typical_miss = (miss ** 2).mean() ** 0.5

print(f"Average real CSAT      : {not_surveyed['csat'].mean():.2f}")
print(f"Average estimated CSAT : {not_surveyed['pulse'].mean():.2f}")
print(f"Typical miss per person: {typical_miss:.1f} points")

fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(not_surveyed["csat"], not_surveyed["pulse"], alpha=0.15, s=8)
ax.plot([0, 10], [0, 10], color="#E5532E", lw=2, label="perfect estimate")
ax.set_xlabel("Real CSAT (hidden)"); ax.set_ylabel("Estimated CSAT (CX Pulse)"); ax.legend()
ax.set_title("Estimates vs reality for customers who never answered")
plt.show()
""")

md("""
**👀 What you see:**
- **On average, the estimate is almost exactly right.** The bank's overall satisfaction figure is accurate even without the survey.
- **For one person, it's typically off by about 0.8 points.** If the pulse says 6, the real score is probably somewhere between about 5 and 7.
  That 0.8 is the random "mood" we built into the data, which no model can predict.
- In the chart, the dots follow the red line: higher estimates go with higher real scores.

**🏦 What it means for the bank:** the pulse is **good for spotting groups and patterns**, like "this customer is probably unhappy",
but it's not a precise reading for each individual. Use it to decide **who to look at**, not as a fact about a person.
""")

# ---------------------------------------------------------------------------
md("""
## Step 5 · Use it: find unhappy customers who never told us

**🗣️ In plain English:** list every non-responder whose pulse is **below 5**. These are customers the model thinks had a bad experience,
but who never said so.
""")

code("""
flagged = not_surveyed[not_surveyed["pulse"] < 5]
truly_unhappy = (flagged["csat"] < 5).mean()

print(f"Customers flagged as probably unhappy : {len(flagged):,}")
print(f"...who really were unhappy (CSAT < 5) : {truly_unhappy:.0%}   (checked with the hidden answer key)")
""")

md("""
**👀 What you see:** the model flags several hundred customers who never answered the survey, and about **3 in 4** of them really were unhappy.

**🏦 What it means for the bank:** without the pulse, these customers would be invisible. Now the bank has a list it can act on:
a follow-up call, an apology, or fixing whatever went wrong.
""")

# ---------------------------------------------------------------------------
md("""
## Step 6 · Does it matter? Do these customers actually leave?

**🗣️ In plain English:** the data also records whether each customer **left the bank** within 6 months.
If the pulse is useful, customers with a low pulse should leave more often. Let's group customers by their pulse and count.
""")

code("""
not_surveyed["pulse_band"] = pd.cut(not_surveyed["pulse"], bins=[0, 5, 6, 7, 8, 10],
                                    labels=["under 5", "5-6", "6-7", "7-8", "8+"])
left = not_surveyed.groupby("pulse_band", observed=True)["churned_6m"].mean()

ax = left.plot.bar(color="#E5532E", rot=0, figsize=(7, 3.5), label="share who left")
ax.axhline(not_surveyed["churned_6m"].mean(), color="grey", ls="--", label="average")
ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
ax.set_xlabel("CX Pulse (estimated CSAT)"); ax.set_ylabel("Share who left the bank")
ax.set_title("Customers with a low pulse leave far more often"); ax.legend()
plt.show()
left.map("{:.0%}".format)
""")

md("""
**👀 What you see:** customers with a pulse **under 5** left the bank far more often than average, and those with a high pulse rarely left.

**🏦 What it means for the bank:** the pulse isn't just a number. It points at the customers the bank is most likely to **lose**,
and none of them had answered a survey.

### 📣 The summary you could say in a meeting
> Only 1 in 5 customers answers our survey. Using what drives satisfaction, we estimated CSAT for the other 4 in 5 from data we
> already hold, like wait times, repeat contacts and complaints. The estimates are accurate on average and good at spotting
> unhappy customers: about 3 in 4 customers we flag really are unhappy, and they leave the bank at more than twice the average rate.
> That gives us a list of at-risk customers we'd otherwise never have known about.

⚠️ **Honest caveat:** here, who answered the survey was random. In real life, the people who answer may be different from those who don't
(for example, angrier customers may be more likely to reply). If so, the recipe might not fit the silent customers perfectly.
It's worth checking now and then by surveying a small random sample of them.

## ✏️ Try it yourself
1. Change the threshold in Step 5 from 5 to 4. How many customers get flagged, and what share are really unhappy?
2. Which channel has the most flagged customers? (Hint: `flagged["channel"].value_counts()`.)
3. Use only 200 survey answers instead of 1,000 (`surveyed.sample(200, random_state=1)` in Step 2). Does the typical miss get worse?

**Next, Part 3:** the same recipe, used to compare **branches** fairly.
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}

out = Path(__file__).resolve().parents[1] / "notebooks" / "02_fill_the_survey_gap.ipynb"
nbf.write(nb, out)
print(f"Wrote {out}")
