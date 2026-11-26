"""Builds notebooks/01_what_drives_csat.ipynb (run once; edit the notebook freely after)."""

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
# CX Pulse · Part 1 — What Drives CSAT?

## The story so far
A bank sends a satisfaction survey after customers contact it. Customers score their experience from **0 (awful) to 10 (excellent)**.
That score is called **CSAT** (customer satisfaction).

Like most banks, only about **1 in 5 customers answers**. For those who do, the bank knows *how* happy they are,
but not ***why***. A score of 4 doesn't say "I waited too long" or "the staff were rude".

## What this notebook does
It works out **what makes CSAT go up or down, and by how much**, using **multiple linear regression**.

## Multiple linear regression in plain English
Think of CSAT as a **cake**, and the customer's experience as the **ingredients**: how long they waited, how polite the staff were,
whether they had to complain, and so on.

Regression looks at hundreds of finished cakes and works out the **recipe**:

> **CSAT = a starting score − a bit for each minute waited + a bit for each courtesy point − a chunk if they complained − …**

Each "bit" is called a **coefficient** (or **effect**). It answers one question:
*"If this one ingredient goes up by 1, and nothing else changes, how much does CSAT change?"*

## The secret answer key
The customers in this project are **made up**. We wrote the true recipe ourselves when we created them (`data/true_effects.json`).
Real data never comes with an answer key, so this lets us check whether regression gets it right.

## Words you'll see
| Word | Plain meaning |
|---|---|
| **Target** | the thing we're trying to explain (CSAT) |
| **Driver** (or feature) | an ingredient that might affect CSAT (wait time, courtesy…) |
| **Coefficient / effect** | how much CSAT changes when that driver goes up by 1 |
| **p-value** | the chance an effect is just luck. Below 0.05 = we treat it as real |
| **R²** | the share of the differences in CSAT that the model explains (0 = none, 1 = all) |
| **Residual / miss** | actual CSAT − the model's prediction |
""")

code("""
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf

sns.set_theme(style="whitegrid")
pd.set_option("display.precision", 2)
""")

# ---------------------------------------------------------------------------
md("""
## Step 1 · Look at the data

**🗣️ In plain English:** load the customer list and see what we've got.
""")

code("""
df = pd.read_csv("../data/cx_pulse_customers.csv")
surveyed = df[df["responded_survey"] == 1]

print(f"Customers in total     : {len(df):,}")
print(f"Answered the survey    : {len(surveyed):,}  ({len(surveyed) / len(df):.0%})")
print(f"Average CSAT (surveyed): {surveyed['csat'].mean():.1f} out of 10")
surveyed.head()
""")

md("""
**👀 What you see:** one row per customer. For each one we know their branch, channel, how long they waited,
how many contacts it took, how polite staff were (1–5), whether they complained, and their CSAT.

**Important:** in real life the bank only knows CSAT for the customers who **answered**. So everything in this notebook uses
only the surveyed customers (`surveyed`). We'll come back to the others in Part 2.
""")

# ---------------------------------------------------------------------------
md("""
## Step 2 · A first look, one driver at a time

**🗣️ In plain English:** before building the model, draw a few pictures to see whether anything obviously goes with high or low CSAT.
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
for ax, col in zip(axes, ["wait_time_min", "staff_courtesy", "contacts_to_resolve"]):
    sns.regplot(data=surveyed, x=col, y="csat", ax=ax,
                scatter_kws={"alpha": 0.3, "s": 10}, line_kws={"color": "#E5532E"})
    ax.set_title(f"CSAT vs {col}")
plt.tight_layout()
plt.show()
""")

md("""
**👀 What you see:** each dot is a customer. The red line shows the general trend.
- **Longer waits** → lower CSAT (the line slopes down)
- **More courteous staff** → higher CSAT (the line slopes up)
- **More contacts needed** → lower CSAT

**⚠️ Why we can't stop here:** each picture looks at **one** driver and ignores the rest. That can mislead.
For example, App customers barely wait *and* they like the App, so the wait-time picture gives waiting some credit
that really belongs to the App. The model in Step 3 looks at **all the drivers together** and shares out the credit fairly.
""")

# ---------------------------------------------------------------------------
md("""
## Step 3 · Build the model

**🗣️ In plain English:** give the computer CSAT and all the possible drivers, and ask it to find the recipe.

**How it finds the recipe:** it tries out recipes until it finds the one whose predictions are **closest to the real CSAT scores**.
"Closest" means the **misses** (actual − predicted), squared and added up, are as small as possible. That's why it's called
**least squares** (`ols` = ordinary least squares).

**💻 Reading the code:**
- `csat ~ wait_time_min + ...` means "explain CSAT using wait time and …". Read `~` as "explained by".
- `C(channel, Treatment('Branch'))` tells it that channel is a category, and to compare App and Call Centre **against Branch**.
- We include `age` and `products_held` even though we planted no effect for them. Can the model spot that they're useless?
""")

code("""
formula = (
    "csat ~ wait_time_min + resolution_time_hrs + contacts_to_resolve + staff_courtesy"
    " + had_complaint + tenure_years + age + products_held"
    " + C(channel, Treatment('Branch'))"
)
model = smf.ols(formula, data=surveyed).fit()

nice_names = {
    "C(channel, Treatment('Branch'))[T.App]": "channel_App",
    "C(channel, Treatment('Branch'))[T.Call Centre]": "channel_Call Centre",
}
results = pd.DataFrame({
    "effect_on_csat": model.params,
    "p_value": model.pvalues,
}).rename(index=nice_names).drop("Intercept")
results["real?"] = results["p_value"].map(lambda p: "yes" if p < 0.05 else "no")
results.sort_values("effect_on_csat").round({"effect_on_csat": 2, "p_value": 3})
""")

md("""
**👀 How to read the table:**
- **effect_on_csat:** how much CSAT changes when that driver goes up by 1, with everything else unchanged.
  **Minus** = lowers CSAT. **Plus** = raises CSAT.
- **p_value:** the chance the effect is just luck. "0.00" means it's so small it rounds to zero, so definitely not luck.
- **real?:** "yes" if the p-value is below 0.05.

**What it found, in plain words:**

| Driver | What it means |
|---|---|
| had_complaint | A complaint costs about **1.1 points** |
| staff_courtesy | Each courtesy point (on the 1–5 scale) adds about **0.6** |
| contacts_to_resolve | Each extra contact costs about **0.45** |
| channel_App / Call Centre | Compared with Branch, App customers score about **0.35 higher**, Call Centre about **0.2 lower** |
| wait_time_min | Each minute waiting costs about **0.06**, so 10 minutes ≈ 0.6 |
| resolution_time_hrs | Each hour to fix the problem costs about **0.035**, so a full day ≈ 0.8 |
| tenure_years | Each year with the bank adds a little, about **0.03** |
| **age, products_held** | **No effect** (real? = no) ✅ |
""")

code("""
print(f"R² = {model.rsquared:.2f}")
""")

md("""
**👀 R²:** the model explains about **70%** of why some customers are happier than others.
The other 30% is down to things we can't see, like mood or what happened that morning. No model can explain that part.
""")

# ---------------------------------------------------------------------------
md("""
## Step 4 · Check against the answer key

**🗣️ In plain English:** we wrote the true recipe ourselves. Put the model's answers next to it. Did it get them right?
""")

code("""
truth = pd.Series(json.load(open("../data/true_effects.json")))
check = pd.DataFrame({"model_found": results["effect_on_csat"], "true_recipe": truth}).dropna()
check.round(2)
""")

md("""
**👀 What you see:** the model's answers are close to the true recipe, and it correctly found that age and products held do nothing. 🎯

**Why not exactly right?** It only had about 1,000 survey answers, and every customer has some random "mood" in their score.
It's like a poll of 1,000 people: close to the truth, but never exact. More data would bring it closer.

**🏦 Why this matters:** with real data there's no answer key. This step shows the method can be trusted,
so you can rely on it when you use it on data where you can't check.
""")

# ---------------------------------------------------------------------------
md("""
## Step 5 · What should the bank fix first?

**🗣️ In plain English:** the recipe tells us how much CSAT each improvement is worth. So we can ask "what if?"

**How it's calculated:** size of the change × effect. For example, cutting the wait by 5 minutes = 5 × 0.06 = 0.3 points.
""")

code("""
b = results["effect_on_csat"]
what_if = pd.Series({
    "Prevent a complaint":           -1 * b["had_complaint"],
    "Raise courtesy by 1 point":      1 * b["staff_courtesy"],
    "Resolve 1 contact sooner":      -1 * b["contacts_to_resolve"],
    "Resolve 8 hours faster":        -8 * b["resolution_time_hrs"],
    "Cut wait by 5 minutes":         -5 * b["wait_time_min"],
}, name="CSAT gain per customer").sort_values(ascending=False)

what_if.plot.barh(color="#2EAFE5", figsize=(7, 3.5))
plt.gca().invert_yaxis()
plt.xlabel("CSAT points gained per customer")
plt.title("What is each improvement worth?")
plt.show()
what_if.round(2)
""")

md("""
**🏦 What it means for the bank:** the biggest wins come from **preventing complaints**, **courteous staff** and
**fixing things first time**. Shorter waits help too, but each minute is worth less than people often assume.

Combine these numbers with the **cost** of each change and you can work out which investment gives the best return.

### 📣 The summary you could say in a meeting
> We analysed about 1,000 survey responses to find what drives customer satisfaction. Preventing complaints matters most,
> at about 1.1 points each. Courteous staff add about 0.6 points per step on the courtesy scale, and every extra time a customer
> has to get in touch costs about 0.45. Waiting matters too, about 0.3 points for every 5 minutes. A customer's age and
> how many products they hold make no difference, so we should focus on service and people, not on types of customer.

⚠️ **Honest caveat:** regression shows what is **linked** to CSAT. Here we know the links are causes because we built the data.
With real data, say "is linked to" rather than "causes".

## ✏️ Try it yourself
1. Remove `age` and `products_held` from the formula and rerun Step 3. Do the other effects change much?
2. Fit `csat ~ wait_time_min` on its own. Is the wait effect bigger than in Step 3? (Hint: the App's credit gets mixed in.)
3. Change `surveyed` to `df` in Step 3, so the model uses all 5,000 customers. Do the answers get closer to the answer key?

**Next, Part 2:** the model learned from 1,000 survey answers. What can it tell us about the **4,000 customers who never answered**?
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}

out = Path(__file__).resolve().parents[1] / "notebooks" / "01_what_drives_csat.ipynb"
nbf.write(nb, out)
print(f"Wrote {out}")
