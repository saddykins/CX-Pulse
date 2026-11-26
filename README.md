# CX Pulse

### 📊 [View the live dashboards →](https://saddykins.github.io/CX-Pulse/)

A customer-level companion to **CX Momentum**. Where Momentum tracks *branches* over time, Pulse looks at *individual customers*:
what drives their satisfaction, how satisfied the customers who never answer surveys probably are, and which branches really perform best.

It uses one method throughout, **multiple linear regression**, applied three ways. The dataset is synthetic, with the true answers
planted so every result can be checked.

## The three parts

| Part | Question | How regression helps | Notebook |
|---|---|---|---|
| 1 | What drives CSAT? | Works out the "recipe": how much each part of the experience moves CSAT | [01_what_drives_csat.ipynb](notebooks/01_what_drives_csat.ipynb) |
| 2 | How do customers who didn't answer the survey feel? | Applies the recipe to non-responders to estimate their CSAT (the **CX Pulse**) | [02_fill_the_survey_gap.ipynb](notebooks/02_fill_the_survey_gap.ipynb) |
| 3 | Which branches really perform best? | Compares each branch's actual CSAT with what its case mix predicts | [03_fair_branch_comparison.ipynb](notebooks/03_fair_branch_comparison.ipynb) |

Every notebook is written in plain English: what each step does, the code, what you see, and what it means for the bank.

## Dashboards

Each part also has an interactive dashboard:

| Dashboard | Link |
|---|---|
| Overview | [saddykins.github.io/CX-Pulse](https://saddykins.github.io/CX-Pulse/) |
| 1 · What drives CSAT | [drivers](https://saddykins.github.io/CX-Pulse/drivers.html) |
| 2 · Filling the survey gap | [survey-gap](https://saddykins.github.io/CX-Pulse/survey-gap.html) |
| 3 · Comparing branches fairly | [branches](https://saddykins.github.io/CX-Pulse/branches.html) |

They're self-contained HTML (no external libraries), work in light and dark mode and on phones, and every chart has a "Show the numbers" table.
The source is in [`docs/`](docs/), served by GitHub Pages. To rebuild after changing the data: `.venv/bin/python python/build_dashboards.py`.

## Dataset

`data/cx_pulse_customers.csv`: 5,000 synthetic bank customers. About 20% answered the satisfaction survey.

| Column | Description |
|---|---|
| `branch` | Home branch (10 branches, from busy City Centre to quiet Meadow) |
| `segment` | Mass / Affluent / Private |
| `channel` | Branch / Call Centre / App |
| `age`, `tenure_years`, `products_held` | Customer profile |
| `wait_time_min`, `resolution_time_hrs`, `contacts_to_resolve` | Service experience |
| `staff_courtesy` | 1–5 rating |
| `had_complaint` | 1 if a formal complaint was raised |
| `responded_survey` | 1 if the customer answered the CSAT survey |
| `csat` | 0–10 satisfaction score. Kept for everyone so results can be checked, but the notebooks treat it as known only for survey responders |
| `churned_6m` | 1 if the customer left within 6 months (used in Part 2 to show low-pulse customers leave more) |

Answer keys:
- `data/true_effects.json`: the true CSAT recipe. `age` and `products_held` have **no** effect on purpose.
- `data/true_branch_quality.json`: each branch team's hidden quality, from +0.4 to −0.4 CSAT points.

## Run it

```bash
cd CX-Pulse
python3 -m venv .venv
.venv/bin/pip install pandas numpy scikit-learn statsmodels matplotlib seaborn jupyter
.venv/bin/python python/01_generate_customers.py   # regenerate the data (optional)
.venv/bin/jupyter lab notebooks/
```

You can also open the notebooks in VS Code and select the `.venv` interpreter.
The `python/build_notebook_0*.py` scripts rebuild the notebooks from scratch.

## Results

**Part 1: what drives CSAT** (learned from 997 survey answers, R² = 0.72)

| Improvement | CSAT gain per customer |
|---|---|
| Prevent a complaint | +1.1 |
| Raise courtesy by 1 point | +0.6 |
| Resolve 1 contact sooner | +0.45 |
| Cut wait by 5 minutes | +0.3 |
| Age, products held | no effect (correctly found) |

**Part 2: filling the survey gap** (4,003 customers who didn't answer)

| | |
|---|---|
| Average estimated vs real CSAT | 6.52 vs 6.53 |
| Typical miss per customer | 0.8 points |
| Flagged as probably unhappy (pulse < 5) | 461 customers, 76% truly unhappy |
| Share of flagged customers who left | 42% (vs 17% overall) |

**Part 3: fair branch comparison**

| Branch | Usual rank (raw CSAT) | Fair rank (actual − expected) |
|---|---|---|
| Harbour | 10th | 3rd |
| City Centre | 8th | 2nd |
| Meadow | 2nd | 10th |

The fair ranking lines up with the hidden branch quality; the usual ranking does not.
