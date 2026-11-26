"""
CX Pulse — synthetic customer dataset generator.

Creates one row per customer with service-experience characteristics, a home
branch, a CSAT score, whether the customer answered the survey, and whether
they left the bank within 6 months.

The "true" effects are planted on purpose and saved to data/, so you can check
whether regression recovers them:
  - data/true_effects.json         the CSAT recipe
  - data/true_branch_quality.json  each branch's hidden quality (CSAT points)

Two columns (age, products_held) have NO effect on CSAT — a good test of
whether you can spot a useless variable.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_CUSTOMERS = 5000
SURVEY_RESPONSE_RATE = 0.20      # only 1 in 5 customers answers the survey

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# The planted "truth" for CSAT (0–10 scale)
# ---------------------------------------------------------------------------
TRUE_CSAT = {
    "intercept": 7.6,
    "wait_time_min": -0.06,          # each extra minute waiting
    "resolution_time_hrs": -0.04,    # each extra hour to resolve
    "contacts_to_resolve": -0.50,    # each extra contact needed
    "staff_courtesy": 0.60,          # each courtesy point (1–5)
    "had_complaint": -1.20,          # raised a formal complaint
    "tenure_years": 0.03,            # each year as a customer
    "channel_App": 0.30,             # vs Branch (baseline)
    "channel_Call Centre": -0.25,    # vs Branch (baseline)
    "age": 0.0,                      # no real effect
    "products_held": 0.0,            # no real effect
    "noise_sd": 0.8,
}

# ---------------------------------------------------------------------------
# Branches
#   busyness: how hard the branch's cases are (1 = average). Busy branches have
#             longer waits, slower fixes and more repeat contacts.
#   quality:  the branch team's hidden effect on CSAT, on top of everything we
#             measure (e.g. how well staff explain things). This is the answer key
#             for the fair branch comparison.
# ---------------------------------------------------------------------------
BRANCHES = {
    #  name           busyness  quality
    "City Centre":   (1.6,      +0.40),   # hardest cases, but a great team
    "Harbour":       (1.4,      +0.10),
    "Northgate":     (1.3,      -0.20),
    "Riverside":     (1.1,      +0.20),
    "Old Town":      (1.0,       0.00),
    "Parkside":      (1.0,      -0.10),
    "Westfield":     (0.9,      +0.10),
    "Hillview":      (0.8,      -0.10),
    "Lakeside":      (0.7,      +0.00),
    "Meadow":        (0.6,      -0.40),   # easiest cases, but a weak team
}


def generate(n: int = N_CUSTOMERS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    segment = rng.choice(["Mass", "Affluent", "Private"], n, p=[0.65, 0.28, 0.07])
    channel = rng.choice(["Branch", "Call Centre", "App"], n, p=[0.35, 0.35, 0.30])
    branch = rng.choice(list(BRANCHES), n)
    busyness = np.array([BRANCHES[b][0] for b in branch])
    branch_quality = np.array([BRANCHES[b][1] for b in branch])

    age = rng.integers(21, 70, n)
    tenure_years = np.clip(rng.gamma(2.0, 3.0, n), 0, (age - 18)).round(1)
    products_held = np.clip(rng.poisson(1.5, n) + 1 + (segment != "Mass"), 1, 7)

    # Wait times depend on channel (app fastest, call centre slowest) and branch busyness
    wait_mean = np.select(
        [channel == "Branch", channel == "Call Centre", channel == "App"], [12, 15, 3]
    ) * busyness
    wait_time_min = np.clip(rng.gamma(2.0, wait_mean / 2.0), 0, 60).round(1)

    resolution_time_hrs = np.clip(rng.exponential(10 * busyness), 0.1, 96).round(1)
    contacts_to_resolve = np.clip(rng.poisson(0.8 * busyness) + 1, 1, 6)
    staff_courtesy = np.clip(rng.normal(3.6, 0.9, n).round(), 1, 5).astype(int)

    # Complaints are more likely after a poor experience
    complaint_logit = -3.0 + 0.04 * resolution_time_hrs + 0.4 * (contacts_to_resolve - 1)
    had_complaint = (rng.random(n) < 1 / (1 + np.exp(-complaint_logit))).astype(int)

    t = TRUE_CSAT
    csat = (
        t["intercept"]
        + t["wait_time_min"] * wait_time_min
        + t["resolution_time_hrs"] * resolution_time_hrs
        + t["contacts_to_resolve"] * (contacts_to_resolve - 1)
        + t["staff_courtesy"] * (staff_courtesy - 3)
        + t["had_complaint"] * had_complaint
        + t["tenure_years"] * tenure_years
        + t["channel_App"] * (channel == "App")
        + t["channel_Call Centre"] * (channel == "Call Centre")
        + branch_quality
        + rng.normal(0, t["noise_sd"], n)
    )
    csat = np.clip(csat, 0, 10).round(1)

    # Did they leave within 6 months? Unhappy customers and complainers leave more.
    churn_logit = (
        -1.6
        - 0.55 * (csat - 7)
        + 0.8 * had_complaint
        - 0.06 * tenure_years
        - 0.25 * (products_held - 2)
    )
    churned_6m = (rng.random(n) < 1 / (1 + np.exp(-churn_logit))).astype(int)

    # Only some customers answer the survey (chosen at random here)
    responded_survey = (rng.random(n) < SURVEY_RESPONSE_RATE).astype(int)

    return pd.DataFrame(
        {
            "customer_id": [f"C{100000 + i}" for i in range(n)],
            "branch": branch,
            "segment": segment,
            "channel": channel,
            "age": age,
            "tenure_years": tenure_years,
            "products_held": products_held,
            "wait_time_min": wait_time_min,
            "resolution_time_hrs": resolution_time_hrs,
            "contacts_to_resolve": contacts_to_resolve,
            "staff_courtesy": staff_courtesy,
            "had_complaint": had_complaint,
            "responded_survey": responded_survey,
            "csat": csat,
            "churned_6m": churned_6m,
        }
    )


if __name__ == "__main__":
    df = generate()
    out = DATA_DIR / "cx_pulse_customers.csv"
    df.to_csv(out, index=False)
    (DATA_DIR / "true_effects.json").write_text(json.dumps(TRUE_CSAT, indent=2))
    quality = {name: q for name, (_, q) in BRANCHES.items()}
    (DATA_DIR / "true_branch_quality.json").write_text(json.dumps(quality, indent=2))
    print(f"Wrote {len(df):,} customers to {out}")
    print(df.describe(include="all").T[["mean", "min", "max"]].round(2))
