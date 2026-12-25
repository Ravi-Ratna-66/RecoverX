"""
Simulate RecoverX on every failed or abandoned transaction.

1. The ML model predicts a recovery probability from the transaction's
   pre-outcome features only.
2. RecoverX's policy (simulation/policies.py) picks an action from it.
3. The shared outcome model (simulation/outcome_model.py) turns the action
   and the transaction's ground-truth recovery chance into a success chance.
4. One random draw per transaction decides the outcome. The draw is saved
   (`outcome_draw`) so simulation/baseline_comparison.py scores the other
   strategies with the SAME draws: a strategy wins only by choosing better
   actions, never by luck.

Run from the repository root:  python simulation/recovery_simulator.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from simulation.outcome_model import revenue_factor, success_probability  # noqa: E402
from simulation.policies import recoverx_policy  # noqa: E402

DATA_PATH = "data/transactions.csv"
MODEL_PATH = "ml/recovery_model.pkl"
OUTPUT_PATH = "data/recovery_simulation.csv"
SEED = 42

# The model's inputs: everything known before the outcome.
FEATURES = [
    "amount",
    "transaction_type",
    "payment_method",
    "failure_reason",
    "customer_age",
    "customer_tenure_years",
    "previous_successful_payments",
    "previous_failed_payments",
    "customer_lifetime_value",
    "subscription_status",
    "cart_value",
    "time_since_failure_hours",
    "contact_allowed",
    "recovery_attempts"
]


def load_failed_transactions(path=DATA_PATH):
    df = pd.read_csv(path)
    df = df[df["payment_status"].isin(["failed", "abandoned"])].copy()
    # The dataset's own outcome columns are not used: every strategy gets
    # its outcome from the shared outcome model instead.
    return df.drop(columns=["recovered", "recovered_revenue"], errors="ignore")


def add_recoverx_results(df, model, seed=SEED):
    probabilities = model.predict_proba(df[FEATURES])[:, 1]
    df["predicted_probability"] = probabilities
    df["predicted_probability_percentage"] = probabilities * 100

    df["recommended_action"] = [
        recoverx_policy(float(p), reason, int(attempts), float(amount), bool(contact))
        for p, reason, attempts, amount, contact in zip(
            probabilities,
            df["failure_reason"],
            df["recovery_attempts"],
            df["amount"],
            df["contact_allowed"],
        )
    ]

    df["action_success_probability"] = [
        success_probability(action, float(true_p), reason)
        for action, true_p, reason in zip(
            df["recommended_action"],
            df["true_recovery_probability"],
            df["failure_reason"],
        )
    ]

    rng = np.random.default_rng(seed)
    df["outcome_draw"] = rng.random(len(df))
    df["simulated_recovered"] = df["outcome_draw"] < df["action_success_probability"]
    collected = df["amount"] * df["recommended_action"].map(revenue_factor)
    df["simulated_recovered_revenue"] = np.where(df["simulated_recovered"], collected, 0.0)
    return df


def run_simulation():
    df = load_failed_transactions()
    model = joblib.load(MODEL_PATH)
    df = add_recoverx_results(df, model)

    at_risk = float(df["amount"].sum())
    recovered = float(df["simulated_recovered_revenue"].sum())
    expected = float(
        (df["action_success_probability"] * df["amount"] * df["recommended_action"].map(revenue_factor)).sum()
    )

    print("RecoverX simulation")
    print("-" * 60)
    print(f"Transactions processed:       {len(df):,}")
    print(f"Revenue at risk:              Rs {at_risk:,.0f}")
    print(f"Recovered revenue (drawn):    Rs {recovered:,.0f} ({recovered / at_risk:.2%})")
    print(f"Recovered revenue (expected): Rs {expected:,.0f} ({expected / at_risk:.2%})")
    print(f"Transactions recovered:       {int(df['simulated_recovered'].sum()):,} "
          f"({df['simulated_recovered'].mean():.2%})")
    print("\nAction distribution")
    print(df["recommended_action"].value_counts().to_string())

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    run_simulation()
