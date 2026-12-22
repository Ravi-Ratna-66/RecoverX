"""
Compare RecoverX with simpler strategies under the same outcome model.

Every strategy is scored with the same ground-truth recovery chances, the
same action effects (simulation/outcome_model.py) and the same random draw
per transaction (`outcome_draw`, saved by recovery_simulator.py), so the
uplift measures only the quality of the chosen actions.

Strategies:
  - No recovery:      nothing is done.
  - Naive retry:      retry every failed payment the customer allows contact
                      for; no guardrails.
  - Naive + guardrails: naive retry obeying RecoverX's guardrails (shows
                      what the safety rules alone cost).
  - Rules v1:         the original hand-written RecoverX rules.
  - RecoverX:         guardrails + highest expected revenue per transaction.

Revenue is reported as an expected value (sum of success chance x amount
collected), which has no sampling noise; drawn outcomes are reported too.
The comparison runs twice: with the assumed action effects, and with the
failure-specific bonuses switched off, to show how much the result depends
on those assumptions.

Run after recovery_simulator.py:  python simulation/baseline_comparison.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from simulation.outcome_model import expected_revenue, revenue_factor, success_probability  # noqa: E402
from simulation.policies import guardrail_action, naive_policy, rules_policy_v1  # noqa: E402

DATA_PATH = "data/recovery_simulation.csv"
OUTPUT_PATH = "data/baseline_comparison.csv"
SUMMARY_PATH = "results/simulation_summary.json"


def strategy_actions(df):
    return {
        "naive_retry": [naive_policy(bool(c)) for c in df["contact_allowed"]],
        # Naive retry, but obeying the same guardrails as RecoverX: shows
        # what the safety rules alone cost.
        "naive_retry_with_guardrails": [
            guardrail_action(int(a), float(m), bool(c)) or "RETRY"
            for a, m, c in zip(df["recovery_attempts"], df["amount"], df["contact_allowed"])
        ],
        "rules_v1": [
            rules_policy_v1(float(p), reason, int(a), float(m), bool(c))
            for p, reason, a, m, c in zip(
                df["predicted_probability"], df["failure_reason"],
                df["recovery_attempts"], df["amount"], df["contact_allowed"],
            )
        ],
        "recoverx": list(df["recommended_action"]),
    }


def expected_total(df, actions, use_bonuses=True):
    return float(sum(
        expected_revenue(action, float(true_p), reason, float(amount), use_bonuses)
        for action, true_p, reason, amount in zip(
            actions, df["true_recovery_probability"], df["failure_reason"], df["amount"]
        )
    ))


def compare(df, use_bonuses=True):
    at_risk = float(df["amount"].sum())
    totals = {name: expected_total(df, acts, use_bonuses) for name, acts in strategy_actions(df).items()}
    naive = totals["naive_retry"]
    return {
        "revenue_at_risk": round(at_risk, 2),
        "strategies": {
            name: {
                "expected_revenue": round(total, 2),
                "recovery_rate": round(total / at_risk, 4),
                "vs_naive_pct": round((total - naive) / naive * 100, 2),
            }
            for name, total in [("no_recovery", 0.0), *totals.items()]
        },
    }


def main():
    df = pd.read_csv(DATA_PATH)

    with_effects = compare(df, use_bonuses=True)
    without_bonuses = compare(df, use_bonuses=False)

    # Drawn outcomes with the shared draws, for the dashboard.
    naive_actions = strategy_actions(df)["naive_retry"]
    naive_p = np.array([
        success_probability(a, float(t), r)
        for a, t, r in zip(naive_actions, df["true_recovery_probability"], df["failure_reason"])
    ])
    df["baseline_recovered"] = False
    df["baseline_recovered_revenue"] = 0.0
    df["naive_recovered"] = df["outcome_draw"] < naive_p
    df["naive_recovered_revenue"] = np.where(
        df["naive_recovered"], df["amount"] * pd.Series(naive_actions).map(revenue_factor).to_numpy(), 0.0
    )

    summary = {
        "transactions": int(len(df)),
        "expected_with_assumed_action_effects": with_effects,
        "expected_without_failure_specific_bonuses": without_bonuses,
        "drawn_outcomes_shared_draws": {
            "naive_retry_revenue": round(float(df["naive_recovered_revenue"].sum()), 2),
            "recoverx_revenue": round(float(df["simulated_recovered_revenue"].sum()), 2),
            "naive_retry_transactions": int(df["naive_recovered"].sum()),
            "recoverx_transactions": int(df["simulated_recovered"].sum()),
        },
        "recoverx_action_distribution": df["recommended_action"].value_counts().to_dict(),
    }

    Path(SUMMARY_PATH).parent.mkdir(exist_ok=True)
    Path(SUMMARY_PATH).write_text(json.dumps(summary, indent=2))
    df.to_csv(OUTPUT_PATH, index=False)

    def show(title, result):
        print(title)
        for name, r in result["strategies"].items():
            print(f"  {name:<28} Rs {r['expected_revenue']:>14,.0f}  "
                  f"({r['recovery_rate']:.2%})  vs naive {r['vs_naive_pct']:+.2f}%")

    print(f"Transactions: {len(df):,}   Revenue at risk: Rs {with_effects['revenue_at_risk']:,.0f}\n")
    show("Expected revenue, assumed action effects", with_effects)
    show("\nExpected revenue, no failure-specific bonuses", without_bonuses)
    print(f"\nSaved: {SUMMARY_PATH}, {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
