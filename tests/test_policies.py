import pandas as pd

from simulation.baseline_comparison import compare
from simulation.policies import naive_policy, recoverx_policy, rules_policy_v1


def test_guardrails_come_first():
    assert recoverx_policy(0.9, "network_error", 0, 500, False) == "DO_NOT_CONTACT"
    assert recoverx_policy(0.9, "network_error", 3, 500, True) == "ESCALATE"
    assert recoverx_policy(0.9, "network_error", 0, 60000, True) == "ESCALATE"


def test_picks_the_action_suited_to_the_failure():
    assert recoverx_policy(0.7, "network_error", 0, 25000, True) == "RETRY"
    assert recoverx_policy(0.7, "bank_declined", 0, 25000, True) == "ALTERNATIVE_PAYMENT"
    assert recoverx_policy(0.7, "checkout_abandoned", 0, 25000, True) == "REMINDER"


def test_no_discount_above_the_limit():
    assert recoverx_policy(0.7, "insufficient_funds", 0, 500, True) == "DISCOUNT"
    assert recoverx_policy(0.7, "insufficient_funds", 0, 25000, True) != "DISCOUNT"


def test_v1_rules_escalate_low_probability():
    assert rules_policy_v1(0.2, "network_error", 0, 500, True) == "ESCALATE"


def test_naive_policy():
    assert naive_policy(True) == "RETRY"
    assert naive_policy(False) == "DO_NOT_CONTACT"


def test_strategies_are_scored_with_the_same_outcome_model():
    # If RecoverX chose exactly what naive retry chooses, the uplift must be 0.
    df = pd.DataFrame({
        "amount": [1000.0, 2000.0],
        "true_recovery_probability": [0.5, 0.4],
        "failure_reason": ["network_error", "bank_declined"],
        "predicted_probability": [0.5, 0.4],
        "recovery_attempts": [0, 0],
        "contact_allowed": [True, True],
        "recommended_action": ["RETRY", "RETRY"],
    })
    result = compare(df)
    assert result["strategies"]["recoverx"]["vs_naive_pct"] == 0.0
