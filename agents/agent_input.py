"""
What the LLM agents are allowed to see.

A transaction row from the CSVs also carries outcome columns: the dataset's
`recovered`, the simulator's `simulated_recovered`, `recommended_action`,
the ground-truth `true_recovery_probability`, and so on. Showing any of
those to an agent would let it read the answer instead of reasoning about
the case, so the agents only ever receive the fields below, all of which
are known when the payment fails.
"""

AGENT_FIELDS = [
    "transaction_id",
    "customer_id",
    "amount",
    "transaction_type",
    "payment_method",
    "payment_status",
    "failure_reason",
    "customer_age",
    "customer_tenure_years",
    "previous_successful_payments",
    "previous_failed_payments",
    "customer_lifetime_value",
    "subscription_status",
    "cart_value",
    "time_since_failure_hours",
    "recovery_attempts",
    "contact_allowed",
]


def agent_view(transaction):
    """Only the pre-outcome fields of a transaction."""
    return {k: transaction[k] for k in AGENT_FIELDS if k in transaction}
