"""
Outcome model shared by every strategy in the simulation.

Each failed transaction has a ground-truth recovery chance,
`true_recovery_probability`, written by data/generate_dataset.py. A recovery
action scales that chance up or down. The same function scores every
strategy (RecoverX, naive retry, no recovery), so the only difference
between strategies is which action they choose.

The action effects below are ASSUMPTIONS, not measurements: there is no
real data on how well each action works. They encode common-sense payment
behaviour (an alternative payment method helps a bank decline more than a
retry does). simulation/baseline_comparison.py also reports the uplift with
the failure-specific bonuses switched off, to show how much of the result
depends on these assumptions.
"""

# action -> multiplier on the true recovery chance
ACTION_MULTIPLIER = {
    "RETRY": 0.90,
    "ALTERNATIVE_PAYMENT": 0.95,
    "REMINDER": 0.85,
    "DISCOUNT": 1.05,
    "ESCALATE": 0.60,       # human follow-up: slower, recovers less
    "DO_NOT_CONTACT": 0.0,
}

# (action, failure reasons it is suited to) -> added recovery chance
ACTION_BONUS = {
    "RETRY": ({"network_error"}, 0.10),
    "ALTERNATIVE_PAYMENT": (
        {"bank_declined", "authentication_failed", "limit_exceeded", "card_expired"},
        0.10,
    ),
    "REMINDER": ({"checkout_abandoned"}, 0.10),
}

MAX_SUCCESS_PROBABILITY = 0.95

# Share of the amount actually collected: a discount gives 5% away.
REVENUE_FACTOR = {"DISCOUNT": 0.95}


def revenue_factor(action):
    return REVENUE_FACTOR.get(action, 1.0)


def expected_revenue(action, probability, failure_reason, amount, use_bonuses=True):
    """Expected amount collected by `action`."""
    return (
        success_probability(action, probability, failure_reason, use_bonuses)
        * revenue_factor(action)
        * amount
    )


def success_probability(action, true_probability, failure_reason, use_bonuses=True):
    """Chance that `action` recovers a transaction whose ground-truth
    recovery chance is `true_probability`."""
    if true_probability <= 0:
        return 0.0

    probability = true_probability * ACTION_MULTIPLIER.get(action, 0.0)

    if use_bonuses and action in ACTION_BONUS:
        suited_reasons, bonus = ACTION_BONUS[action]
        if failure_reason in suited_reasons:
            probability += bonus

    return float(min(max(probability, 0.0), MAX_SUCCESS_PROBABILITY))
