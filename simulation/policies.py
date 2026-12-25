"""
Recovery strategies compared in the simulation.

A policy maps one transaction (and, for RecoverX, the ML model's predicted
recovery probability) to an action. Policies never see the outcome columns
or the ground-truth recovery chance.
"""
from simulation.outcome_model import expected_revenue

AUTO_RECOVERY_AMOUNT_LIMIT = 50000   # above this, a human decides
DISCOUNT_AMOUNT_LIMIT = 20000        # no automatic discounts above this
MAX_RECOVERY_ATTEMPTS = 3


def guardrail_action(recovery_attempts, amount, contact_allowed):
    """The action forced by a business rule, or None if no rule applies.

    These are the hard rules of agents/guardrails.py (contact permission,
    attempt limit, amount limit; the discount limit is applied in
    recoverx_policy). guardrails.py also escalates every decision whose ML
    probability is below 30%. That rule is left out here on purpose: it is a
    policy choice, not a safety rule, and in the simulation it costs revenue
    (see rules_policy_v1 and results/agent_eval.json)."""
    if not contact_allowed:
        return "DO_NOT_CONTACT"
    if recovery_attempts >= MAX_RECOVERY_ATTEMPTS:
        return "ESCALATE"
    if amount > AUTO_RECOVERY_AMOUNT_LIMIT:
        return "ESCALATE"
    return None


def recoverx_policy(probability, failure_reason, recovery_attempts, amount, contact_allowed):
    """RecoverX: apply the guardrails, then choose the allowed action with
    the highest expected recovered revenue, using the ML model's predicted
    recovery probability (never the ground truth).

    Note: with the assumed action effects in outcome_model.py, the failure
    reason and the discount limit decide most actions. The probability
    changes the choice in two cases, both only where a discount is allowed:
      - checkout_abandoned: REMINDER up to about 0.68, then DISCOUNT, whose
        higher multiplier outgrows the reminder's fixed +0.10 bonus;
      - predictions around 0.95 and above, where the cap on success chance
        makes a discount not worth the 5% it gives away.
    """
    forced = guardrail_action(recovery_attempts, amount, contact_allowed)
    if forced:
        return forced

    candidates = ["RETRY", "ALTERNATIVE_PAYMENT", "REMINDER", "ESCALATE"]
    if amount <= DISCOUNT_AMOUNT_LIMIT:
        candidates.append("DISCOUNT")

    return max(
        candidates,
        key=lambda action: expected_revenue(action, probability, failure_reason, amount),
    )


def rules_policy_v1(probability, failure_reason, recovery_attempts, amount, contact_allowed):
    """The original hand-written RecoverX rules, kept for comparison.
    They escalate every transaction below a 30% predicted probability,
    which sends ~39% of failures to human review."""
    forced = guardrail_action(recovery_attempts, amount, contact_allowed)
    if forced:
        return forced

    if probability < 0.30:
        return "ESCALATE"

    if failure_reason == "network_error":
        return "RETRY" if probability >= 0.60 else "ALTERNATIVE_PAYMENT"

    if failure_reason == "bank_declined":
        return "ALTERNATIVE_PAYMENT" if probability >= 0.60 else "RETRY"

    if failure_reason in ("authentication_failed", "limit_exceeded", "card_expired"):
        return "ALTERNATIVE_PAYMENT"

    if failure_reason in ("checkout_abandoned", "insufficient_funds"):
        return "REMINDER" if probability >= 0.60 else "ESCALATE"

    return "ESCALATE"


def naive_policy(contact_allowed):
    """Retry every failed payment the customer allows contact for."""
    return "RETRY" if contact_allowed else "DO_NOT_CONTACT"
