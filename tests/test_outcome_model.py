import pytest

from simulation.outcome_model import (
    MAX_SUCCESS_PROBABILITY,
    expected_revenue,
    success_probability,
)


def test_do_not_contact_never_recovers():
    assert success_probability("DO_NOT_CONTACT", 0.9, "network_error") == 0.0


def test_unrecoverable_transaction_stays_unrecoverable():
    assert success_probability("ALTERNATIVE_PAYMENT", 0.0, "bank_declined") == 0.0


def test_suited_action_gets_its_bonus():
    plain = success_probability("RETRY", 0.5, "bank_declined")
    suited = success_probability("RETRY", 0.5, "network_error")
    assert suited == pytest.approx(plain + 0.10)


def test_bonus_can_be_switched_off():
    assert success_probability("RETRY", 0.5, "network_error", use_bonuses=False) == pytest.approx(0.45)


def test_probability_is_capped():
    assert success_probability("DISCOUNT", 0.95, "network_error") == MAX_SUCCESS_PROBABILITY


def test_discount_costs_five_percent():
    p = success_probability("DISCOUNT", 0.5, "insufficient_funds")
    assert expected_revenue("DISCOUNT", 0.5, "insufficient_funds", 1000) == pytest.approx(p * 950)
