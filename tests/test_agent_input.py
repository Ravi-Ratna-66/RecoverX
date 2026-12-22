"""The LLM agents must never see outcome columns."""
from agents.agent_input import AGENT_FIELDS, agent_view

OUTCOME_COLUMNS = [
    "recovered",
    "recovered_revenue",
    "true_recovery_probability",
    "simulated_recovered",
    "simulated_recovered_revenue",
    "recommended_action",
    "action_success_probability",
    "outcome_draw",
    "naive_recovered",
]


def test_agent_view_drops_outcome_columns():
    row = {field: 1 for field in AGENT_FIELDS}
    row.update({column: 1 for column in OUTCOME_COLUMNS})

    view = agent_view(row)

    assert set(view) == set(AGENT_FIELDS)
    assert not set(view) & set(OUTCOME_COLUMNS)


def test_agent_view_tolerates_missing_fields():
    assert agent_view({"amount": 500, "recovered": 1}) == {"amount": 500}
