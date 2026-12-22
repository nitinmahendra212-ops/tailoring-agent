from datetime import date

import pytest
from pydantic import ValidationError

from tailoring_agent.state import GARMENTS, OrderDraft, initial_state


def test_empty_draft_asks_for_garment_first() -> None:
    assert OrderDraft().missing_fields() == ["garment", "deadline", "location"]


def test_new_stitch_needs_measurements() -> None:
    draft = OrderDraft(garment="blouse", deadline=date(2026, 12, 30), location="Hyderabad")
    assert draft.missing_fields() == ["measurements"]
    assert not draft.is_complete()


@pytest.mark.parametrize(
    "extra",
    [
        {"measurements": {"bust": 34.0}},
        {"measurement_source": "previous_order"},
        {"measurement_source": "visit"},
        {"changes": [{"action": "shorten", "part": "sleeve", "amount": 1, "unit": "in"}]},
    ],
)
def test_measurements_satisfied(extra) -> None:
    draft = OrderDraft(garment="blouse", deadline=date(2026, 12, 30), location="Hyderabad", **extra)
    assert draft.is_complete()


def test_saree_fall_needs_no_measurements() -> None:
    draft = OrderDraft(garment="saree_fall", deadline=date(2026, 12, 30), location="Pune")
    assert draft.is_complete()


def test_merge_keeps_known_values() -> None:
    draft = OrderDraft(garment="kurta", measurements={"bust": 36.0}, location="Delhi")
    merged = draft.merge({"measurements": {"waist": 30.0}, "garment": None, "deadline": date(2027, 1, 5)})
    assert merged.garment == "kurta"
    assert merged.measurements == {"bust": 36.0, "waist": 30.0}
    assert merged.deadline == date(2027, 1, 5)
    assert merged.location == "Delhi"
    assert draft.deadline is None  # original untouched


def test_merge_from_draft_ignores_defaults() -> None:
    draft = OrderDraft(garment="kurta", quantity=3)
    merged = draft.merge(OrderDraft(location="Chennai"))
    assert merged.quantity == 3 and merged.location == "Chennai"


def test_merge_dedups_changes() -> None:
    change = {"action": "add_lining", "part": "whole", "amount": None, "unit": None}
    draft = OrderDraft(garment="blouse", changes=[change])
    merged = draft.merge({"changes": [change, {"action": "shorten", "part": "sleeve", "amount": 1.0, "unit": "in"}]})
    assert [c.action for c in merged.changes] == ["add_lining", "shorten"]


def test_validation() -> None:
    with pytest.raises(ValidationError):
        OrderDraft(garment="spacesuit")
    draft = OrderDraft()
    with pytest.raises(ValidationError):
        draft.quantity = 0


def test_initial_state() -> None:
    state = initial_state("t1")
    assert state["approval"] == "not_requested"
    assert state["draft"] == OrderDraft()
    assert "blouse" in GARMENTS
