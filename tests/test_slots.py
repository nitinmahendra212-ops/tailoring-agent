from datetime import date

import pytest

from tailoring_agent import rules, slots
from tailoring_agent.rules import find_garment
from tailoring_agent.slots import CORE_FIELD, fill, missing_core, next_question
from tailoring_agent.state import OrderDraft

WED = date(2026, 12, 23)
AREAS = ["madhapur", "kondapur", "banjara hills"]


def test_questions_follow_required_order() -> None:
    draft = OrderDraft()
    assert next_question(draft).field == "garment"
    draft = draft.merge({"garment": "blouse"})
    q = next_question(draft)
    assert q.field == "measurements" and "bust" in q.text and "blouse" in q.text
    draft = draft.merge({"measurements": {"bust": 34, "waist": 30, "shoulder": 14, "length": 15}})
    assert next_question(draft).field == "deadline"
    draft = draft.merge({"deadline": date(2026, 12, 30)})
    assert next_question(draft).field == "location"
    assert next_question(draft.merge({"location": "madhapur"})) is None


def test_retry_rephrases() -> None:
    first = next_question(OrderDraft())
    second = next_question(OrderDraft(), asked={"garment": 1})
    assert first.field == second.field == "garment" and first.text != second.text


def test_core_measurements_asked_once() -> None:
    draft = OrderDraft(garment="kurta", measurements={"bust": 36}, deadline=date(2026, 12, 30), location="madhapur")
    assert missing_core(draft) == ["waist", "hip", "shoulder", "length"]
    q = next_question(draft)
    assert q.field == CORE_FIELD and "waist" in q.text
    assert next_question(draft, asked={CORE_FIELD: 1}) is None


def test_alteration_skips_core_measurements() -> None:
    draft = OrderDraft(garment="blouse", changes=[{"action": "shorten", "part": "sleeve"}],
                       deadline=date(2026, 12, 30), location="madhapur")
    assert next_question(draft) is None


def test_fill_garment() -> None:
    res = fill(OrderDraft(), "garment", "2 blouses", WED)
    assert res.answered and res.draft.garment == "blouse" and res.draft.quantity == 2
    assert not fill(OrderDraft(), "garment", "not sure yet", WED).answered


def test_fill_measurements_numbers() -> None:
    res = fill(OrderDraft(garment="blouse"), "measurements", "bust 34, waist 30, length 15", WED)
    assert res.answered and res.draft.measurements == {"bust": 34.0, "waist": 30.0, "length": 15.0}


@pytest.mark.parametrize("answer, source", [("same as last time", "previous_order"),
                                            ("pichli baar wala naap", "previous_order"),
                                            ("I'll visit the shop", "visit"),
                                            ("please take measurements when I come", "visit")])
def test_fill_measurement_source(answer, source) -> None:
    res = fill(OrderDraft(garment="kurta"), "measurements", answer, WED)
    assert res.answered and res.draft.measurement_source == source


def test_fill_deadline() -> None:
    assert fill(OrderDraft(garment="kurta"), "deadline", "friday", WED).draft.deadline == date(2026, 12, 25)
    assert fill(OrderDraft(garment="kurta"), "deadline", "28 dec", WED).draft.deadline == date(2026, 12, 28)
    no_rush = fill(OrderDraft(garment="kurta"), "deadline", "no rush", WED)
    assert no_rush.answered and no_rush.draft.deadline == date(2027, 1, 6)
    assert not fill(OrderDraft(garment="kurta"), "deadline", "hmm", WED).answered


def test_fill_location_with_known_areas() -> None:
    res = fill(OrderDraft(), "location", "I stay near Banjara Hills road 12", WED, areas=AREAS)
    assert res.answered and res.draft.location == "banjara hills"
    assert not fill(OrderDraft(), "location", "somewhere far", WED, areas=AREAS).answered
    assert fill(OrderDraft(), "location", "Pune", WED).draft.location == "Pune"


def test_answer_can_fill_other_fields() -> None:
    res = fill(OrderDraft(garment="blouse"), "measurements", "bust 34 waist 30, need it by tomorrow", WED)
    assert res.draft.deadline == date(2026, 12, 24)


def test_plural_garment_rule() -> None:
    assert find_garment("3 kurtis") == "kurta"
    assert find_garment("two dresses") == "dress"


def test_measurement_source_phrases() -> None:
    assert slots.measurement_source("Same as last time please") == "previous_order"
    assert slots.measurement_source("naap lena shop pe") == "visit"
    assert slots.measurement_source("bust 34") is None


def test_hindi_and_telugu_weekdays() -> None:
    wed = date(2026, 12, 23)
    assert rules.find_deadline("agle somvar tak", wed) == date(2026, 12, 28)
    assert rules.find_deadline("sukravaram lopala", wed) == date(2026, 12, 25)
    assert rules.find_deadline("agle hafte", wed) == date(2026, 12, 30)
