"""Slot filling: which detail to ask for next, and reading the customer's answer.

The agent asks one focused question at a time, in the order of ``REQUIRED_FIELDS``. After the
required fields, it asks once for any core measurements still missing for the garment. Answers
are read with the rule parser, so an answer that also mentions other details fills those too.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from tailoring_agent import rules
from tailoring_agent.state import OrderDraft
from tailoring_agent.tools.order_parser import order_to_draft

# Measurements a boutique needs before cutting cloth for a new garment.
CORE_MEASUREMENTS: dict[str, tuple[str, ...]] = {
    "blouse": ("bust", "waist", "shoulder", "length"),
    "kurta": ("bust", "waist", "hip", "shoulder", "length"),
    "anarkali": ("bust", "waist", "shoulder", "length"),
    "dress": ("bust", "waist", "length"),
    "salwar": ("waist", "hip", "length"),
    "churidar": ("waist", "hip", "length"),
    "trousers": ("waist", "hip", "length"),
    "petticoat": ("waist", "length"),
    "lehenga": ("waist", "hip", "length"),
    "shirt": ("bust", "shoulder", "length", "sleeve_length"),
    "sherwani": ("bust", "shoulder", "length", "sleeve_length"),
}
CORE_FIELD = "core_measurements"
NO_RUSH_DAYS = 14

_GARMENT_HINT = "blouse, kurta, salwar, lehenga, saree fall, shirt, trousers"
_PREVIOUS = re.compile(r"\b(?:same as (?:last|before|previous)|last time|previous order|pichli baar|pehle wala|"
                       r"mundu order|old measurements?)\b")
_VISIT = re.compile(r"\b(?:visit|come (?:to|by) the shop|come to shop|shop (?:aa|aaungi|aaunga|ki vasta|ki vastha)|"
                    r"measure me|take measurements?|naap lena|kolatha)\b")
_NO_RUSH = re.compile(r"\b(?:no rush|any ?time|not urgent|no hurry|koi jaldi nahi|tondara ledu)\b")


def measurement_source(text: str) -> str | None:
    """"previous_order" or "visit" when the customer says how measurements will be given."""
    lowered = text.lower()
    if _PREVIOUS.search(lowered):
        return "previous_order"
    if _VISIT.search(lowered):
        return "visit"
    return None


@dataclass(frozen=True)
class Question:
    field: str
    text: str


def _label(name: str) -> str:
    return name.replace("_", " ")


def missing_core(draft: OrderDraft) -> list[str]:
    """Core measurements not given yet, when the customer gave some but not all."""
    if not draft.measurements or draft.garment is None or draft.is_alteration:
        return []
    return [m for m in CORE_MEASUREMENTS.get(draft.garment, ()) if m not in draft.measurements]


def question_for(field: str, draft: OrderDraft, attempt: int = 0) -> Question:
    garment = _label(draft.garment) if draft.garment else "garment"
    if field == "garment":
        text = "What would you like stitched or altered?"
        if attempt:
            text = f"Sorry, I didn't catch the garment. Is it one of: {_GARMENT_HINT}?"
    elif field == "measurements":
        names = ", ".join(_label(m) for m in CORE_MEASUREMENTS.get(draft.garment or "", ("bust", "waist", "length")))
        text = (f"Please share the {garment} measurements ({names}), or say 'same as last time' "
                "or 'I'll visit the shop' to be measured.")
        if attempt:
            text += " For example: bust 34, waist 30, length 15."
    elif field == "deadline":
        text = f"By when do you need the {garment}?"
        if attempt:
            text += " A date like 28 Dec or a day like Friday works."
    elif field == "location":
        text = "Which area are you in? I'll find a boutique near you."
    elif field == CORE_FIELD:
        names = ", ".join(_label(m) for m in missing_core(draft))
        text = f"Could you also share {names}? Or say 'skip' and the boutique will check at fitting."
    else:
        raise ValueError(f"no question for field {field!r}")
    return Question(field, text)


def next_question(draft: OrderDraft, asked: Mapping[str, int] | None = None) -> Question | None:
    """The single next question, or None when the draft is ready to quote.

    ``asked`` counts how often each field was already asked, used to rephrase on a retry and to ask
    for core measurements only once.
    """
    asked = asked or {}
    missing = draft.missing_fields()
    if missing:
        return question_for(missing[0], draft, attempt=asked.get(missing[0], 0))
    if missing_core(draft) and not asked.get(CORE_FIELD):
        return question_for(CORE_FIELD, draft)
    return None


def match_area(text: str, areas: Iterable[str]) -> str | None:
    lowered = text.lower()
    for area in sorted(areas, key=len, reverse=True):
        if area.lower() in lowered:
            return area
    return None


@dataclass
class SlotUpdate:
    draft: OrderDraft
    answered: bool
    update: dict[str, Any]


def fill(draft: OrderDraft, field: str | None, answer: str, today: date,
         areas: Iterable[str] | None = None) -> SlotUpdate:
    """Merge what ``answer`` says into the draft; ``answered`` tells if ``field`` is now known."""
    text = answer.lower()
    update = order_to_draft(rules.parse_message(answer, today))

    if field == "measurements" and "measurements" not in update:
        source = measurement_source(text)
        if source:
            update["measurement_source"] = source
    elif field == "deadline" and "deadline" not in update and _NO_RUSH.search(text):
        update["deadline"] = (today + timedelta(days=NO_RUSH_DAYS)).isoformat()
        update["notes"] = "no rush"
    elif field == "location":
        known = list(areas) if areas is not None else None
        area = match_area(answer, known) if known is not None else None
        if area:
            update["location"] = area
        elif known is None and 2 <= len(answer.strip()) <= 60:
            update["location"] = answer.strip()

    new = draft.merge(update)
    if field is None:
        answered = True
    elif field == CORE_FIELD:
        answered = True  # asked once; "skip" or partial answers are fine
    elif field == "measurements":
        answered = new.has_measurements()
    else:
        answered = getattr(new, field) is not None
    return SlotUpdate(new, answered, update)
