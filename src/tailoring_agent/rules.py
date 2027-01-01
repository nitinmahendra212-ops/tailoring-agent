"""Offline rule-based order parsing.

A deliberately small fallback for when the order-parser service is down: keyword garments,
"name number" measurements, a few alteration verbs and common deadline phrases in English and
romanised Hindi/Telugu. It returns the same JSON shape as order-parser-llm's /parse.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

GARMENT_WORDS: dict[str, list[str]] = {
    "saree_fall": ["saree fall", "fall pico", "fall and pico"],
    "blouse": ["blouse", "blous", "choli", "ravika"],
    "kurta": ["kurta", "kurti", "kurtha"],
    "churidar": ["churidar", "chudidar"],
    "salwar": ["salwar"],
    "lehenga": ["lehenga", "lehnga", "langa voni"],
    "anarkali": ["anarkali"],
    "petticoat": ["petticoat", "underskirt", "inskirt"],
    "sherwani": ["sherwani"],
    "shirt": ["shirt", "chokka"],
    "trousers": ["trousers", "trouser", "pants", "pant"],
    "dress": ["dress", "frock", "gown"],
}

MEASUREMENT_WORDS: dict[str, list[str]] = {
    "sleeve_length": ["sleeve length", "sleeve"],
    "sleeve_round": ["sleeve round", "arm round", "biceps"],
    "front_neck": ["front neck", "fn"],
    "back_neck": ["back neck", "bn"],
    "neck_round": ["neck round", "collar", "neck"],
    "bust": ["bust", "chest", "chhati"],
    "waist": ["waist", "kamar", "nadumu"],
    "hip": ["hip", "hips", "seat"],
    "shoulder": ["shoulder", "shldr"],
    "length": ["full length", "length", "lambai", "podavu"],
    "armhole": ["armhole", "arm hole"],
    "inseam": ["inseam"],
    "thigh": ["thigh"],
}

CHANGE_WORDS: dict[str, list[str]] = {
    "take_in": ["take in", "tight"],
    "let_out": ["let out", "loose"],
    "shorten": ["shorten", "shorter", "chhota", "short"],
    "lengthen": ["lengthen", "longer", "lamba"],
    "add_lining": ["lining", "astar"],
    "repair": ["repair", "fix", "theek"],
}

RELATIVE_DAYS: dict[str, int] = {
    "today": 0, "aaj": 0, "ivala": 0, "tomorrow": 1, "tmrw": 1, "kal": 1, "repu": 1,
    "day after tomorrow": 2, "parso": 2, "ellundi": 2,
    "next week": 7, "in a week": 7, "agle hafte": 7, "oka vaaram lo": 7,
}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
# Hindi and Telugu day names, same order as WEEKDAYS.
WEEKDAY_WORDS: list[list[str]] = [
    [day, day[:3], hi, te] for day, hi, te in zip(
        WEEKDAYS,
        ["somvar", "mangalvar", "budhvar", "guruvar", "shukravar", "shanivar", "ravivar"],
        ["somavaram", "mangalavaram", "budhavaram", "guruvaram", "sukravaram", "shanivaram", "aadivaram"],
        strict=True,
    )
]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MONTH_NAMES = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
               "october", "november", "december"]
# Full name, 3-letter form or "sept"; a word boundary after it so "decent" is not December.
_MONTH = r"(" + "|".join([*MONTH_NAMES, "sept", *MONTHS]) + r")\b"

_NUM = r"(\d{1,3}(?:\.\d)?)"


def _alternation(words: list[str]) -> str:
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


def find_garment(text: str) -> str | None:
    for garment, words in GARMENT_WORDS.items():
        if re.search(rf"\b(?:{_alternation(words)})(?:e?s)?\b", text):
            return garment
    return None


def find_measurements(text: str) -> tuple[list[dict[str, Any]], str]:
    unit = "cm" if re.search(r"\d\s*cms?\b", text) else "in"
    found: dict[str, float] = {}
    taken: list[tuple[int, int]] = []
    for name, words in MEASUREMENT_WORDS.items():
        pattern = rf"\b(?:{_alternation(words)})\b\s*[:=\-]?\s*{_NUM}"
        for m in re.finditer(pattern, text):
            if name in found or any(s <= m.start() < e for s, e in taken):
                continue
            found[name] = float(m.group(1))
            taken.append(m.span())
    return [{"name": n, "value": v, "unit": unit} for n, v in found.items()], unit


def find_changes(text: str) -> list[dict[str, Any]]:
    changes = []
    for action, words in CHANGE_WORDS.items():
        if re.search(rf"\b(?:{_alternation(words)})\b", text):
            changes.append({"action": action})
    return changes


def find_deadline(text: str, today: date) -> date | None:
    text = text.lower()
    for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)?\s*(?:of\s+)?" + _MONTH, text):
        if d := _next_date(today, int(m.group(1)), _month_number(m.group(2))):
            return d
    for m in re.finditer(r"\b" + _MONTH + r"\s*(\d{1,2})(?:st|nd|rd|th)?\b(?![/.:]?\d)", text):
        if d := _next_date(today, int(m.group(2)), _month_number(m.group(1))):
            return d
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})\b", text):
        if d := _next_date(today, int(m.group(1)), int(m.group(2))):
            return d
    for phrase in sorted(RELATIVE_DAYS, key=len, reverse=True):
        if re.search(rf"\b{phrase}\b", text):
            return today + timedelta(days=RELATIVE_DAYS[phrase])
    for i, words in enumerate(WEEKDAY_WORDS):
        if re.search(rf"\b(?:{_alternation(words)})\b", text):
            return today + timedelta(days=(i - today.weekday() - 1) % 7 + 1)
    return None


def _month_number(word: str) -> int:
    return MONTHS.index(word[:3]) + 1


def _next_date(today: date, day: int, month: int) -> date | None:
    # Look up to four years ahead so 29 Feb rolls to the next leap year.
    for year in range(today.year, today.year + 5):
        try:
            d = date(year, month, day)
        except ValueError:
            continue
        if d >= today:
            return d
    return None


def parse_message(message: str, today: date | None = None) -> dict[str, Any]:
    """Message -> order dict in the order-parser-llm schema (garment may be "other")."""
    text = message.lower()
    today = today or date.today()
    measurements, _ = find_measurements(text)
    order: dict[str, Any] = {"garment": find_garment(text) or "other", "measurements": measurements,
                             "changes": find_changes(text)}
    qty = re.search(r"\b(\d{1,2})\s*(?:pcs|pieces|x)?\s*(?:" + _alternation(sum(GARMENT_WORDS.values(), [])) + r")s?\b", text)
    if qty and 1 < int(qty.group(1)) <= 10:  # larger numbers are measurements
        order["quantity"] = int(qty.group(1))
    deadline = find_deadline(text, today)
    if deadline:
        order["deadline"] = deadline.isoformat()
    url = re.search(r"https?://\S+", message)
    if url:
        order["reference"] = {"kind": "link", "detail": url.group(0)}
    elif re.search(r"\b(?:same as last|last time|previous order|pichli baar)\b", text):
        order["reference"] = {"kind": "previous_order"}
    return order
