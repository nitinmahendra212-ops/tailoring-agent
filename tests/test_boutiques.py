from datetime import date

import pytest

from tailoring_agent.tools import ToolRegistry
from tailoring_agent.tools.boutiques import (
    BoutiqueMatcher,
    MatchInput,
    catalogue_from_dicts,
    haversine_km,
    load_catalogue,
    match,
)

TODAY = date(2026, 12, 23)
AREAS = {"centre": (17.40, 78.45), "north": (17.49, 78.45), "far": (17.90, 78.45)}


def _b(id, area, specs=("blouse",), cap=10, open_=2, rating=4.5):
    lat, lon = AREAS[area]
    return {"id": id, "name": id.upper(), "area": area, "lat": lat, "lon": lon, "specialities": list(specs),
            "capacity_per_week": cap, "open_orders": open_, "rating": rating}


@pytest.fixture
def catalogue():
    return catalogue_from_dicts(AREAS, [
        _b("near", "centre"),
        _b("north", "north", rating=4.9),
        _b("busy", "centre", open_=9),
        _b("full", "centre", open_=10),
        _b("gents", "centre", specs=("shirt",)),
        _b("farther", "far"),
        _b("low", "centre", rating=3.2),
    ])


def test_haversine_known_distance() -> None:
    assert haversine_km((17.40, 78.45), (17.49, 78.45)) == pytest.approx(10.0, abs=0.1)
    assert haversine_km((17.4, 78.4), (17.4, 78.4)) == 0.0


def test_filters_and_ranking(catalogue) -> None:
    out = match(MatchInput(garment="blouse", location="Centre", top_k=10, today=TODAY), catalogue)
    ids = [m.id for m in out.matches]
    assert ids[0] == "near"
    assert set(ids) == {"near", "north", "busy", "low"}
    assert out.rejected == {"speciality": 1, "capacity": 1, "distance": 1, "rating": 0}
    assert out.considered == 7


def test_rush_deadline_skips_busy_boutiques(catalogue) -> None:
    out = match(MatchInput(garment="blouse", location="centre", deadline=date(2026, 12, 26), today=TODAY,
                           top_k=10), catalogue)
    assert "busy" not in [m.id for m in out.matches]
    assert out.rejected["capacity"] == 2


def test_min_rating_and_top_k(catalogue) -> None:
    out = match(MatchInput(garment="blouse", location="centre", min_rating=4.0, top_k=1, today=TODAY), catalogue)
    assert len(out.matches) == 1 and out.rejected["rating"] == 1


def test_location_matched_inside_text(catalogue) -> None:
    out = match(MatchInput(garment="blouse", location="I stay near North gate", today=TODAY), catalogue)
    assert out.matches[0].id == "north"


def test_unknown_location_fails_cleanly(catalogue) -> None:
    result = ToolRegistry([BoutiqueMatcher(catalogue)]).call("match_boutique", {"garment": "blouse", "location": "Mars"})
    assert not result.ok and "unknown location" in result.error


def test_default_catalogue_loads_and_matches() -> None:
    cat = load_catalogue()
    assert len(cat.boutiques) >= 10
    assert all(b.area in cat.areas for b in cat.boutiques)
    out = ToolRegistry([BoutiqueMatcher()]).call("match_boutique", {"garment": "lehenga", "location": "Jubilee Hills"})
    assert out.ok and out.output["matches"]
