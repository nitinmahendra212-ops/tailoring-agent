from datetime import date, timedelta

import pytest

from tailoring_agent.tools import ToolRegistry
from tailoring_agent.tools.pricing import STITCH_RATES, PriceEstimator, PriceInput, estimate

TODAY = date(2026, 12, 22)


def quote(**kwargs):
    return estimate(PriceInput(today=TODAY, **kwargs))


def test_standard_blouse() -> None:
    q = quote(garment="blouse")
    assert (q.price_min_inr, q.price_max_inr) == (600, 1200)
    assert q.days_needed == 5 and q.ready_by == TODAY + timedelta(days=5)
    assert q.feasible and q.rush_fee_pct == 0


def test_lining_and_quantity() -> None:
    q = quote(garment="blouse", lining=True, quantity=2)
    assert (q.price_min_inr, q.price_max_inr) == (1600, 3200)
    assert q.days_needed == 7
    assert [i.label for i in q.breakdown] == ["stitch blouse x2", "lining"]


def test_lining_not_double_counted() -> None:
    q = quote(garment="kurta", lining=True, changes=["add_lining"])
    assert len(q.breakdown) == 2


@pytest.mark.parametrize("load, days", [(0.0, 4), (0.5, 5), (1.0, 7)])
def test_load_changes_turnaround(load, days) -> None:
    assert quote(garment="blouse", boutique_load=load).days_needed == days


@pytest.mark.parametrize("days_left, fee", [(4, 25), (3, 50)])
def test_rush_tiers(days_left, fee) -> None:
    deadline = TODAY + timedelta(days=days_left)
    q = quote(garment="blouse", deadline=deadline)
    assert q.feasible and q.rush_fee_pct == fee and q.ready_by == deadline
    assert q.price_min_inr == 600 + 600 * fee // 100
    assert q.breakdown[-1].label == f"rush {fee}%"


def test_too_tight_deadline_suggests_earliest() -> None:
    q = quote(garment="blouse", deadline=TODAY + timedelta(days=1))
    assert not q.feasible
    assert "2026-12-25" in q.note


def test_past_deadline() -> None:
    q = quote(garment="kurta", deadline=TODAY - timedelta(days=1))
    assert not q.feasible and "past" in q.note


def test_alteration_only() -> None:
    q = quote(garment="blouse", stitch=False, changes=["shorten", "take_in"])
    assert (q.price_min_inr, q.price_max_inr) == (250, 550)
    assert q.days_needed == 3


def test_alteration_without_changes_and_unknown_action() -> None:
    assert quote(garment="kurta", stitch=False).breakdown[0].label == "alteration"
    q = quote(garment="kurta", stitch=False, changes=["embroidery"])
    assert (q.price_min_inr, q.price_max_inr) == (150, 400)


def test_same_day_alteration_infeasible() -> None:
    assert not quote(garment="kurta", stitch=False, changes=["repair"], deadline=TODAY).feasible


def test_every_garment_has_rates() -> None:
    from tailoring_agent.state import GARMENTS

    assert set(GARMENTS) == set(STITCH_RATES)


def test_through_registry() -> None:
    reg = ToolRegistry([PriceEstimator()])
    result = reg.call("estimate_price", {"garment": "lehenga", "deadline": "2027-01-30", "today": "2026-12-22"})
    assert result.ok
    assert result.output["ready_by"] == "2027-01-05"
    assert reg.call("estimate_price", {"garment": "lehenga", "boutique_load": 2}).ok is False
