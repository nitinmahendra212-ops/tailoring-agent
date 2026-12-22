"""Rule-based price range and ready-by date.

Rates are indicative mid-market boutique prices in INR. They live in plain dicts so a boutique can
override them from config without touching the logic.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import ClassVar

from pydantic import BaseModel, Field

from tailoring_agent.state import Garment
from tailoring_agent.tools.base import Tool

# garment -> (min INR, max INR, standard working days) for stitching from scratch
STITCH_RATES: dict[str, tuple[int, int, int]] = {
    "blouse": (600, 1200, 5),
    "kurta": (700, 1400, 5),
    "salwar": (500, 900, 4),
    "churidar": (500, 900, 4),
    "lehenga": (3000, 8000, 14),
    "anarkali": (1500, 3500, 8),
    "saree_fall": (150, 300, 2),
    "petticoat": (300, 500, 3),
    "shirt": (700, 1200, 5),
    "trousers": (700, 1200, 5),
    "sherwani": (4000, 9000, 14),
    "dress": (1200, 2500, 7),
    "other": (800, 2000, 7),
}

# alteration action -> (min INR, max INR)
ALTERATION_RATES: dict[str, tuple[int, int]] = {
    "take_in": (150, 300),
    "let_out": (150, 300),
    "shorten": (100, 250),
    "lengthen": (150, 300),
    "add_lining": (200, 400),
    "change_neck": (300, 600),
    "add_sleeves": (250, 500),
    "remove_sleeves": (150, 250),
    "add_pads": (150, 250),
    "repair": (100, 300),
}
DEFAULT_ALTERATION_RATE = (150, 400)
LINING_RATE = (200, 400)
ALTERATION_BASE_DAYS = 2

# Rush fee tiers: (max fraction of standard time cut, fee as fraction of price)
RUSH_TIERS: tuple[tuple[float, float], ...] = ((0.3, 0.25), (0.5, 0.5))


class PriceInput(BaseModel):
    garment: Garment
    quantity: int = Field(default=1, ge=1, le=50)
    stitch: bool = Field(default=True, description="True for stitching from scratch, False for alteration only")
    changes: list[str] = Field(default_factory=list, description="Alteration actions, e.g. shorten, take_in")
    lining: bool = False
    deadline: date | None = None
    boutique_load: float = Field(default=0.5, ge=0.0, le=1.0, description="Share of boutique capacity in use")
    today: date | None = Field(default=None, description="Override for the current date (testing, backfills)")


class LineItem(BaseModel):
    label: str
    min_inr: int
    max_inr: int


class Quote(BaseModel):
    price_min_inr: int
    price_max_inr: int
    breakdown: list[LineItem]
    days_needed: int
    ready_by: date
    rush_fee_pct: int
    feasible: bool
    note: str | None = None


def _working_days(args: PriceInput) -> int:
    if args.stitch:
        base = STITCH_RATES[args.garment][2]
    else:
        base = ALTERATION_BASE_DAYS + math.ceil(max(0, len(args.changes) - 1) * 0.5)
    base += (args.quantity - 1) * math.ceil(base / 3)
    # Load of 0.5 is the normal queue; an empty shop is faster, a full one slower.
    return max(1, math.ceil(base * (0.75 + 0.5 * args.boutique_load)))


def _line_items(args: PriceInput) -> list[LineItem]:
    items: list[LineItem] = []
    q = args.quantity
    if args.stitch:
        lo, hi, _ = STITCH_RATES[args.garment]
        items.append(LineItem(label=f"stitch {args.garment} x{q}", min_inr=lo * q, max_inr=hi * q))
        if args.lining:
            items.append(LineItem(label="lining", min_inr=LINING_RATE[0] * q, max_inr=LINING_RATE[1] * q))
    for change in args.changes:
        if args.stitch and change == "add_lining" and args.lining:
            continue
        lo, hi = ALTERATION_RATES.get(change, DEFAULT_ALTERATION_RATE)
        items.append(LineItem(label=change.replace("_", " "), min_inr=lo * q, max_inr=hi * q))
    if not items:
        lo, hi = DEFAULT_ALTERATION_RATE
        items.append(LineItem(label="alteration", min_inr=lo * q, max_inr=hi * q))
    return items


def estimate(args: PriceInput) -> Quote:
    today = args.today or date.today()
    items = _line_items(args)
    lo = sum(i.min_inr for i in items)
    hi = sum(i.max_inr for i in items)
    days = _working_days(args)
    standard_ready = today + timedelta(days=days)

    if args.deadline is None or args.deadline >= standard_ready:
        return Quote(price_min_inr=lo, price_max_inr=hi, breakdown=items, days_needed=days,
                     ready_by=standard_ready, rush_fee_pct=0, feasible=True)

    available = (args.deadline - today).days
    if available < 0:
        return Quote(price_min_inr=lo, price_max_inr=hi, breakdown=items, days_needed=days,
                     ready_by=standard_ready, rush_fee_pct=0, feasible=False,
                     note="deadline is in the past")

    cut = 1 - available / days
    for max_cut, fee in RUSH_TIERS:
        if cut <= max_cut and available >= 1:
            items = [*items, LineItem(label=f"rush {int(fee * 100)}%", min_inr=round(lo * fee), max_inr=round(hi * fee))]
            return Quote(price_min_inr=lo + round(lo * fee), price_max_inr=hi + round(hi * fee), breakdown=items,
                         days_needed=available, ready_by=args.deadline, rush_fee_pct=int(fee * 100), feasible=True,
                         note=f"rush order: {days} working days compressed to {available}")

    max_cut, fee = RUSH_TIERS[-1]
    earliest_days = max(1, math.ceil(days * (1 - max_cut)))
    return Quote(price_min_inr=lo, price_max_inr=hi, breakdown=items, days_needed=days, ready_by=standard_ready,
                 rush_fee_pct=0, feasible=False,
                 note=(f"cannot be ready by {args.deadline.isoformat()}; earliest with a {int(fee * 100)}% rush fee is "
                       f"{(today + timedelta(days=earliest_days)).isoformat()}"))


class PriceEstimator(Tool[PriceInput, Quote]):
    name: ClassVar[str] = "estimate_price"
    description: ClassVar[str] = (
        "Estimate a price range in INR and a ready-by date for a stitching or alteration order, "
        "including a rush fee when the customer's deadline is tighter than the normal turnaround."
    )
    input_model: ClassVar[type[BaseModel]] = PriceInput
    output_model: ClassVar[type[BaseModel]] = Quote

    def run(self, args: PriceInput) -> Quote:
        return estimate(args)
