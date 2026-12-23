"""Boutique matching over a small JSON catalogue.

Hard filters: the boutique stitches the garment, has free capacity and is within range. The
remaining boutiques are ranked by a weighted mix of rating, distance and free capacity.
"""

from __future__ import annotations

import json
import math
from datetime import date
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from tailoring_agent.state import Garment
from tailoring_agent.tools.base import Tool, ToolError

WEIGHTS = {"rating": 0.45, "distance": 0.35, "capacity": 0.2}
# Load above which a boutique is not offered for a deadline within a week.
RUSH_MAX_LOAD = 0.7


class Boutique(BaseModel):
    id: str
    name: str
    area: str
    lat: float
    lon: float
    specialities: list[str]
    capacity_per_week: int = Field(gt=0)
    open_orders: int = Field(ge=0)
    rating: float = Field(ge=0, le=5)

    @property
    def load(self) -> float:
        return self.open_orders / self.capacity_per_week


class Catalogue(BaseModel):
    areas: dict[str, tuple[float, float]]
    boutiques: list[Boutique]

    def locate(self, location: str) -> tuple[float, float] | None:
        """Coordinates for an area name, matched loosely ("near Madhapur" -> madhapur)."""
        text = location.lower()
        for area in sorted(self.areas, key=len, reverse=True):
            if area in text:
                return self.areas[area]
        return None


@cache
def _default_catalogue() -> Catalogue:
    raw = resources.files("tailoring_agent.catalogue").joinpath("boutiques.json").read_text(encoding="utf-8")
    return Catalogue.model_validate_json(raw)


def load_catalogue(path: Path | str | None = None) -> Catalogue:
    if path is None:
        return _default_catalogue()
    return Catalogue.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


class MatchInput(BaseModel):
    garment: Garment
    location: str = Field(description="Customer area, e.g. 'Kondapur'")
    deadline: date | None = None
    max_distance_km: float = Field(default=12.0, gt=0)
    min_rating: float = Field(default=0.0, ge=0, le=5)
    top_k: int = Field(default=3, ge=1, le=10)
    today: date | None = None


class BoutiqueMatch(BaseModel):
    id: str
    name: str
    area: str
    distance_km: float
    rating: float
    load: float
    score: float


class MatchOutput(BaseModel):
    matches: list[BoutiqueMatch]
    considered: int
    rejected: dict[str, int] = Field(description="How many boutiques each filter removed")


def match(args: MatchInput, catalogue: Catalogue) -> MatchOutput:
    origin = catalogue.locate(args.location)
    if origin is None:
        raise ToolError(f"unknown location: {args.location!r}; known areas: {', '.join(sorted(catalogue.areas))}")
    rush = args.deadline is not None and (args.deadline - (args.today or date.today())).days < 7
    rejected = {"speciality": 0, "capacity": 0, "distance": 0, "rating": 0}
    scored: list[BoutiqueMatch] = []
    for b in catalogue.boutiques:
        dist = haversine_km(origin, (b.lat, b.lon))
        if args.garment not in b.specialities:
            rejected["speciality"] += 1
        elif b.load >= 1.0 or (rush and b.load > RUSH_MAX_LOAD):
            rejected["capacity"] += 1
        elif dist > args.max_distance_km:
            rejected["distance"] += 1
        elif b.rating < args.min_rating:
            rejected["rating"] += 1
        else:
            score = (WEIGHTS["rating"] * min(1.0, max(0.0, (b.rating - 3) / 2))
                     + WEIGHTS["distance"] * (1 - dist / args.max_distance_km)
                     + WEIGHTS["capacity"] * (1 - b.load))
            scored.append(BoutiqueMatch(id=b.id, name=b.name, area=b.area, distance_km=round(dist, 2),
                                        rating=b.rating, load=round(b.load, 2), score=round(score, 4)))
    scored.sort(key=lambda m: (-m.score, m.distance_km))
    return MatchOutput(matches=scored[:args.top_k], considered=len(catalogue.boutiques), rejected=rejected)


class BoutiqueMatcher(Tool[MatchInput, MatchOutput]):
    name: ClassVar[str] = "match_boutique"
    description: ClassVar[str] = (
        "Find boutiques near the customer that stitch this garment and have capacity before the deadline, "
        "ranked by rating, distance and free capacity."
    )
    input_model: ClassVar[type[BaseModel]] = MatchInput
    output_model: ClassVar[type[BaseModel]] = MatchOutput

    def __init__(self, catalogue: Catalogue | None = None) -> None:
        self.catalogue = catalogue or load_catalogue()

    def run(self, args: MatchInput) -> MatchOutput:
        return match(args, self.catalogue)


def catalogue_from_dicts(areas: dict[str, Any], boutiques: list[dict[str, Any]]) -> Catalogue:
    return Catalogue.model_validate({"areas": areas, "boutiques": boutiques})
