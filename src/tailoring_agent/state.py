"""Order draft and LangGraph state."""

from __future__ import annotations

import operator
from datetime import date
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

Garment = Literal[
    "blouse", "kurta", "salwar", "churidar", "lehenga", "anarkali", "saree_fall", "petticoat",
    "shirt", "trousers", "sherwani", "dress", "other",
]
GARMENTS: tuple[str, ...] = Garment.__args__  # type: ignore[attr-defined]

MeasurementSource = Literal["provided", "previous_order", "visit"]
ApprovalStatus = Literal["not_requested", "pending", "approved", "rejected"]

# Fields asked for in this order; the first missing one drives the next question.
REQUIRED_FIELDS: tuple[str, ...] = ("garment", "measurements", "deadline", "location")

# Garments that cannot be stitched without measurements (alterations and saree fall can).
_NEEDS_MEASUREMENTS = set(GARMENTS) - {"saree_fall", "other"}


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str
    part: str = "whole"
    amount: float | None = None
    unit: Literal["in", "cm"] | None = None


class OrderDraft(BaseModel):
    """Order being assembled over the conversation. Every field may still be unknown."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    garment: Garment | None = None
    quantity: int = Field(default=1, ge=1, le=50)
    measurements: dict[str, float] = Field(default_factory=dict)
    measurement_unit: Literal["in", "cm"] = "in"
    measurement_source: MeasurementSource | None = None
    changes: list[Change] = Field(default_factory=list)
    deadline: date | None = None
    location: str | None = None
    reference_image: str | None = None
    budget_inr: int | None = Field(default=None, gt=0)
    fabric_provided: bool | None = None
    notes: str | None = None

    @property
    def is_alteration(self) -> bool:
        return bool(self.changes) and not self.measurements

    def has_measurements(self) -> bool:
        if self.measurements or self.measurement_source in ("previous_order", "visit"):
            return True
        return self.is_alteration or self.garment not in _NEEDS_MEASUREMENTS

    def missing_fields(self) -> list[str]:
        """Required fields still unknown, in the order they should be asked for."""
        missing = []
        for name in REQUIRED_FIELDS:
            if name == "measurements":
                if self.garment is not None and not self.has_measurements():
                    missing.append(name)
            elif getattr(self, name) is None:
                missing.append(name)
        return missing

    def is_complete(self) -> bool:
        return not self.missing_fields()

    def merge(self, update: OrderDraft | dict[str, Any]) -> OrderDraft:
        """Return a new draft with known values from ``update`` layered on top.

        Unknown (None / empty) values in the update never erase what the customer already said.
        Measurements merge key by key so "waist 30" later does not drop an earlier bust value.
        """
        data = update.model_dump(exclude_unset=True) if isinstance(update, OrderDraft) else dict(update)
        current = self.model_dump()
        for key, value in data.items():
            if value is None or value == [] or value == {}:
                continue
            if key == "measurements":
                current["measurements"] = {**current["measurements"], **value}
            elif key == "changes":
                existing = current["changes"]
                current["changes"] = existing + [c for c in value if c not in existing]
            else:
                current[key] = value
        return OrderDraft.model_validate(current)


class Message(TypedDict):
    role: Literal["user", "assistant", "tool"]
    content: str


class AgentState(TypedDict, total=False):
    """Graph state. ``messages`` and ``tool_calls`` are append-only via reducers."""

    thread_id: str
    customer_id: str | None
    messages: Annotated[list[Message], operator.add]
    draft: OrderDraft
    image_path: str | None
    pending_question: str | None
    pending_field: str | None
    asked: dict[str, int]
    design_check: dict[str, Any] | None
    recommendations: list[dict[str, Any]]
    boutique: dict[str, Any] | None
    quote: dict[str, Any] | None
    approval: ApprovalStatus
    order_id: str | None
    tool_calls: Annotated[list[dict[str, Any]], operator.add]
    turns: int


def initial_state(thread_id: str) -> AgentState:
    return AgentState(
        thread_id=thread_id,
        customer_id=None,
        messages=[],
        draft=OrderDraft(),
        image_path=None,
        pending_question=None,
        pending_field=None,
        asked={},
        design_check=None,
        recommendations=[],
        boutique=None,
        quote=None,
        approval="not_requested",
        order_id=None,
        tool_calls=[],
        turns=0,
    )


def state_serializer() -> Any:
    """Checkpoint serializer that allows the draft models stored in the state.

    Newer langgraph-checkpoint versions warn (and will later refuse) when unpacking types that are
    not listed; older versions do not have the option at all.
    """
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    allowed = [(__name__, "OrderDraft"), (__name__, "Change")]
    try:
        return JsonPlusSerializer(allowed_msgpack_modules=allowed)
    except TypeError:
        return JsonPlusSerializer()
