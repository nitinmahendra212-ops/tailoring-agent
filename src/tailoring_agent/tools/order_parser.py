"""Order parser tool: order-parser-llm over HTTP, with the rule-based parser as offline fallback."""

from __future__ import annotations

from datetime import date
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, ValidationError

from tailoring_agent import rules
from tailoring_agent.state import GARMENTS, OrderDraft
from tailoring_agent.tools.base import Tool, ToolError
from tailoring_agent.tools.http import ServiceClient

ENV_URL = "ORDER_PARSER_URL"


class ParseInput(BaseModel):
    message: str = Field(min_length=1, description="Customer message as typed")
    message_date: date | None = Field(default=None, description="Date the message was sent, for relative deadlines")


class ParseOutput(BaseModel):
    draft: dict[str, Any] = Field(description="Fields to merge into the order draft")
    source: Literal["service", "fallback"]
    warning: str | None = None


def order_to_draft(order: dict[str, Any]) -> dict[str, Any]:
    """Map an order-parser-llm JSON order onto ``OrderDraft`` fields (only known values)."""
    out: dict[str, Any] = {}
    garment = order.get("garment")
    if garment and garment != "other":
        out["garment"] = garment if garment in GARMENTS else "other"
    if order.get("quantity", 1) != 1:
        out["quantity"] = order["quantity"]
    measurements = order.get("measurements") or []
    if measurements:
        out["measurements"] = {m["name"]: float(m["value"]) for m in measurements}
        out["measurement_unit"] = measurements[0].get("unit", "in")
        out["measurement_source"] = "provided"
    if order.get("changes"):
        out["changes"] = [{k: v for k, v in c.items() if v is not None} for c in order["changes"]]
    if order.get("deadline"):
        out["deadline"] = order["deadline"]
    ref = order.get("reference") or {}
    if ref.get("kind") == "previous_order" and not measurements:
        out["measurement_source"] = "previous_order"
    elif ref.get("kind") == "link" and ref.get("detail"):
        out["reference_image"] = ref["detail"]
    if order.get("notes"):
        out["notes"] = order["notes"]
    OrderDraft().merge(out)  # raises if the mapping produced something the draft rejects
    return out


class OrderParserTool(Tool[ParseInput, ParseOutput]):
    name: ClassVar[str] = "parse_order"
    description: ClassVar[str] = (
        "Extract garment, measurements, alterations, deadline and design reference from a customer's "
        "free-text message (English, Hindi or Telugu, often mixed)."
    )
    input_model: ClassVar[type[BaseModel]] = ParseInput
    output_model: ClassVar[type[BaseModel]] = ParseOutput

    def __init__(self, client: ServiceClient | None = None) -> None:
        self.client = client

    @classmethod
    def from_env(cls) -> OrderParserTool:
        return cls(ServiceClient.from_env(ENV_URL, timeout=20.0))

    def _fallback(self, args: ParseInput, warning: str | None) -> ParseOutput:
        order = rules.parse_message(args.message, args.message_date)
        return ParseOutput(draft=order_to_draft(order), source="fallback", warning=warning)

    def run(self, args: ParseInput) -> ParseOutput:
        if self.client is None:
            return self._fallback(args, None)
        payload = {"message": args.message}
        if args.message_date:
            payload["message_date"] = args.message_date.isoformat()
        try:
            body = self.client.post_json("/parse", payload)
            order = body.get("order", body) if isinstance(body, dict) else None
            if not isinstance(order, dict):
                raise ToolError("unexpected response shape")
            return ParseOutput(draft=order_to_draft(order), source="service")
        except (ToolError, ValidationError, KeyError, TypeError, ValueError) as exc:
            return self._fallback(args, f"parser service failed, used rules: {exc}")
