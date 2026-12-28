"""LangGraph order flow.

    intake -> parse -> clarify (ask one question, end turn)
                    -> design_check -> match -> quote -> propose -> approval -> place

Each customer message is one graph run. The run stops after ``clarify`` (waiting for an answer)
or inside ``approval``, which calls ``interrupt`` and waits for an explicit yes/no. ``place`` is
only reachable from an approved ``approval`` and checks it again before placing anything.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from tailoring_agent import slots
from tailoring_agent.memory import ProfileStore, apply_profile
from tailoring_agent.state import AgentState, Message, OrderDraft
from tailoring_agent.tools import Tool, ToolRegistry, ToolResult
from tailoring_agent.tools.boutiques import BoutiqueMatcher, load_catalogue
from tailoring_agent.tools.design_check import DesignCheckTool
from tailoring_agent.tools.order_parser import OrderParserTool
from tailoring_agent.tools.pricing import PriceEstimator
from tailoring_agent.tools.recommender import RecommenderTool


class ApprovalError(RuntimeError):
    """Raised if the graph ever reaches ``place`` without an approval."""


def default_place_order(state: AgentState) -> str:
    return "ORD-" + uuid.uuid4().hex[:8].upper()


def default_registry(offline: bool = True) -> ToolRegistry:
    """All tools; offline uses the local fallbacks and stubs, otherwise the service URLs from env."""
    remote: list[Tool[Any, Any]]
    if offline:
        remote = [OrderParserTool(), DesignCheckTool(), RecommenderTool()]
    else:
        remote = [OrderParserTool.from_env(), DesignCheckTool.from_env(), RecommenderTool.from_env()]
    return ToolRegistry([*remote, BoutiqueMatcher(), PriceEstimator()])


@dataclass
class AgentDeps:
    registry: ToolRegistry = field(default_factory=default_registry)
    today: Callable[[], date] = date.today
    areas: list[str] | None = field(default_factory=lambda: sorted(load_catalogue().areas))
    place_order: Callable[[AgentState], str] = default_place_order
    profiles: ProfileStore | None = None


def _say(text: str) -> Message:
    return {"role": "assistant", "content": text}


def _last_user_text(state: AgentState) -> str:
    for msg in reversed(state.get("messages", [])):
        if msg["role"] == "user":
            return msg["content"]
    return ""


def _trace(result: ToolResult) -> dict[str, Any]:
    return result.model_dump(exclude={"output"})


def _draft(state: AgentState) -> OrderDraft:
    return state.get("draft") or OrderDraft()


def _ask(state: AgentState, field_name: str, text: str) -> dict[str, Any]:
    asked = dict(state.get("asked") or {})
    asked[field_name] = asked.get(field_name, 0) + 1
    return {"pending_field": field_name, "pending_question": text, "asked": asked, "messages": [_say(text)]}


def quote_summary(draft: OrderDraft, boutique: dict[str, Any], quote: dict[str, Any]) -> str:
    what = draft.garment.replace("_", " ") if draft.garment else "order"
    qty = f"{draft.quantity} x " if draft.quantity > 1 else ""
    lines = [
        f"Here is your order: {qty}{what} at {boutique['name']} ({boutique['area']}, {boutique['distance_km']} km).",
        f"Price: Rs {quote['price_min_inr']} - {quote['price_max_inr']}, ready by {quote['ready_by']}.",
    ]
    if quote.get("rush_fee_pct"):
        lines.append(f"This includes a {quote['rush_fee_pct']}% rush fee.")
    lines.append("Shall I place it? (yes / no)")
    return " ".join(lines)


def build_graph(deps: AgentDeps | None = None, checkpointer: Any = None) -> Any:
    deps = deps or AgentDeps()
    reg = deps.registry

    def intake(state: AgentState) -> dict[str, Any]:
        return {"turns": state.get("turns", 0) + 1}

    def route_intake(state: AgentState) -> Literal["parse", "followup"]:
        return "followup" if state.get("order_id") else "parse"

    def followup(state: AgentState) -> dict[str, Any]:
        return {"messages": [_say(f"Your order {state['order_id']} is already placed. "
                                  "For a new order, please start a new chat.")]}

    def parse(state: AgentState) -> dict[str, Any]:
        text = _last_user_text(state)
        draft = _draft(state)
        pending = state.get("pending_field")
        today = deps.today()
        calls = []
        if pending:
            draft = slots.fill(draft, pending, text, today, deps.areas).draft
        elif text:
            result = reg.call("parse_order", {"message": text, "message_date": today.isoformat()})
            calls.append(_trace(result))
            if result.ok and result.output:
                draft = draft.merge(result.output["draft"])
            if not draft.measurements and draft.measurement_source is None:
                source = slots.measurement_source(text)  # "I'll visit the shop" in the first message
                if source:
                    draft = draft.merge({"measurement_source": source})
        if draft.location is None and deps.areas:
            area = slots.match_area(text, deps.areas)
            if area:
                draft = draft.merge({"location": area})
        customer_id = state.get("customer_id")
        if deps.profiles is not None and customer_id:
            draft = apply_profile(draft, deps.profiles.get(customer_id))
        return {"draft": draft, "pending_field": None, "pending_question": None, "tool_calls": calls}

    def route_parse(state: AgentState) -> Literal["clarify", "design_check", "match"]:
        if slots.next_question(_draft(state), state.get("asked")) is not None:
            return "clarify"
        if state.get("image_path") and state.get("design_check") is None:
            return "design_check"
        return "match"

    def clarify(state: AgentState) -> dict[str, Any]:
        q = slots.next_question(_draft(state), state.get("asked"))
        assert q is not None
        return _ask(state, q.field, q.text)

    def design_check(state: AgentState) -> dict[str, Any]:
        image = state["image_path"]
        check = reg.call("check_design", {"image_path": image})
        rec = reg.call("recommend_designs", {"image_path": image, "customer_id": state.get("customer_id")})
        out: dict[str, Any] = {"tool_calls": [_trace(check), _trace(rec)],
                               "design_check": check.output if check.ok else {"error": check.error},
                               "recommendations": [rec.output] if rec.ok and rec.output else []}
        if check.ok and check.output and check.output.get("needs_review"):
            out["messages"] = [_say("Note: this design looks close to a branded design, so the boutique "
                                    "will review it before stitching.")]
        return out

    def match(state: AgentState) -> dict[str, Any]:
        draft = _draft(state)
        args = {"garment": draft.garment, "location": draft.location, "today": deps.today().isoformat()}
        if draft.deadline:
            args["deadline"] = draft.deadline.isoformat()
        result = reg.call("match_boutique", args)
        matches = (result.output or {}).get("matches", []) if result.ok else []
        if not matches:
            update = _ask(state, "location", f"Sorry, I couldn't find a boutique near {draft.location} for this "
                                             "order. Is there another area that works for you?")
            update["draft"] = draft.model_copy(update={"location": None})
            return {**update, "boutique": None, "tool_calls": [_trace(result)]}
        return {"boutique": matches[0], "tool_calls": [_trace(result)]}

    def quote(state: AgentState) -> dict[str, Any]:
        draft = _draft(state)
        boutique = state["boutique"] or {}
        args: dict[str, Any] = {
            "garment": draft.garment, "quantity": draft.quantity, "stitch": not draft.is_alteration,
            "changes": [c.action for c in draft.changes], "boutique_load": min(1.0, boutique.get("load", 0.5)),
            "today": deps.today().isoformat(),
        }
        if draft.deadline:
            args["deadline"] = draft.deadline.isoformat()
        result = reg.call("estimate_price", args)
        if not result.ok or not result.output:
            return {"quote": None, "tool_calls": [_trace(result)],
                    "messages": [_say("Sorry, I couldn't price this order right now. Please try again.")]}
        q = result.output
        if not q["feasible"]:
            update = _ask(state, "deadline", f"That date is too tight: {q.get('note')}. Would a later date work?")
            update["draft"] = draft.model_copy(update={"deadline": None})
            return {**update, "quote": None, "tool_calls": [_trace(result)]}
        return {"quote": q, "tool_calls": [_trace(result)]}

    def route_quote_or_match(state: AgentState) -> str:
        return "next" if state.get("pending_field") is None and state.get("boutique") else "end"

    def route_quote(state: AgentState) -> str:
        return "propose" if state.get("quote") and state.get("pending_field") is None else "end"

    def propose(state: AgentState) -> dict[str, Any]:
        boutique, q = state.get("boutique"), state.get("quote")
        assert boutique and q, "route_quote only reaches propose with a boutique and a quote"
        return {"approval": "pending", "messages": [_say(quote_summary(_draft(state), boutique, q))]}

    def approval(state: AgentState) -> dict[str, Any]:
        decision = interrupt({"kind": "approval", "draft": _draft(state).model_dump(mode="json"),
                              "boutique": state["boutique"], "quote": state["quote"]})
        approved = bool(decision.get("approved")) if isinstance(decision, dict) else decision is True
        if approved:
            return {"approval": "approved"}
        return {"approval": "rejected",
                "messages": [_say("Okay, I have not placed the order. Tell me what you'd like to change.")]}

    def route_approval(state: AgentState) -> str:
        return "place" if state.get("approval") == "approved" else "end"

    def place(state: AgentState) -> dict[str, Any]:
        if state.get("approval") != "approved":
            raise ApprovalError("refusing to place an order without approval")
        order_id = deps.place_order(state)
        customer_id = state.get("customer_id")
        if deps.profiles is not None and customer_id:
            deps.profiles.record_order(customer_id, _draft(state), order_id)
        boutique = state.get("boutique") or {}
        return {"order_id": order_id,
                "messages": [_say(f"Done! Your order {order_id} is placed with {boutique.get('name', 'the boutique')}.")]}

    g = StateGraph(AgentState)
    for name, fn in [("intake", intake), ("followup", followup), ("parse", parse), ("clarify", clarify),
                     ("design_check", design_check), ("match", match), ("quote", quote), ("propose", propose),
                     ("approval", approval), ("place", place)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", route_intake, ["parse", "followup"])
    g.add_edge("followup", END)
    g.add_conditional_edges("parse", route_parse, ["clarify", "design_check", "match"])
    g.add_edge("clarify", END)
    g.add_edge("design_check", "match")
    g.add_conditional_edges("match", route_quote_or_match, {"next": "quote", "end": END})
    g.add_conditional_edges("quote", route_quote, {"propose": "propose", "end": END})
    g.add_edge("propose", "approval")
    g.add_conditional_edges("approval", route_approval, {"place": "place", "end": END})
    g.add_edge("place", END)
    return g.compile(checkpointer=checkpointer)
