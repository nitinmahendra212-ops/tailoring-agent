"""Turn-level wrapper around the graph: send a message, approve or reject a proposed order.

While an order is waiting for approval, a plain "yes"/"no" message is treated as the decision.
Any other message rejects the proposal and is then handled as a normal turn, so "make it 3
instead" re-quotes with the change.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from tailoring_agent.graph import AgentDeps, build_graph
from tailoring_agent.state import AgentState, initial_state, state_serializer
from tailoring_agent.tracing import NodeSpan, NullTracer, Stopwatch, Tracer, TurnTrace, run_config

_YES = re.compile(r"^\s*(?:yes|y|yeah|yep|ok(?:ay)?|confirm(?:ed)?|place it|go ahead|haan?|ha|sare|avunu|sari)\s*[.!]*\s*$",
                  re.I)
_NO = re.compile(r"^\s*(?:no|n|nope|cancel|don'?t|wait|nahi|nahin|vaddu|ledu)\s*[.!]*\s*$", re.I)


def read_decision(text: str) -> bool | None:
    """True for a clear yes, False for a clear no, None otherwise."""
    if _YES.match(text):
        return True
    if _NO.match(text):
        return False
    return None


@dataclass
class TurnResult:
    replies: list[str]
    awaiting_approval: bool
    approval_request: dict[str, Any] | None
    order_id: str | None
    state: AgentState = field(repr=False)

    @property
    def reply(self) -> str:
        return "\n".join(self.replies)


class TailoringAgent:
    def __init__(self, deps: AgentDeps | None = None, checkpointer: Any = None, tracer: Tracer | None = None) -> None:
        self.deps = deps or AgentDeps()
        self.graph = build_graph(self.deps, checkpointer or InMemorySaver(serde=state_serializer()))
        self.tracer = tracer or NullTracer()

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    def state(self, thread_id: str) -> AgentState:
        return self.graph.get_state(self._config(thread_id)).values  # type: ignore[no-any-return]

    def pending_approval(self, thread_id: str) -> dict[str, Any] | None:
        snapshot = self.graph.get_state(self._config(thread_id))
        for intr in snapshot.interrupts:
            if isinstance(intr.value, dict) and intr.value.get("kind") == "approval":
                return intr.value
        return None

    def _run(self, inp: Any, trace: TurnTrace, watch: Stopwatch) -> None:
        """Run the graph once, timing each node from the streamed updates."""
        for chunk in self.graph.stream(inp, run_config(trace.thread_id, trace.kind), stream_mode="updates"):
            ms = watch.lap()
            for node in chunk:
                if node != "__interrupt__":
                    trace.nodes.append(NodeSpan(node, ms))

    def _result(self, thread_id: str, before: int, trace: TurnTrace, tools_before: int,
                watch: Stopwatch) -> TurnResult:
        values = self.state(thread_id)
        new = values.get("messages", [])[before:]
        pending = self.pending_approval(thread_id)
        result = TurnResult(replies=[m["content"] for m in new if m["role"] == "assistant"],
                            awaiting_approval=pending is not None, approval_request=pending,
                            order_id=values.get("order_id"), state=values)
        trace.tool_calls = list(values.get("tool_calls", [])[tools_before:])
        trace.replies = result.replies
        trace.awaiting_approval = result.awaiting_approval
        trace.order_id = result.order_id
        trace.latency_ms = watch.total()
        self.tracer.record(trace)
        return result

    def _tool_count(self, thread_id: str) -> int:
        return len(self.state(thread_id).get("tool_calls", []) or [])

    def send(self, thread_id: str, text: str, image_path: str | None = None,
             customer_id: str | None = None) -> TurnResult:
        if self.pending_approval(thread_id) is not None:
            decision = read_decision(text)
            if decision is not None:
                return self.approve(thread_id, decision, user_text=text)
        watch, trace = Stopwatch(), TurnTrace(thread_id, "message", text)
        tools_before = self._tool_count(thread_id)
        if self.pending_approval(thread_id) is not None:
            self._run(Command(resume={"approved": False, "comment": text}), trace, watch)

        values = self.state(thread_id)
        before = len(values.get("messages", []))
        inp: dict[str, Any] = {"messages": [{"role": "user", "content": text}]}
        if not values:
            inp = {**initial_state(thread_id), **inp}
        if image_path:
            inp["image_path"] = image_path
            inp["design_check"] = None
        if customer_id:
            inp["customer_id"] = customer_id
        try:
            self._run(inp, trace, watch)
        except Exception as exc:
            trace.error = f"{type(exc).__name__}: {exc}"
            trace.latency_ms = watch.total()
            self.tracer.record(trace)
            raise
        return self._result(thread_id, before, trace, tools_before, watch)

    def approve(self, thread_id: str, approved: bool, comment: str | None = None,
                user_text: str | None = None) -> TurnResult:
        """Resume a pending approval. Raises if nothing is waiting, so a stray call never places an order."""
        if self.pending_approval(thread_id) is None:
            raise LookupError(f"no order waiting for approval in thread {thread_id!r}")
        watch, trace = Stopwatch(), TurnTrace(thread_id, "approval", user_text or comment)
        if user_text:
            self.graph.update_state(self._config(thread_id), {"messages": [{"role": "user", "content": user_text}]})
        before = len(self.state(thread_id).get("messages", []))
        tools_before = self._tool_count(thread_id)
        self._run(Command(resume={"approved": approved, "comment": comment}), trace, watch)
        return self._result(thread_id, before, trace, tools_before, watch)
