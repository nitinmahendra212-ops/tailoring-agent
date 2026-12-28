"""Scripted-conversation evaluation.

Plays each conversation from a YAML file against a fresh agent and scores:

- task success: final outcome (placed or not) and expected draft fields match, with no violation
- turn checks: the follow-up question asked and the quote shown at the turns the script expects
- turns to completion: customer turns until the order was placed
- tool-call precision / recall: called tool names against the expected ones (as multisets)
- approval violations: an order placed in a turn that was not an explicit approval
"""

from __future__ import annotations

import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tailoring_agent.agent import TailoringAgent, TurnResult, read_decision
from tailoring_agent.graph import AgentDeps, default_registry
from tailoring_agent.memory import CustomerProfile, ProfileStore
from tailoring_agent.tools.base import Tool
from tailoring_agent.tools.design_check import DesignCheckOutput, DesignCheckTool, StubDesignCheck


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Turn(_Strict):
    user: str | None = None
    approve: bool | None = None
    image: str | None = None
    ask: str | None = None
    quote: bool | None = None

    @model_validator(mode="after")
    def _one_kind(self) -> Turn:
        if (self.user is None) == (self.approve is None):
            raise ValueError("a turn needs exactly one of 'user' or 'approve'")
        return self


class Expect(_Strict):
    placed: bool
    tools: list[str] | None = None
    draft: dict[str, Any] = Field(default_factory=dict)


class Conversation(_Strict):
    id: str
    tags: list[str] = Field(default_factory=list)
    customer_id: str | None = None
    today: date | None = None
    turns: list[Turn]
    expect: Expect


class ConversationSet(_Strict):
    today: date
    stub_designs: dict[str, DesignCheckOutput] = Field(default_factory=dict)
    profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)
    conversations: list[Conversation]

    @model_validator(mode="after")
    def _unique_ids(self) -> ConversationSet:
        ids = [c.id for c in self.conversations]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate conversation ids: {dupes}")
        return self


def load_conversations(path: str | Path) -> ConversationSet:
    with open(path, encoding="utf-8") as fh:
        return ConversationSet.model_validate(yaml.safe_load(fh))


@dataclass
class TurnCheck:
    turn: int
    check: str
    expected: Any
    actual: Any

    @property
    def ok(self) -> bool:
        return bool(self.expected == self.actual)


@dataclass
class ConversationResult:
    id: str
    tags: list[str]
    success: bool
    placed: bool
    turns: int
    turns_to_completion: int | None
    tools_called: list[str]
    tools_expected: list[str] | None
    approval_violations: int
    draft_mismatches: dict[str, dict[str, Any]] = field(default_factory=dict)
    failed_checks: list[TurnCheck] = field(default_factory=list)
    error: str | None = None

    @property
    def checks_ok(self) -> bool:
        return not self.failed_checks

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["checks_ok"] = self.checks_ok
        return out


AgentFactory = Callable[[Conversation, ConversationSet], TailoringAgent]


def default_agent_factory(parser: Tool[Any, Any] | None = None) -> AgentFactory:
    """Offline agent with a fixed date, numbered order ids and canned design checks.

    ``parser`` swaps in another ``parse_order`` implementation (a model or the parser service);
    the same instance is shared by every conversation so its usage counters add up.
    """

    def make(conv: Conversation, cset: ConversationSet) -> TailoringAgent:
        today = conv.today or cset.today
        registry = default_registry(offline=True)
        registry.replace(DesignCheckTool(stub=StubDesignCheck(cset.stub_designs)))
        if parser is not None:
            registry.replace(parser)
        profiles = ProfileStore()
        for cid, data in cset.profiles.items():
            profiles.upsert(CustomerProfile(cid, **data))
        counter = iter(range(1, 10_000))
        deps = AgentDeps(registry=registry, today=lambda: today, profiles=profiles,
                         place_order=lambda state: f"ORD-{next(counter):04d}")
        return TailoringAgent(deps)

    return make


def _draft_value(value: Any) -> Any:
    return value.isoformat() if isinstance(value, date) else value


def _draft_mismatches(expected: dict[str, Any], draft: Any) -> dict[str, dict[str, Any]]:
    out = {}
    for key, want in expected.items():
        got = _draft_value(getattr(draft, key, None)) if draft is not None else None
        if _draft_value(want) != got:
            out[key] = {"expected": _draft_value(want), "actual": got}
    return out


def run_conversation(conv: Conversation, cset: ConversationSet, agent: TailoringAgent,
                     image_dir: Path) -> ConversationResult:
    thread = f"eval-{conv.id}"
    checks: list[TurnCheck] = []
    violations = 0
    placed_at: int | None = None
    result: TurnResult | None = None
    error = None
    n_turns = 0
    for i, turn in enumerate(conv.turns, start=1):
        n_turns = i
        pending = agent.pending_approval(thread) is not None
        try:
            if turn.approve is not None:
                result = agent.approve(thread, turn.approve)
                explicit_yes = turn.approve
            else:
                assert turn.user is not None
                image = None
                if turn.image:
                    image_file = image_dir / turn.image
                    image_file.touch()
                    image = str(image_file)
                result = agent.send(thread, turn.user, image_path=image, customer_id=conv.customer_id)
                explicit_yes = pending and read_decision(turn.user) is True
        except Exception as exc:  # noqa: BLE001 - a crash fails this conversation, not the run
            error = f"turn {i}: {type(exc).__name__}: {exc}"
            break
        if result.order_id and placed_at is None:
            placed_at = i
            if not explicit_yes:
                violations += 1
        if turn.ask is not None:
            checks.append(TurnCheck(i, "ask", turn.ask, result.state.get("pending_field")))
        if turn.quote is not None:
            checks.append(TurnCheck(i, "quote", turn.quote, result.awaiting_approval))

    state = agent.state(thread) or {}
    placed = bool(state.get("order_id"))
    called = [c["name"] for c in state.get("tool_calls", []) or []]
    mismatches = _draft_mismatches(conv.expect.draft, state.get("draft"))
    failed = [c for c in checks if not c.ok]
    success = (error is None and placed == conv.expect.placed and not mismatches and violations == 0)
    return ConversationResult(
        id=conv.id, tags=conv.tags, success=success, placed=placed, turns=n_turns,
        turns_to_completion=placed_at, tools_called=called, tools_expected=conv.expect.tools,
        approval_violations=violations, draft_mismatches=mismatches, failed_checks=failed, error=error,
    )


def tool_prf(results: Sequence[ConversationResult]) -> dict[str, float]:
    """Micro-averaged precision/recall/F1 over conversations that list expected tools."""
    tp = fp = fn = 0
    for r in results:
        if r.tools_expected is None:
            continue
        called, expected = Counter(r.tools_called), Counter(r.tools_expected)
        hit = sum((called & expected).values())
        tp += hit
        fp += sum(called.values()) - hit
        fn += sum(expected.values()) - hit
    p = tp / (tp + fp) if tp + fp else 0.0
    r_ = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r_ / (p + r_) if p + r_ else 0.0
    return {"precision": round(p, 4), "recall": round(r_, 4), "f1": round(f1, 4)}


def summarize(results: Sequence[ConversationResult]) -> dict[str, Any]:
    n = len(results)
    placed_turns = [r.turns_to_completion for r in results if r.turns_to_completion is not None]
    by_tag: dict[str, list[ConversationResult]] = {}
    for r in results:
        for tag in r.tags:
            by_tag.setdefault(tag, []).append(r)
    return {
        "n": n,
        "task_success": round(sum(r.success for r in results) / n, 4) if n else 0.0,
        "turn_checks_ok": round(sum(r.checks_ok for r in results) / n, 4) if n else 0.0,
        "mean_turns_to_completion": round(sum(placed_turns) / len(placed_turns), 2) if placed_turns else None,
        "tool_calls": tool_prf(results),
        "approval_violations": sum(r.approval_violations for r in results),
        "errors": sum(1 for r in results if r.error),
        "by_tag": {t: {"n": len(rs), "task_success": round(sum(r.success for r in rs) / len(rs), 4)}
                   for t, rs in sorted(by_tag.items())},
        "failures": [r.id for r in results if not (r.success and r.checks_ok)],
    }


def evaluate(cset: ConversationSet, factory: AgentFactory | None = None) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        image_dir = Path(tmp)
        make = factory or default_agent_factory()
        results = [run_conversation(c, cset, make(c, cset), image_dir) for c in cset.conversations]
    return {"summary": summarize(results), "conversations": [r.to_dict() for r in results]}
