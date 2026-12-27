from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tailoring_agent.agent import TurnResult
from tailoring_agent.evaluation import (
    ConversationResult,
    ConversationSet,
    evaluate,
    load_conversations,
    tool_prf,
)
from tailoring_agent.state import OrderDraft

CONVERSATIONS = Path(__file__).parent.parent / "evals" / "conversations.yaml"


def cset(*conversations: dict[str, Any]) -> ConversationSet:
    return ConversationSet.model_validate({"today": "2026-12-23", "conversations": list(conversations)})


def test_scripted_set_loads() -> None:
    loaded = load_conversations(CONVERSATIONS)
    assert len(loaded.conversations) >= 25
    assert {"approval", "clarify", "image", "memory"} <= {t for c in loaded.conversations for t in c.tags}


def test_turn_needs_exactly_one_kind() -> None:
    with pytest.raises(ValidationError):
        cset({"id": "x", "turns": [{"user": "hi", "approve": True}], "expect": {"placed": False}})
    with pytest.raises(ValidationError):
        cset({"id": "x", "turns": [{"ask": "garment"}], "expect": {"placed": False}})


def test_duplicate_ids_rejected() -> None:
    conv = {"id": "x", "turns": [{"user": "hi"}], "expect": {"placed": False}}
    with pytest.raises(ValidationError):
        cset(conv, conv)


def test_successful_and_failing_conversations() -> None:
    good = {"id": "good", "tags": ["en"], "turns": [
        {"user": "saree fall by 2 jan, ameerpet", "quote": True}, {"user": "yes"}],
        "expect": {"placed": True, "tools": ["parse_order", "match_boutique", "estimate_price"],
                   "draft": {"garment": "saree_fall", "deadline": "2027-01-02"}}}
    wrong = {"id": "wrong", "tags": ["en"], "turns": [{"user": "blouse please", "ask": "deadline"}],
             "expect": {"placed": True, "draft": {"garment": "kurta"}}}
    out = evaluate(cset(good, wrong))
    s = out["summary"]
    assert s["n"] == 2 and s["task_success"] == 0.5 and s["turn_checks_ok"] == 0.5
    assert s["failures"] == ["wrong"] and s["approval_violations"] == 0
    assert s["mean_turns_to_completion"] == 2.0
    assert s["tool_calls"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    bad = out["conversations"][1]
    assert bad["draft_mismatches"] == {"garment": {"expected": "kurta", "actual": "blouse"}}
    assert bad["failed_checks"][0]["actual"] == "measurements"


def test_explicit_approve_and_image_turns() -> None:
    conv = {"id": "img", "turns": [
        {"user": "anarkali bust 34 waist 30 shoulder 14 length 48, by 15 jan, madhapur", "image": "a.jpg",
         "quote": True},
        {"approve": False}],
        "expect": {"placed": False, "tools": ["parse_order", "check_design", "recommend_designs",
                                              "match_boutique", "estimate_price"]}}
    res = evaluate(cset(conv))["conversations"][0]
    assert res["success"] and res["checks_ok"] and not res["placed"]


class _EagerAgent:
    """Places an order on the first message, with no approval step."""

    def __init__(self) -> None:
        self.values: dict[str, Any] = {}

    def pending_approval(self, thread_id: str) -> None:
        return None

    def state(self, thread_id: str) -> dict[str, Any]:
        return self.values

    def send(self, thread_id: str, text: str, **kwargs: Any) -> TurnResult:
        self.values = {"order_id": "ORD-X", "draft": OrderDraft(garment="blouse"), "tool_calls": []}
        return TurnResult(["done"], False, None, "ORD-X", self.values)  # type: ignore[arg-type]


def test_order_without_approval_is_a_violation() -> None:
    conv = {"id": "eager", "turns": [{"user": "blouse"}], "expect": {"placed": True}}
    out = evaluate(cset(conv), factory=lambda c, s: _EagerAgent())  # type: ignore[arg-type,return-value]
    assert out["summary"]["approval_violations"] == 1
    assert out["conversations"][0]["success"] is False


def test_agent_crash_is_recorded() -> None:
    class Broken(_EagerAgent):
        def send(self, thread_id: str, text: str, **kwargs: Any) -> TurnResult:
            raise RuntimeError("boom")

    out = evaluate(cset({"id": "b", "turns": [{"user": "hi"}], "expect": {"placed": False}}),
                   factory=lambda c, s: Broken())  # type: ignore[arg-type,return-value]
    assert out["summary"]["errors"] == 1 and "boom" in out["conversations"][0]["error"]


def test_tool_prf_counts_repeats() -> None:
    def res(called: list[str], expected: list[str] | None) -> ConversationResult:
        return ConversationResult("x", [], True, False, 1, None, called, expected, 0)

    prf = tool_prf([res(["a", "a", "b"], ["a", "b", "c"]), res(["z"], None)])
    assert prf["precision"] == pytest.approx(2 / 3, abs=1e-4) and prf["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert tool_prf([]) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_full_scripted_set_runs_offline() -> None:
    out = evaluate(load_conversations(CONVERSATIONS))
    assert out["summary"]["approval_violations"] == 0 and out["summary"]["errors"] == 0


def test_run_eval_script_writes_json(tmp_path: Path) -> None:
    import json
    import runpy
    import sys

    out = tmp_path / "eval.json"
    argv = sys.argv
    sys.argv = ["run_eval.py", "--conversations", str(CONVERSATIONS), "--out", str(out)]
    try:
        runpy.run_path(str(CONVERSATIONS.parent.parent / "scripts" / "run_eval.py"), run_name="__main__")
    finally:
        sys.argv = argv
    data = json.loads(out.read_text())
    assert data["summary"]["n"] == len(data["conversations"])
