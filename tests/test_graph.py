from datetime import date

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from tailoring_agent.graph import AgentDeps, build_graph, default_registry, quote_summary
from tailoring_agent.state import OrderDraft, initial_state, state_serializer
from tailoring_agent.tools.design_check import DesignCheckOutput, DesignCheckTool, StubDesignCheck

WED = date(2026, 12, 23)


class Runner:
    def __init__(self, deps: AgentDeps | None = None, thread: str = "t1") -> None:
        self.deps = deps or AgentDeps(today=lambda: WED)
        self.graph = build_graph(self.deps, InMemorySaver(serde=state_serializer()))
        self.config = {"configurable": {"thread_id": thread}}
        self.thread = thread

    def say(self, text: str, **extra) -> dict:
        state = self.graph.get_state(self.config)
        inp = {"messages": [{"role": "user", "content": text}], **extra}
        if not state.values:
            inp = {**initial_state(self.thread), **inp}
        return self.graph.invoke(inp, self.config)

    def resume(self, approved: bool) -> dict:
        return self.graph.invoke(Command(resume={"approved": approved}), self.config)

    @property
    def interrupted(self) -> bool:
        return bool(self.graph.get_state(self.config).interrupts)


def last(out: dict) -> str:
    return out["messages"][-1]["content"]


def test_asks_one_question_per_turn_until_complete() -> None:
    r = Runner()
    out = r.say("blouse stitching please")
    assert out["pending_field"] == "measurements" and "bust" in last(out)
    out = r.say("bust 34 waist 30 shoulder 14 length 15")
    assert out["pending_field"] == "deadline"
    out = r.say("by 5 jan")
    assert out["draft"].deadline == date(2027, 1, 5) and out["pending_field"] == "location"
    out = r.say("I'm in Kondapur")
    assert out["approval"] == "pending" and out["boutique"] and out["quote"]["feasible"]
    assert "Shall I place it?" in last(out) and r.interrupted
    assert out["order_id"] is None


def test_full_message_goes_straight_to_quote() -> None:
    r = Runner()
    out = r.say("2 blouses, bust 34 waist 30 shoulder 14 length 15, need by 10 jan, madhapur")
    assert out["draft"].quantity == 2 and r.interrupted
    names = [c["name"] for c in out["tool_calls"]]
    assert names == ["parse_order", "match_boutique", "estimate_price"]
    assert all(c["ok"] for c in out["tool_calls"])


def test_approval_places_order_and_rejection_does_not() -> None:
    deps = AgentDeps(today=lambda: WED, place_order=lambda s: "ORD-1")
    r = Runner(deps)
    r.say("saree fall by 2 jan, ameerpet")
    out = r.resume(True)
    assert out["order_id"] == "ORD-1" and out["approval"] == "approved" and "ORD-1" in last(out)
    out = r.say("thanks, one more thing")
    assert "already placed" in last(out)

    r2 = Runner(deps, thread="t2")
    r2.say("saree fall by 2 jan, ameerpet")
    out = r2.resume(False)
    assert out["order_id"] is None and out["approval"] == "rejected" and not r2.interrupted


def test_rejection_then_change_requotes() -> None:
    r = Runner()
    r.say("saree fall by 2 jan, ameerpet")
    r.resume(False)
    out = r.say("make it 3")
    assert out["approval"] == "pending" and r.interrupted


def test_unknown_area_reasked() -> None:
    r = Runner()
    r.say("saree fall by 2 jan")
    out = r.say("timbuktu")
    assert out["pending_field"] == "location" and out["asked"]["location"] == 2
    assert "Which area" in last(out) or "didn't" in last(out)


def test_infeasible_deadline_asks_for_new_date() -> None:
    r = Runner()
    out = r.say("kurta bust 36 waist 32 hip 38 shoulder 15 length 40, need it tomorrow, madhapur")
    assert out["pending_field"] == "deadline" and out["draft"].deadline is None
    assert "too tight" in last(out) and not r.interrupted
    out = r.say("ok 20 jan then")
    assert out["approval"] == "pending" and r.interrupted


def test_design_check_runs_once_with_image(tmp_path) -> None:
    img = tmp_path / "ref.jpg"
    img.write_bytes(b"jpg")
    reg = default_registry()
    flagged = DesignCheckOutput(similarity=0.93, level="high", reasons=["close to catalogue item"], needs_review=True)
    reg.replace(DesignCheckTool(stub=StubDesignCheck({"ref.jpg": flagged})))
    r = Runner(AgentDeps(registry=reg, today=lambda: WED))
    out = r.say("blouse like this photo, bust 34 waist 30 shoulder 14 length 15", image_path=str(img))
    assert out["design_check"] is None
    out = r.say("10 jan")
    out = r.say("gachibowli")
    assert out["design_check"]["level"] == "high" and out["recommendations"]
    assert any("review" in m["content"] for m in out["messages"] if m["role"] == "assistant")
    assert [c["name"] for c in out["tool_calls"]].count("check_design") == 1


def test_quote_summary_mentions_rush_fee() -> None:
    draft = OrderDraft(garment="blouse", quantity=2)
    text = quote_summary(draft, {"name": "B", "area": "abids", "distance_km": 1.2},
                         {"price_min_inr": 100, "price_max_inr": 200, "ready_by": "2026-12-30", "rush_fee_pct": 25})
    assert "2 x blouse" in text and "25% rush fee" in text


@pytest.mark.parametrize("thread", ["a", "b"])
def test_threads_are_isolated(thread: str) -> None:
    r = Runner(thread=thread)
    out = r.say("kurta")
    assert out["turns"] == 1 and len(out["messages"]) == 2


def test_visit_in_first_message_skips_measurement_question() -> None:
    r = Runner()
    out = r.say("lehenga, I'll visit for measurements, by 30 jan, banjara hills")
    assert out["draft"].measurement_source == "visit"
    assert out["approval"] == "pending" and r.interrupted
