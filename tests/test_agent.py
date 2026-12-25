from datetime import date

import pytest

from tailoring_agent.agent import TailoringAgent, read_decision
from tailoring_agent.graph import AgentDeps

WED = date(2026, 12, 23)
FULL = "saree fall by 2 jan, ameerpet"


class Orders:
    def __init__(self) -> None:
        self.placed: list[str] = []

    def __call__(self, state) -> str:
        order_id = f"ORD-{len(self.placed) + 1}"
        self.placed.append(order_id)
        return order_id


@pytest.fixture
def orders() -> Orders:
    return Orders()


@pytest.fixture
def agent(orders: Orders) -> TailoringAgent:
    return TailoringAgent(AgentDeps(today=lambda: WED, place_order=orders))


@pytest.mark.parametrize("text, expected", [("yes", True), ("Haan!", True), ("ok", True), ("avunu", True),
                                            ("no", False), ("nahi", False), ("vaddu", False),
                                            ("yes but make it 2", None), ("blue colour", None)])
def test_read_decision(text: str, expected: bool | None) -> None:
    assert read_decision(text) is expected


def test_never_places_without_approval(agent: TailoringAgent, orders: Orders) -> None:
    res = agent.send("t", FULL)
    assert res.awaiting_approval and res.approval_request["quote"]["feasible"]
    assert res.order_id is None and orders.placed == []
    res = agent.send("t", "what colours do you have?")  # not a decision: proposal is withdrawn
    assert orders.placed == []


def test_yes_places_once(agent: TailoringAgent, orders: Orders) -> None:
    agent.send("t", FULL)
    res = agent.send("t", "yes")
    assert res.order_id == "ORD-1" and orders.placed == ["ORD-1"] and not res.awaiting_approval
    assert "ORD-1" in res.reply
    assert agent.state("t")["messages"][-2] == {"role": "user", "content": "yes"}
    with pytest.raises(LookupError):
        agent.approve("t", True)
    assert orders.placed == ["ORD-1"]


def test_no_keeps_draft_and_allows_changes(agent: TailoringAgent, orders: Orders) -> None:
    agent.send("t", FULL)
    res = agent.send("t", "no")
    assert res.order_id is None and not res.awaiting_approval and "not placed" in res.reply
    res = agent.send("t", "3 saree falls")
    assert res.awaiting_approval and res.state["draft"].quantity == 3
    assert orders.placed == []


def test_other_message_during_approval_requotes(agent: TailoringAgent, orders: Orders) -> None:
    agent.send("t", FULL)
    res = agent.send("t", "make it by 5 jan instead")
    assert res.awaiting_approval and res.approval_request["draft"]["deadline"] == "2027-01-05"
    assert agent.send("t", "yes").order_id == "ORD-1"


def test_approve_api_and_stray_approve(agent: TailoringAgent, orders: Orders) -> None:
    with pytest.raises(LookupError):
        agent.approve("empty", True)
    agent.send("t", FULL)
    assert agent.approve("t", True, comment="boutique confirmed").order_id == "ORD-1"


def test_question_turn_result(agent: TailoringAgent) -> None:
    res = agent.send("t", "need a kurta")
    assert not res.awaiting_approval and res.replies == [res.reply] and "measurements" in res.reply
