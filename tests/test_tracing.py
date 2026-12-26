from datetime import date

import pytest

from tailoring_agent.agent import TailoringAgent
from tailoring_agent.graph import AgentDeps
from tailoring_agent.tracing import JsonlTracer, ListTracer, TurnTrace, langsmith_enabled, read_traces, run_config

WED = date(2026, 12, 23)


@pytest.fixture
def tracer() -> ListTracer:
    return ListTracer()


@pytest.fixture
def agent(tracer: ListTracer) -> TailoringAgent:
    return TailoringAgent(AgentDeps(today=lambda: WED, place_order=lambda s: "ORD-1"), tracer=tracer)


def test_question_turn_trace(agent: TailoringAgent, tracer: ListTracer) -> None:
    agent.send("t", "need a kurta")
    (trace,) = tracer.traces
    assert trace.kind == "message" and trace.user_text == "need a kurta"
    assert trace.node_names == ["intake", "parse", "clarify"]
    assert [c["name"] for c in trace.tool_calls] == ["parse_order"]
    assert trace.replies and not trace.awaiting_approval
    assert trace.latency_ms >= sum(n.latency_ms for n in trace.nodes) - 1e-6


def test_full_order_traces(agent: TailoringAgent, tracer: ListTracer) -> None:
    agent.send("t", "saree fall by 2 jan, ameerpet")
    agent.send("t", "yes")
    first, second = tracer.traces
    assert first.node_names == ["intake", "parse", "match", "quote", "propose"]  # approval interrupts
    assert first.awaiting_approval and {"match_boutique", "estimate_price"} <= {c["name"] for c in first.tool_calls}
    assert second.kind == "approval" and second.user_text == "yes"
    assert second.node_names == ["approval", "place"] and second.order_id == "ORD-1"
    assert second.tool_calls == []  # tool calls are per turn, not cumulative


def test_withdrawn_proposal_is_one_trace(agent: TailoringAgent, tracer: ListTracer) -> None:
    agent.send("t", "saree fall by 2 jan, ameerpet")
    agent.send("t", "make it by 5 jan instead")
    assert len(tracer.traces) == 2
    nodes = tracer.traces[1].node_names
    assert nodes[0] == "approval" and "parse" in nodes and tracer.traces[1].awaiting_approval


def test_jsonl_roundtrip(tmp_path) -> None:
    path = tmp_path / "traces" / "turns.jsonl"
    tracer = JsonlTracer(path)
    agent = TailoringAgent(AgentDeps(today=lambda: WED), tracer=tracer)
    agent.send("a", "need a kurta")
    agent.send("b", "blouse")
    rows = read_traces(path)
    assert [r["thread_id"] for r in rows] == ["a", "b"]
    assert rows[0]["nodes"][0]["node"] == "intake" and isinstance(rows[0]["latency_ms"], float)


def test_run_config_langsmith(monkeypatch) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    assert not langsmith_enabled() and run_config("x") == {"configurable": {"thread_id": "x"}}
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    cfg = run_config("x", "approval")
    assert cfg["metadata"] == {"thread_id": "x"} and "approval" in cfg["tags"]


def test_trace_to_dict() -> None:
    d = TurnTrace("t", "message", "hi").to_dict()
    assert d["nodes"] == [] and d["error"] is None and d["started_at"].endswith("+00:00")
