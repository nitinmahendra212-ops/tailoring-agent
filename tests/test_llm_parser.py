import json

import pytest

from tailoring_agent.llm import ChatModelError, ChatResponse, ScriptedChatModel
from tailoring_agent.tools import ToolRegistry
from tailoring_agent.tools.llm_parser import LLMOrderParserTool, Usage, extract_json

ORDER = {"garment": "blouse", "quantity": 2, "measurements": [{"name": "bust", "value": 34, "unit": "in"}],
         "deadline": "2027-01-05"}


def call(tool: LLMOrderParserTool, message: str = "2 blouse bust 34 by 5 jan") -> dict:
    result = ToolRegistry([tool]).call("parse_order", {"message": message, "message_date": "2026-12-23"})
    assert result.ok, result.error
    return result.output


@pytest.mark.parametrize("text", [
    json.dumps(ORDER),
    "```json\n" + json.dumps(ORDER) + "\n```",
    "Sure! Here is the order: " + json.dumps(ORDER) + " Let me know.",
])
def test_extract_json_variants(text: str) -> None:
    assert extract_json(text) == ORDER


@pytest.mark.parametrize("text", ["no json here", "[1, 2]", "{broken"])
def test_extract_json_rejects(text: str) -> None:
    with pytest.raises(ValueError):
        extract_json(text)


def test_model_output_becomes_draft_and_usage_is_counted() -> None:
    model = ScriptedChatModel([ChatResponse(content=json.dumps(ORDER), prompt_tokens=300, completion_tokens=40,
                                            latency_ms=120.0)])
    tool = LLMOrderParserTool(model)
    out = call(tool)
    assert out["source"] == "service"
    assert out["draft"] == {"garment": "blouse", "quantity": 2, "measurements": {"bust": 34.0},
                            "measurement_unit": "in", "measurement_source": "provided", "deadline": "2027-01-05"}
    user = model.calls[0]["messages"][1]["content"]
    assert "2026-12-23 (Wednesday)" in user and "bust 34" in user
    assert tool.usage.to_dict() == {"calls": 1, "failures": 0, "prompt_tokens": 300, "completion_tokens": 40,
                                    "mean_latency_ms": 120.0}


def _raise(messages):
    raise ChatModelError("endpoint down")


@pytest.mark.parametrize("reply", ["I can't help with that", json.dumps({"garment": "blouse", "quantity": 0}),
                                   _raise])
def test_bad_output_or_error_falls_back_to_rules(reply) -> None:
    tool = LLMOrderParserTool(ScriptedChatModel([reply]))
    out = call(tool, "blouse bust 34 waist 30")
    assert out["source"] == "fallback" and out["warning"]
    assert out["draft"]["measurements"] == {"bust": 34.0, "waist": 30.0}
    assert tool.usage.failures == 1


def test_usage_cost() -> None:
    assert Usage(prompt_tokens=1_000_000, completion_tokens=500_000).cost_usd(0.15, 0.6) == pytest.approx(0.45)
    assert Usage().to_dict()["mean_latency_ms"] == 0.0
