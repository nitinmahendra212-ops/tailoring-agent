import json

import httpx
import pytest

from tailoring_agent.llm import (
    ChatModelError,
    ChatResponse,
    OpenAIChatModel,
    ScriptedChatModel,
    ToolCall,
    parse_completion,
)

TOOL_BODY = {
    "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function",
         "function": {"name": "parse_order", "arguments": json.dumps({"message": "blouse bust 34"})}}]}}],
    "usage": {"prompt_tokens": 120, "completion_tokens": 18},
}


def model_with(handler) -> OpenAIChatModel:
    return OpenAIChatModel("test-model", base_url="http://llm.test/v1", api_key="k",
                           transport=httpx.MockTransport(handler))


def test_request_payload_and_tool_call_parsing() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=TOOL_BODY)

    tools = [{"type": "function", "function": {"name": "parse_order", "parameters": {}}}]
    out = model_with(handler).complete([{"role": "user", "content": "hi"}], tools=tools)
    assert seen["path"] == "/v1/chat/completions" and seen["auth"] == "Bearer k"
    assert seen["body"]["model"] == "test-model" and seen["body"]["tools"] == tools
    assert out.tool_calls == [ToolCall("parse_order", {"message": "blouse bust 34"}, "call_1")]
    assert (out.prompt_tokens, out.completion_tokens) == (120, 18)
    assert out.latency_ms >= 0


def test_no_tools_key_when_none() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hello!"}}]})

    out = model_with(handler).complete([{"role": "user", "content": "hi"}])
    assert "tools" not in seen["body"] and out.content == "Hello!" and out.tool_calls == []


@pytest.mark.parametrize("response", [httpx.Response(429, text="slow down"), httpx.Response(200, text="<html>"),
                                      httpx.Response(200, json={"choices": []})])
def test_errors_raise_chat_model_error(response) -> None:
    with pytest.raises(ChatModelError):
        model_with(lambda r: response).complete([{"role": "user", "content": "hi"}])


def test_bad_tool_arguments() -> None:
    body = {"choices": [{"message": {"tool_calls": [{"function": {"name": "x", "arguments": "{oops"}}]}}]}
    with pytest.raises(ChatModelError, match="not valid JSON"):
        parse_completion(body)


def test_to_message_round_trip() -> None:
    msg = parse_completion(TOOL_BODY).to_message()
    assert msg["role"] == "assistant" and msg["content"] is None
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"message": "blouse bust 34"}


def test_scripted_model_replays_and_records() -> None:
    model = ScriptedChatModel([
        "Which garment?",
        ChatResponse(tool_calls=[ToolCall("parse_order", {"message": "kurta"})]),
        lambda msgs: f"you said {msgs[-1]['content']}",
    ])
    assert model.complete([{"role": "user", "content": "hi"}]).content == "Which garment?"
    assert model.complete([]).tool_calls[0].name == "parse_order"
    assert model.complete([{"role": "user", "content": "kurta"}]).content == "you said kurta"
    assert len(model.calls) == 3
    with pytest.raises(ChatModelError):
        model.complete([])


def test_scripted_model_default() -> None:
    model = ScriptedChatModel([], default="ok")
    assert model.complete([]).content == "ok"
