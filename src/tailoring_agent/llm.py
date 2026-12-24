"""Chat model interface.

``OpenAIChatModel`` talks to any OpenAI-compatible ``/chat/completions`` endpoint (OpenAI, vLLM,
Ollama, llama.cpp server). ``ScriptedChatModel`` replays fixed replies so the graph can be tested
without a network or a GPU.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

ChatMessage = dict[str, Any]


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = ""


@dataclass
class ChatResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0

    def to_message(self) -> ChatMessage:
        """Assistant message to append to the history before sending tool results back."""
        msg: ChatMessage = {"role": "assistant", "content": self.content or None}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
                for c in self.tool_calls
            ]
        return msg


class ChatModel(Protocol):
    def complete(self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, Any]] | None = None,
                 temperature: float = 0.0) -> ChatResponse: ...


class ChatModelError(RuntimeError):
    pass


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ChatModelError(f"tool arguments are not valid JSON: {raw[:200]!r}") from exc
    if not isinstance(value, dict):
        raise ChatModelError("tool arguments must be a JSON object")
    return value


def parse_completion(body: dict[str, Any]) -> ChatResponse:
    """Decode an OpenAI-style chat completion body."""
    try:
        message = body["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ChatModelError("response has no choices[0].message") from exc
    calls = [
        ToolCall(name=c["function"]["name"], arguments=_parse_arguments(c["function"].get("arguments")),
                 id=c.get("id", ""))
        for c in message.get("tool_calls") or []
    ]
    usage = body.get("usage") or {}
    return ChatResponse(content=message.get("content") or "", tool_calls=calls,
                        prompt_tokens=int(usage.get("prompt_tokens", 0)),
                        completion_tokens=int(usage.get("completion_tokens", 0)))


class OpenAIChatModel:
    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1", api_key: str | None = None,
                 timeout: float = 60.0, transport: httpx.BaseTransport | None = None) -> None:
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, headers=headers,
                                    transport=transport)

    @classmethod
    def from_env(cls) -> OpenAIChatModel:
        """Reads LLM_MODEL, LLM_BASE_URL and LLM_API_KEY (falls back to OPENAI_API_KEY)."""
        return cls(model=os.environ.get("LLM_MODEL", "gpt-4o-mini"),
                   base_url=os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"),
                   api_key=os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"))

    def complete(self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, Any]] | None = None,
                 temperature: float = 0.0) -> ChatResponse:
        payload: dict[str, Any] = {"model": self.model, "messages": list(messages), "temperature": temperature}
        if tools:
            payload["tools"] = list(tools)
        start = time.perf_counter()
        try:
            resp = self._client.post("/chat/completions", json=payload)
        except httpx.HTTPError as exc:
            raise ChatModelError(f"chat request failed: {exc}") from exc
        if resp.status_code != 200:
            raise ChatModelError(f"chat endpoint returned {resp.status_code}: {resp.text[:200]}")
        try:
            body = resp.json()
        except ValueError as exc:
            raise ChatModelError("chat endpoint returned non-JSON body") from exc
        out = parse_completion(body)
        out.latency_ms = round((time.perf_counter() - start) * 1000, 3)
        return out


Reply = ChatResponse | str | Callable[[Sequence[ChatMessage]], ChatResponse | str]


class ScriptedChatModel:
    """Returns the scripted replies in order; a callable reply can look at the messages.

    Every call is recorded in ``calls`` so tests can check what the model was shown.
    """

    def __init__(self, replies: Iterable[Reply], default: str | None = None) -> None:
        self.replies = list(replies)
        self.default = default
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, Any]] | None = None,
                 temperature: float = 0.0) -> ChatResponse:
        self.calls.append({"messages": [dict(m) for m in messages], "tools": list(tools or [])})
        if self.replies:
            reply = self.replies.pop(0)
        elif self.default is not None:
            reply = self.default
        else:
            raise ChatModelError("scripted model ran out of replies")
        if callable(reply):
            reply = reply(messages)
        return ChatResponse(content=reply) if isinstance(reply, str) else reply
