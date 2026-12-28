"""Order parser backed by a chat model (any OpenAI-compatible endpoint).

Drop-in replacement for ``OrderParserTool`` (same name and schemas), used to evaluate the agent
with a real model in the loop. Bad output or a failed request falls back to the rules, and the
tool keeps token and latency counters for the eval report.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from typing import Any, ClassVar

from pydantic import BaseModel, ValidationError

from tailoring_agent import rules
from tailoring_agent.llm import ChatModel, ChatModelError
from tailoring_agent.state import GARMENTS
from tailoring_agent.tools.base import Tool
from tailoring_agent.tools.order_parser import ParseInput, ParseOutput, order_to_draft

SYSTEM_PROMPT = f"""You read tailoring orders sent to a boutique on WhatsApp, in English, Hindi or Telugu \
(often mixed and romanised). Reply with one JSON object and nothing else:
{{"garment": one of {list(GARMENTS)},
 "quantity": int (default 1),
 "measurements": [{{"name": "bust|waist|hip|shoulder|length|sleeve_length|sleeve_round|front_neck|back_neck|\
neck_round|armhole|...", "value": number, "unit": "in" or "cm"}}],
 "changes": [{{"action": "take_in|let_out|shorten|lengthen|add_lining|repair", "part": "whole|sleeve|waist|...", \
"amount": number or null, "unit": "in"|"cm"|null}}],
 "deadline": "YYYY-MM-DD" or null,
 "reference": {{"kind": "link|previous_order|photo", "detail": str or null}} or null,
 "notes": str or null}}
Only include what the message says. Resolve relative dates ("kal", "next friday") from the message date."""

_JSON_OBJECT = re.compile(r"\{.*\}", re.S)


def extract_json(text: str) -> dict[str, Any]:
    """First JSON object in ``text``, tolerating code fences and chatter around it."""
    text = re.sub(r"```(?:json)?", "", text)
    m = _JSON_OBJECT.search(text)
    if not m:
        raise ValueError("no JSON object in model output")
    value = json.loads(m.group(0))
    if not isinstance(value, dict):
        raise ValueError("model output is not a JSON object")
    return value


@dataclass
class Usage:
    calls: int = 0
    failures: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0

    def cost_usd(self, usd_per_m_in: float = 0.0, usd_per_m_out: float = 0.0) -> float:
        return (self.prompt_tokens * usd_per_m_in + self.completion_tokens * usd_per_m_out) / 1e6

    def to_dict(self) -> dict[str, Any]:
        return {"calls": self.calls, "failures": self.failures, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "mean_latency_ms": round(self.latency_ms / self.calls, 2) if self.calls else 0.0}


class LLMOrderParserTool(Tool[ParseInput, ParseOutput]):
    name: ClassVar[str] = "parse_order"
    description: ClassVar[str] = (
        "Extract garment, measurements, alterations, deadline and design reference from a customer's "
        "free-text message (English, Hindi or Telugu, often mixed)."
    )
    input_model: ClassVar[type[BaseModel]] = ParseInput
    output_model: ClassVar[type[BaseModel]] = ParseOutput

    def __init__(self, model: ChatModel, system_prompt: str = SYSTEM_PROMPT) -> None:
        self.model = model
        self.system_prompt = system_prompt
        self.usage = Usage()

    def _messages(self, args: ParseInput) -> list[dict[str, Any]]:
        day = args.message_date or date.today()
        user = f"Message date: {day.isoformat()} ({day.strftime('%A')})\nMessage: {args.message}"
        return [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": user}]

    def run(self, args: ParseInput) -> ParseOutput:
        self.usage.calls += 1
        try:
            resp = self.model.complete(self._messages(args))
            self.usage.prompt_tokens += resp.prompt_tokens
            self.usage.completion_tokens += resp.completion_tokens
            self.usage.latency_ms += resp.latency_ms
            draft = order_to_draft(extract_json(resp.content))
            return ParseOutput(draft=draft, source="service")
        except (ChatModelError, ValidationError, ValueError, KeyError, TypeError) as exc:
            self.usage.failures += 1
            order = rules.parse_message(args.message, args.message_date)
            return ParseOutput(draft=order_to_draft(order), source="fallback",
                               warning=f"model output unusable, used rules: {exc}")
