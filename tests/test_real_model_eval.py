import json
import re
import runpy
from datetime import date
from pathlib import Path

import pytest

from tailoring_agent import rules
from tailoring_agent.llm import ChatResponse, ScriptedChatModel

ROOT = Path(__file__).parent.parent


class _Repeat(ScriptedChatModel):
    def __init__(self, fn) -> None:
        super().__init__([])
        self.fn = fn

    def complete(self, messages, tools=None, temperature=0.0):
        self.calls.append({"messages": list(messages)})
        return self.fn(messages)


def rules_model() -> _Repeat:
    """Model that answers with the rule parser's output, so results should match the offline run."""

    def reply(messages):
        user = messages[-1]["content"]
        day = date.fromisoformat(re.search(r"\d{4}-\d{2}-\d{2}", user).group(0))
        message = user.split("Message: ", 1)[1]
        order = rules.parse_message(message, day)
        return ChatResponse(content="```json\n" + json.dumps(order) + "\n```", prompt_tokens=200, completion_tokens=30)

    return _Repeat(reply)


def test_real_model_script_with_rules_equivalent_model() -> None:
    run = runpy.run_path(str(ROOT / "scripts" / "eval_real_model.py"))["run"]
    model = rules_model()
    report = run(ROOT / "evals" / "conversations.yaml", "llm", model=model, usd_per_m_in=1.0, usd_per_m_out=2.0)
    assert report["summary"]["n"] == report["rules_baseline"]["n"] == 25
    assert report["delta_task_success"] == 0.0
    assert report["summary"]["approval_violations"] == 0
    assert report["usage"]["calls"] == len(model.calls) > 0 and report["usage"]["failures"] == 0
    assert report["usage"]["cost_usd"] == pytest.approx(len(model.calls) * (200 * 1 + 30 * 2) / 1e6)


def test_service_mode_needs_url(monkeypatch) -> None:
    monkeypatch.delenv("ORDER_PARSER_URL", raising=False)
    run = runpy.run_path(str(ROOT / "scripts" / "eval_real_model.py"))["run"]
    with pytest.raises(SystemExit):
        run(ROOT / "evals" / "conversations.yaml", "service")
