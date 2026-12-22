from typing import ClassVar

import pytest
from pydantic import BaseModel, Field

from tailoring_agent.tools import Tool, ToolError, ToolRegistry


class EchoIn(BaseModel):
    text: str = Field(description="Text to echo")
    times: int = Field(default=1, ge=1, le=5)


class EchoOut(BaseModel):
    text: str


class Echo(Tool[EchoIn, EchoOut]):
    name: ClassVar[str] = "echo"
    description: ClassVar[str] = "Repeat text."
    input_model: ClassVar[type[BaseModel]] = EchoIn
    output_model: ClassVar[type[BaseModel]] = EchoOut

    def run(self, args: EchoIn) -> EchoOut:
        if args.text == "down":
            raise ToolError("service unavailable")
        if args.text == "crash":
            raise KeyError("boom")
        if args.text == "wrong":
            return EchoIn(text="x")  # type: ignore[return-value]
        return EchoOut(text=args.text * args.times)


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry([Echo()])


def test_successful_call(registry) -> None:
    result = registry.call("echo", {"text": "ab", "times": 2})
    assert result.ok and result.output == {"text": "abab"}
    assert result.arguments == {"text": "ab", "times": 2}
    assert result.latency_ms >= 0


def test_accepts_model_arguments(registry) -> None:
    assert registry.call("echo", EchoIn(text="hi")).output == {"text": "hi"}


@pytest.mark.parametrize(
    "name, args, fragment",
    [
        ("nope", {}, "unknown tool"),
        ("echo", {"times": 2}, "invalid arguments"),
        ("echo", {"text": "a", "times": 9}, "invalid arguments"),
        ("echo", {"text": "down"}, "service unavailable"),
        ("echo", {"text": "crash"}, "KeyError"),
        ("echo", {"text": "wrong"}, "expected EchoOut"),
    ],
)
def test_failures_become_results(registry, name, args, fragment) -> None:
    result = registry.call(name, args)
    assert not result.ok and result.output is None
    assert fragment in result.error


def test_specs_and_registration(registry) -> None:
    spec = registry.specs()[0]
    assert spec["function"]["name"] == "echo"
    assert spec["function"]["parameters"]["required"] == ["text"]
    assert "echo" in registry and registry.names == ["echo"]
    with pytest.raises(ValueError):
        registry.register(Echo())
    registry.replace(Echo())
    assert registry.names == ["echo"]
