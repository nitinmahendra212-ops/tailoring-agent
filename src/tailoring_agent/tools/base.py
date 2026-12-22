"""Tool protocol and registry.

Every tool declares a pydantic input and output model. The registry validates arguments coming
from the model, times each call and turns exceptions into a failed ``ToolResult`` so a broken
tool never takes down the graph.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel, ValidationError

In = TypeVar("In", bound=BaseModel)
Out = TypeVar("Out", bound=BaseModel)


class ToolError(RuntimeError):
    """Raised by a tool for an expected failure (service down, bad input it cannot handle)."""


class Tool(Generic[In, Out]):
    """Base class for tools. Subclasses set the class attributes and implement ``run``."""

    name: ClassVar[str]
    description: ClassVar[str]
    input_model: ClassVar[type[BaseModel]]
    output_model: ClassVar[type[BaseModel]]

    def run(self, args: In) -> Out:  # pragma: no cover - abstract
        raise NotImplementedError

    def spec(self) -> dict[str, Any]:
        """Function-calling spec in the OpenAI tools format."""
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": schema},
        }


class ToolResult(BaseModel):
    name: str
    ok: bool
    output: dict[str, Any] | None = None
    error: str | None = None
    latency_ms: float
    arguments: dict[str, Any]


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool[Any, Any]] = ()) -> None:
        self._tools: dict[str, Tool[Any, Any]] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool[Any, Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def replace(self, tool: Tool[Any, Any]) -> None:
        """Swap in another implementation, e.g. an offline stub for a remote client."""
        self._tools[tool.name] = tool

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __getitem__(self, name: str) -> Tool[Any, Any]:
        return self._tools[name]

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self) -> list[dict[str, Any]]:
        return [self._tools[n].spec() for n in self.names]

    def call(self, name: str, arguments: dict[str, Any] | BaseModel) -> ToolResult:
        args_dict = arguments.model_dump(mode="json") if isinstance(arguments, BaseModel) else dict(arguments)
        start = time.perf_counter()

        def done(ok: bool, output: dict[str, Any] | None = None, error: str | None = None) -> ToolResult:
            return ToolResult(name=name, ok=ok, output=output, error=error, arguments=args_dict,
                              latency_ms=round((time.perf_counter() - start) * 1000, 3))

        tool = self._tools.get(name)
        if tool is None:
            return done(False, error=f"unknown tool: {name}")
        try:
            parsed = tool.input_model.model_validate(args_dict)
        except ValidationError as exc:
            return done(False, error=f"invalid arguments: {exc.error_count()} error(s): {exc.errors()[0]['msg']}")
        try:
            result = tool.run(parsed)
        except ToolError as exc:
            return done(False, error=str(exc))
        except Exception as exc:  # noqa: BLE001 - surface any tool crash as a failed call
            return done(False, error=f"{type(exc).__name__}: {exc}")
        if not isinstance(result, tool.output_model):
            return done(False, error=f"tool returned {type(result).__name__}, expected {tool.output_model.__name__}")
        return done(True, output=result.model_dump(mode="json"))
