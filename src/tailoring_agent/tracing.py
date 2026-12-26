"""Per-turn traces: which graph nodes ran, which tools were called, and how long it all took.

Traces go to a JSONL file (one line per turn) so evaluation and debugging need nothing but the
file. LangSmith is optional: LangGraph reports runs to it on its own when ``LANGSMITH_TRACING``
and ``LANGSMITH_API_KEY`` are set; ``run_config`` adds the thread id as metadata so runs from one
chat can be grouped there.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol


@dataclass
class NodeSpan:
    node: str
    latency_ms: float


@dataclass
class TurnTrace:
    thread_id: str
    kind: str  # "message" or "approval"
    user_text: str | None
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
    nodes: list[NodeSpan] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    replies: list[str] = field(default_factory=list)
    awaiting_approval: bool = False
    order_id: str | None = None
    latency_ms: float = 0.0
    error: str | None = None

    @property
    def node_names(self) -> list[str]:
        return [n.node for n in self.nodes]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Tracer(Protocol):
    def record(self, trace: TurnTrace) -> None: ...


class NullTracer:
    def record(self, trace: TurnTrace) -> None:
        pass


class ListTracer:
    """Keeps traces in memory; used by tests and the eval runner."""

    def __init__(self) -> None:
        self.traces: list[TurnTrace] = []

    def record(self, trace: TurnTrace) -> None:
        self.traces.append(trace)


class JsonlTracer:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(self, trace: TurnTrace) -> None:
        line = json.dumps(trace.to_dict(), ensure_ascii=False, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def read_traces(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class Stopwatch:
    """Times consecutive steps: each ``lap`` returns ms since the previous one."""

    def __init__(self) -> None:
        self.start = self._last = time.perf_counter()

    def lap(self) -> float:
        now = time.perf_counter()
        ms, self._last = (now - self._last) * 1000, now
        return round(ms, 3)

    def total(self) -> float:
        return round((time.perf_counter() - self.start) * 1000, 3)


def langsmith_enabled() -> bool:
    return os.getenv("LANGSMITH_TRACING", os.getenv("LANGCHAIN_TRACING_V2", "")).lower() in ("1", "true", "yes")


def run_config(thread_id: str, kind: str = "message") -> dict[str, Any]:
    """Graph config for one run; the extra keys only matter when LangSmith tracing is on."""
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    if langsmith_enabled():
        config.update(run_name=f"tailoring-{kind}", tags=["tailoring-agent", kind],
                      metadata={"thread_id": thread_id})
    return config
