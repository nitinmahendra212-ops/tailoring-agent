"""Chat with the agent in a terminal.

    python -m tailoring_agent.cli
    python -m tailoring_agent.cli --customer c1 --sqlite data/chat.sqlite --trace traces/cli.jsonl

Commands: /image <path> attaches a photo to the next message, /state prints the draft,
/new starts a new thread, /quit exits.
"""

from __future__ import annotations

import argparse
import json
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from tailoring_agent.agent import TailoringAgent
from tailoring_agent.graph import AgentDeps, default_registry
from tailoring_agent.memory import ProfileStore, make_checkpointer
from tailoring_agent.tracing import JsonlTracer

PROMPT = "you> "


def build_agent(args: argparse.Namespace) -> TailoringAgent:
    profiles = ProfileStore(args.profiles) if args.profiles else None
    deps = AgentDeps(registry=default_registry(offline=not args.online), profiles=profiles)
    checkpointer = make_checkpointer("sqlite", args.sqlite) if args.sqlite else make_checkpointer("memory")
    tracer = JsonlTracer(args.trace) if args.trace else None
    return TailoringAgent(deps, checkpointer=checkpointer, tracer=tracer)


def chat_loop(agent: TailoringAgent, thread_id: str, customer_id: str | None = None,
              read: Callable[[str], str] = input, out: TextIO | None = None) -> str:
    """Run until /quit or end of input. Returns the last thread id."""
    import sys

    out = out or sys.stdout

    def say(text: str) -> None:
        print(text, file=out, flush=True)

    image: str | None = None
    say(f"thread {thread_id}. Describe your order; /quit to exit.")
    while True:
        try:
            text = read(PROMPT).strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text in ("/quit", "/exit"):
            break
        if text == "/new":
            thread_id, image = uuid.uuid4().hex[:8], None
            say(f"new thread {thread_id}")
            continue
        if text == "/state":
            draft = agent.state(thread_id).get("draft")
            say(json.dumps(draft.model_dump(mode="json") if draft else {}, indent=2, ensure_ascii=False))
            continue
        if text.startswith("/image"):
            path = text[len("/image"):].strip()
            if not path or not Path(path).is_file():
                say(f"no such file: {path or '(empty)'}")
            else:
                image = path
                say(f"attached {path}; it goes with your next message")
            continue
        res = agent.send(thread_id, text, image_path=image, customer_id=customer_id)
        image = None
        for reply in res.replies:
            say(f"agent> {reply}")
        if res.order_id:
            say(f"[order placed: {res.order_id}]")
    return thread_id


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thread", default=None, help="resume a thread (needs --sqlite to survive restarts)")
    ap.add_argument("--customer", default=None, help="customer id for the profile store")
    ap.add_argument("--sqlite", type=Path, default=None, help="checkpoint file; in-memory if not set")
    ap.add_argument("--profiles", type=Path, default=None, help="customer profile SQLite file")
    ap.add_argument("--trace", type=Path, default=None, help="append per-turn traces to this JSONL file")
    ap.add_argument("--online", action="store_true", help="call the other services (URLs from env)")
    args = ap.parse_args(argv)
    chat_loop(build_agent(args), args.thread or uuid.uuid4().hex[:8], customer_id=args.customer)


if __name__ == "__main__":
    main()
