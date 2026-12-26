import argparse
import io
from datetime import date

from tailoring_agent.agent import TailoringAgent
from tailoring_agent.cli import build_agent, chat_loop
from tailoring_agent.graph import AgentDeps
from tailoring_agent.tracing import read_traces


def scripted(lines: list[str]):
    it = iter(lines)

    def read(prompt: str) -> str:
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    return read


def run(lines: list[str], agent: TailoringAgent | None = None) -> str:
    agent = agent or TailoringAgent(AgentDeps(today=lambda: date(2026, 12, 23), place_order=lambda s: "ORD-9"))
    out = io.StringIO()
    chat_loop(agent, "t1", read=scripted(lines), out=out)
    return out.getvalue()


def test_order_through_cli() -> None:
    text = run(["saree fall by 2 jan, ameerpet", "", "yes", "/quit", "never read"])
    assert "Shall I place it?" in text and "[order placed: ORD-9]" in text


def test_commands(tmp_path) -> None:
    img = tmp_path / "x.jpg"
    img.write_bytes(b"\xff\xd8")
    text = run(["need a kurta", "/state", "/image nope.jpg", f"/image {img}", "/new"])
    assert '"garment": "kurta"' in text
    assert "no such file: nope.jpg" in text and f"attached {img}" in text and "new thread" in text


def test_build_agent_with_files(tmp_path) -> None:
    args = argparse.Namespace(profiles=tmp_path / "p.sqlite", sqlite=tmp_path / "c.sqlite",
                              trace=tmp_path / "t.jsonl", online=False)
    agent = build_agent(args)
    agent.send("x", "need a blouse")
    assert read_traces(tmp_path / "t.jsonl")[0]["thread_id"] == "x"
    again = build_agent(args)  # same sqlite file: the thread survives a restart
    assert again.state("x")["draft"].garment == "blouse"
