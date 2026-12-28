"""Run the scripted conversations with a real order parser in the loop and write a results JSON.

The rest of the agent stays offline (catalogue, pricing, canned design checks), so differences
against the rule-based run come from parsing only.

    # chat model on an OpenAI-compatible endpoint (OpenAI, vLLM serving the LoRA adapter, Ollama)
    LLM_MODEL=gpt-4o-mini OPENAI_API_KEY=... python scripts/eval_real_model.py --parser llm \\
        --usd-per-m-in 0.15 --usd-per-m-out 0.6
    LLM_BASE_URL=http://localhost:8001/v1 LLM_MODEL=orderparser python scripts/eval_real_model.py --parser llm

    # order-parser-llm's FastAPI service
    ORDER_PARSER_URL=http://localhost:8000 python scripts/eval_real_model.py --parser service
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from tailoring_agent.evaluation import default_agent_factory, evaluate, load_conversations
from tailoring_agent.llm import ChatModel, OpenAIChatModel
from tailoring_agent.tools.llm_parser import LLMOrderParserTool
from tailoring_agent.tools.order_parser import ENV_URL, OrderParserTool


def run(conversations: Path, parser: str, model: ChatModel | None = None, usd_per_m_in: float = 0.0,
        usd_per_m_out: float = 0.0) -> dict[str, Any]:
    cset = load_conversations(conversations)
    baseline = evaluate(cset)["summary"]
    report: dict[str, Any] = {"parser": parser, "conversations": str(conversations), "rules_baseline": baseline}
    if parser == "llm":
        tool = LLMOrderParserTool(model or OpenAIChatModel.from_env())
        out = evaluate(cset, default_agent_factory(tool))
        usage = tool.usage.to_dict()
        usage["cost_usd"] = round(tool.usage.cost_usd(usd_per_m_in, usd_per_m_out), 6)
        report.update(model=getattr(tool.model, "model", type(tool.model).__name__), usage=usage)
    elif parser == "service":
        service = OrderParserTool.from_env()
        if service.client is None:
            raise SystemExit(f"set {ENV_URL} to the order-parser-llm URL")
        out = evaluate(cset, default_agent_factory(service))
        report["service_url"] = os.environ[ENV_URL]
    else:
        raise SystemExit(f"unknown parser {parser}")
    report["summary"] = out["summary"]
    report["delta_task_success"] = round(out["summary"]["task_success"] - baseline["task_success"], 4)
    report["failures"] = [c for c in out["conversations"] if not (c["success"] and c["checks_ok"])]
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parser", choices=["llm", "service"], default="llm")
    ap.add_argument("--conversations", type=Path, default=Path("evals/conversations.yaml"))
    ap.add_argument("--out", type=Path, default=None, help="default: results/real_model_eval_<parser>.json")
    ap.add_argument("--usd-per-m-in", type=float, default=0.0, help="price per 1M prompt tokens")
    ap.add_argument("--usd-per-m-out", type=float, default=0.0, help="price per 1M completion tokens")
    args = ap.parse_args()

    report = run(args.conversations, args.parser, usd_per_m_in=args.usd_per_m_in, usd_per_m_out=args.usd_per_m_out)
    out = args.out or Path(f"results/real_model_eval_{args.parser}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    brief = {k: report[k] for k in ("parser", "summary", "delta_task_success") if k in report}
    if "usage" in report:
        brief["usage"] = report["usage"]
    print(json.dumps(brief, indent=2, default=str))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
