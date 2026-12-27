"""Run the scripted conversations offline and write a results JSON.

    python scripts/run_eval.py
    python scripts/run_eval.py --conversations evals/conversations.yaml --out results/scripted_eval.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tailoring_agent.evaluation import evaluate, load_conversations


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conversations", type=Path, default=Path("evals/conversations.yaml"))
    ap.add_argument("--out", type=Path, default=Path("results/scripted_eval.json"))
    ap.add_argument("--details", action="store_true", help="also print per-conversation results")
    args = ap.parse_args()

    out = evaluate(load_conversations(args.conversations))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(out["conversations"] if args.details else out["summary"], indent=2, default=str))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
