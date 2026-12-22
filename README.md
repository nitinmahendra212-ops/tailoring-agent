# tailoring-agent

A LangGraph agent that takes tailoring orders over chat. The customer sends a reference photo and a
message ("want this blouse for my sister's wedding on the 15th, bust 34"), and the agent:

1. parses the message into a structured order draft
2. asks follow-up questions, one at a time, until the draft is complete
3. checks the reference design for near-copies of branded designs and suggests similar items
4. matches a boutique by speciality, capacity and distance
5. quotes a price range and a ready-by date
6. stops for human approval, and only then places the order

Tools are thin clients over the other projects in this portfolio (order-parser-llm,
design-similarity, fashion-recsys) with offline stubs, so the agent runs and is tested without
any of them deployed.

Status: in progress, see [ROADMAP.md](ROADMAP.md).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

## Layout

```
src/tailoring_agent/
  state.py        order draft, agent state, required-field logic
  tools/base.py   tool protocol and registry
  tools/pricing.py price and timeline estimator
tests/            pytest suite, no network or model needed
```

## Order draft

`OrderDraft` (`src/tailoring_agent/state.py`) is what the agent fills in over the conversation.
An order is ready to quote when it has a garment, a deadline, a location (for boutique matching)
and a way to get measurements: explicit numbers, "same as last order", or a measurement visit.
`missing_fields()` returns what is still needed, in the order the agent should ask for it.

## Tools

Each tool has a pydantic input and output model; `ToolRegistry` validates arguments, times the
call, and returns a `ToolResult` instead of raising, so a failing service shows up in the trace and
the agent can fall back or apologise rather than crash. `registry.specs()` gives OpenAI-style
function specs for models that support tool calling.

| Tool | Status | What it does |
|---|---|---|
| `estimate_price` | done | price range (INR) and ready-by date from garment rates, alteration items, quantity and boutique load; adds a 25% / 50% rush fee or reports the earliest feasible date |
| `match_boutique` | planned | speciality, capacity, distance, rating |
| `parse_order` | planned | order-parser-llm client, rule-based fallback |
| `check_design` | planned | design-similarity client |
| `recommend` | planned | fashion-recsys client |

## Results

Not run yet. The scripted-conversation evaluation will report task success, turns to completion,
tool-call accuracy and approval violations here.
