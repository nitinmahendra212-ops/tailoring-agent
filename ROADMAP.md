# Roadmap

Goal: a LangGraph agent for a tailoring order assistant. A customer sends a reference photo and a
message; the agent asks follow-up questions, calls tools (recommender, design similarity check,
order parser, boutique matching, price/timeline estimate), waits for human approval before placing
the order, remembers the conversation, is traced, and is evaluated on scripted conversations.

## Foundations
- [x] 1. Package scaffold (`src/tailoring_agent`, pyproject, ruff, pytest)
- [x] 2. CI workflow (ruff + pytest on every push)
- [ ] 3. Order draft and agent state models, required-field logic

## Tools
- [ ] 4. Tool protocol and registry: typed inputs/outputs, JSON schemas for function calling, timing and error capture
- [ ] 5. Price and timeline estimator: garment base rates, work items, rush fee, boutique load
- [ ] 6. Boutique matching stub: speciality, capacity, distance and rating scoring over a JSON catalogue
- [ ] 7. Order parser tool: HTTP client for order-parser-llm with a rule-based offline fallback
- [ ] 8. Design similarity tool: HTTP client for design-similarity `check_design` with an offline stub
- [ ] 9. Recommender tool: HTTP client for fashion-recsys with an offline stub

## Agent
- [ ] 10. Chat model interface: OpenAI-compatible client plus a scripted fake model for tests
- [ ] 11. Slot filling: detect missing fields and ask one focused follow-up question at a time
- [ ] 12. LangGraph graph: intake, parse, clarify, design check, match, quote, approval, place
- [ ] 13. Human approval step with interrupt/resume; an order is never placed without approval
- [ ] 14. Conversation memory: per-thread checkpointer (memory / SQLite) and a customer profile store
- [ ] 15. Tracing: per-turn JSONL trace of nodes, tool calls and latency; optional LangSmith

## Interfaces
- [ ] 16. CLI chat loop
- [ ] 17. FastAPI service: `/chat` with thread id and image upload, `/approve`

## Evaluation
- [ ] 18. Scripted conversation set (YAML, ~25 conversations: happy path, missing info, design conflict, rejection, mid-way changes)
- [ ] 19. Eval runner: task success, turns to completion, tool-call precision/recall, approval violations, results JSON
- [ ] 20. Real-model evaluation script, README architecture diagram and results
