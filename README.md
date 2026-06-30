---
title: Ticket Triage Agent
emoji: 🎫
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---
# Ticket triage agent

> Multi-agent support-ticket automation: classify -> retrieve context (RAG) -> draft a reply -> route to auto-send or escalate to a human.

**Live demo:** _add your Hugging Face Spaces link here once deployed_
**Demo video:** _add a 60-90s screen recording here as a fallback for when the Space is asleep_

## The problem this solves

A large share of inbound support tickets are repeat questions a knowledge base already answers. This agent reads an incoming ticket, classifies it, pulls the relevant knowledge-base context, drafts a reply, and only sends it automatically when it's actually confident -- otherwise it hands the ticket to a human with the draft and its reasoning attached. The same graph shape (classify -> retrieve/act -> confidence check -> route) generalises directly to other business-process-automation tasks: invoice triage, lead routing, marketplace listing checks.

## Architecture

```mermaid
flowchart TD
    A[Incoming ticket] --> B[Classifier agent\ncategory + priority]
    B --> C[RAG + draft agent\nQdrant search -> LLM draft]
    C --> D{Confidence check}
    D -->|>= threshold| E[Auto-resolve\nsend reply]
    D -->|< threshold| F[Escalate\nhuman-in-the-loop]
```

**Why these choices:**

- **LangGraph** for orchestration: explicit state machine with a conditional edge, not a hidden agent loop -- the routing logic is auditable.
- **Qdrant in local/embedded mode**, not a cloud cluster: for a knowledge base this size, a network hop adds latency and an external dependency for no benefit. Qdrant Cloud's free tier also auto-suspends clusters after a week of inactivity, which is exactly wrong for a portfolio demo someone might open months from now. Point `QDRANT_URL` at a managed cluster later; the code doesn't change.
- **Hashing-based embeddings by default**, not a downloaded model: keeps the install fast and dependency-light. `EMBEDDING_BACKEND=sentence-transformers` flips to real semantic embeddings later -- the vector dimension (384) already matches `all-MiniLM-L6-v2`, so no schema migration.
- **OpenAI-compatible LLM client**: works against AIHubMix, Gemini (via its OpenAI-compatible endpoint), or any other OpenAI-compatible gateway with a one-line `.env` change, never a code change.
- **Demo mode**: if no API key is configured (or `DEMO_MODE=true`), the LLM client replays recorded fixtures instead of calling the network. The public demo keeps working even if the LLM gateway is down, rate-limited, or blocked in a given region.

## Evaluation & observability

**Implemented:** `evaluation/` holds an 18-ticket labelled eval set (`eval_dataset.json`) covering all 5 categories and both routing outcomes (10 expected to auto-resolve, 8 expected to escalate -- the latter are realistic out-of-scope requests like GDPR deletion, custom contract terms, or a raw stack trace, deliberately not covered by the FAQ).

```bash
python evaluation/run_eval.py          # business metrics, offline, free, deterministic
python evaluation/run_eval.py --live   # + real LLM calls + Ragas LLM-judge metrics
```

The default run computes classification/decision-routing accuracy and retrieval hit-rate@3 against recorded fixtures (a CI-friendly regression check -- also runs as a quality gate in `tests/test_eval_business_metrics.py`, no secrets needed). `--live` additionally runs the graph against whichever LLM gateway is configured in `.env` and scores it with Ragas (Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall), an LLM judge pointed at that same gateway. Results land in `evaluation/results/*.md`.

`--live` needs `pip install ragas sentence-transformers "langchain-community<0.4"` -- the version pin matters: the latest langchain-community removed a module ragas 0.4.3 still imports directly, so installing without the pin breaks on import. See `requirements.txt` for the verified-working versions.

**Still planned:** Langfuse tracing on every agent call, with representative trace screenshots checked into `docs/` so the evidence survives the free tier's retention window.

## Project structure

```
ticket-triage-agent/
├── .github/workflows/ci.yml   # runs pytest on every push
├── data/
│   ├── faq_kb.json            # demo knowledge base (fictional SaaS product)
│   ├── sample_tickets.json    # sample tickets used by the UI and tests
│   └── demo_fixtures.json     # cached LLM responses for demo mode
├── evaluation/
│   ├── eval_dataset.json      # 18 labelled tickets (category/priority/decision/relevant FAQ)
│   ├── eval_fixtures.json     # demo-mode LLM responses for the eval set
│   ├── run_eval.py            # business metrics (offline) + Ragas (--live)
│   └── results/*.md           # generated reports
├── src/
│   ├── agents/
│   │   ├── graph.py           # the LangGraph state machine (LLM client injected)
│   │   ├── llm_client.py      # OpenAI-compatible client + demo-mode replay
│   │   ├── prompts.py
│   │   └── runner.py          # single entry point used by API and UI
│   ├── database/
│   │   ├── embeddings.py      # pluggable embedding backends
│   │   └── knowledge_base.py  # local/embedded Qdrant wrapper
│   ├── schemas/models.py      # Pydantic schemas + LangGraph state
│   ├── config.py              # all configuration, env-driven
│   └── main.py                # FastAPI entrypoint (the "production" surface)
├── ui/streamlit_app.py        # the public demo UI
├── tests/                     # all run fully offline, no secrets needed
│   ├── test_graph.py
│   ├── test_ui.py             # Streamlit AppTest, scripted clicks
│   └── test_eval_business_metrics.py
├── Dockerfile
└── requirements.txt           # only packages actually imported, versions pinned
```

## Running locally

```bash
python -m venv .venv
. .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # fill in LLM_API_KEY, or leave empty for demo mode
```

**Streamlit demo:**

```bash
streamlit run ui/streamlit_app.py
```

**FastAPI service:**

```bash
PYTHONPATH=. uvicorn src.main:app --reload
# then: curl -X POST localhost:8000/tickets/process -H "Content-Type: application/json" \
#   -d '{"ticket_id":"t1","subject":"...","body":"..."}'
```

**Tests** (fully offline, run in demo mode regardless of `.env`):

```bash
PYTHONPATH=. pytest tests/ -v
```

## Deploying to Hugging Face Spaces

1. Create a new Space, SDK = Docker.
2. Push this repo to it (or connect the GitHub repo).
3. Settings -> Variables and secrets -> add `LLM_API_KEY` (leave unset to run the public demo in demo mode).
4. The `Dockerfile` reads `$PORT` automatically; no changes needed.

## Tech stack

| Layer | Choice |
| --- | --- |
| Orchestration | LangGraph |
| LLM gateway | Any OpenAI-compatible endpoint (AIHubMix, Gemini, etc. -- set in `.env`) |
| Vector store | Qdrant (local/embedded by default) |
| Embeddings | scikit-learn `HashingVectorizer` (default) / sentence-transformers (optional) |
| API | FastAPI |
| Demo UI | Streamlit |
| Schemas | Pydantic |
| Eval | Ragas (`evaluation/run_eval.py --live`) + offline business-metrics gate |
| Tracing (planned) | Langfuse |

## Status / roadmap

This is the working skeleton: graph, schemas, local RAG, FastAPI, Streamlit UI, an 18-ticket eval harness (business metrics + Ragas), tests -- all running in demo mode with zero external dependencies. Still to do:

- [ ] Expand `data/faq_kb.json` beyond the 12 seed entries
- [ ] Wire in Langfuse tracing + check screenshots into `docs/`
- [ ] Run `evaluation/run_eval.py --live` once you have API budget, record the real numbers in this README
- [ ] Deploy to Hugging Face Spaces, add the live link above
- [ ] Record the fallback demo video
