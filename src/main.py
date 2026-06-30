"""FastAPI entrypoint -- the "production" surface of this service.

The public Hugging Face Spaces demo runs the Streamlit UI directly against
`run_ticket()` for simplicity (one process, easy free-tier deploy). This
API is what you'd actually point a real helpdesk webhook at, and what the
tests in tests/test_graph.py exercise. Documenting and testing both is the
point: it shows the difference between "a demo" and "a service."
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException

from src.agents.runner import run_ticket
from src.schemas.models import TicketInput, TicketResult

app = FastAPI(
    title="Ticket Triage Agent",
    description="Multi-agent ticket classification, RAG-grounded drafting, and confidence-based routing.",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/tickets/process", response_model=TicketResult)
def process_ticket(ticket: TicketInput) -> TicketResult:
    try:
        return run_ticket(ticket)
    except Exception as exc:  # pragma: no cover - defensive, surfaced to caller
        raise HTTPException(status_code=500, detail=str(exc)) from exc
