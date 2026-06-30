"""Tests run entirely in demo mode (no live LLM calls, no network) so they
work in CI without secrets. This is also exactly the safety net Ragas will
plug into later: same fixtures, same `run_ticket` entry point.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.agents.runner import run_ticket
from src.schemas.models import Decision, TicketInput

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _load_sample_tickets() -> list[dict]:
    return json.loads((DATA_DIR / "sample_tickets.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def sample_tickets() -> list[dict]:
    return _load_sample_tickets()


def test_graph_produces_a_full_trace(sample_tickets):
    ticket = TicketInput(**sample_tickets[0])
    result = run_ticket(ticket)

    node_names = [step.node for step in result.trace]
    assert node_names[0] == "classify"
    assert node_names[1] == "retrieve_and_draft"
    assert node_names[-1] in {"auto_resolve", "escalate"}


def test_high_confidence_ticket_is_auto_resolved(sample_tickets):
    # demo-1 is a clean billing match with a high-confidence fixture.
    ticket = TicketInput(**sample_tickets[0])
    result = run_ticket(ticket)
    assert result.decision == Decision.AUTO_RESOLVED
    assert result.draft.confidence >= 0.75


def test_out_of_scope_ticket_is_escalated(sample_tickets):
    # demo-3 asks about an integration the knowledge base doesn't cover.
    ticket = next(t for t in sample_tickets if t["ticket_id"] == "demo-3")
    result = run_ticket(TicketInput(**ticket))
    assert result.decision == Decision.ESCALATED
    assert result.draft.confidence < 0.75


def test_retrieval_returns_scored_chunks(sample_tickets):
    ticket = TicketInput(**sample_tickets[0])
    result = run_ticket(ticket)
    assert len(result.retrieved) > 0
    assert all(0.0 <= chunk.score <= 1.0 + 1e-6 for chunk in result.retrieved)


def test_all_sample_tickets_run_without_error(sample_tickets):
    for raw in sample_tickets:
        result = run_ticket(TicketInput(**raw))
        assert result.decision in {Decision.AUTO_RESOLVED, Decision.ESCALATED}
