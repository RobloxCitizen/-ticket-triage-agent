"""High-level entry point used by both the FastAPI app and the Streamlit UI.

Keeping this as a single function means the API and the UI can never
drift apart in how they call the graph.
"""
from __future__ import annotations

from src.agents.graph import get_graph
from src.schemas.models import TicketInput, TicketResult


def run_ticket(ticket: TicketInput, graph=None) -> TicketResult:
    """Run one ticket through the agent graph.

    `graph` defaults to the shared production graph. The evaluation harness
    passes its own graph (built against a different LLMClient/fixtures)
    instead, so it can run many tickets without recompiling the graph each
    time.
    """
    graph = graph or get_graph()
    final_state = graph.invoke({"ticket": ticket, "trace": []})
    return TicketResult(
        ticket_id=ticket.ticket_id,
        classification=final_state["classification"],
        retrieved=final_state["retrieved"],
        draft=final_state["draft"],
        decision=final_state["decision"],
        trace=final_state["trace"],
    )
