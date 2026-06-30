"""The agent graph: classify -> retrieve + draft -> confidence check -> route.

This is the part an interviewer will look at first. Each node is a small,
testable function; LangGraph just handles state passing and the
conditional branch at the end. Every node also appends a TraceStep, which
is what the Streamlit UI uses to show the agent "thinking" step by step --
the single most convincing thing in a short demo.

`build_graph()` takes the LLM client as a parameter instead of reaching for
a module-level singleton. This is what lets the evaluation harness
(evaluation/run_eval.py) point the exact same graph at a separate set of
fixtures without monkeypatching anything.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.agents.llm_client import LLMClient
from src.agents.prompts import (
    CLASSIFIER_SYSTEM_PROMPT,
    DRAFT_SYSTEM_PROMPT,
    classifier_user_prompt,
    draft_user_prompt,
)
from src.config import CONFIDENCE_AUTO_THRESHOLD
from src.database.knowledge_base import get_knowledge_base
from src.schemas.models import (
    AgentState,
    ClassificationResult,
    Decision,
    DraftResponse,
    TraceStep,
)


def _make_classify_node(llm: LLMClient):
    def classify_node(state: AgentState) -> dict:
        ticket = state["ticket"]
        result = llm.structured_call(
            ticket_id=ticket.ticket_id,
            step="classification",
            system_prompt=CLASSIFIER_SYSTEM_PROMPT,
            user_prompt=classifier_user_prompt(ticket.subject, ticket.body),
            schema=ClassificationResult,
        )
        trace = state.get("trace", []) + [
            TraceStep(
                node="classify",
                summary=f"Category: {result.category.value}, priority: {result.priority.value}",
                detail=result.reasoning,
            )
        ]
        return {"classification": result, "trace": trace}

    return classify_node


def _make_retrieve_and_draft_node(llm: LLMClient):
    def retrieve_and_draft_node(state: AgentState) -> dict:
        ticket = state["ticket"]
        kb = get_knowledge_base()
        retrieved = kb.search(f"{ticket.subject} {ticket.body}", top_k=3)

        draft = llm.structured_call(
            ticket_id=ticket.ticket_id,
            step="draft",
            system_prompt=DRAFT_SYSTEM_PROMPT,
            user_prompt=draft_user_prompt(ticket.subject, ticket.body, [c.text for c in retrieved]),
            schema=DraftResponse,
        )

        trace = state.get("trace", []) + [
            TraceStep(
                node="retrieve_and_draft",
                summary=f"Retrieved {len(retrieved)} knowledge-base excerpt(s), drafted a reply",
                detail=f"Top match score: {retrieved[0].score:.2f}" if retrieved else "No matches found",
            )
        ]
        return {"retrieved": retrieved, "draft": draft, "trace": trace}

    return retrieve_and_draft_node


def route_on_confidence(state: AgentState) -> str:
    return "auto_resolve" if state["draft"].confidence >= CONFIDENCE_AUTO_THRESHOLD else "escalate"


def auto_resolve_node(state: AgentState) -> dict:
    trace = state.get("trace", []) + [
        TraceStep(
            node="auto_resolve",
            summary="Confidence above threshold -- sending the drafted reply automatically",
            detail=f"confidence={state['draft'].confidence:.2f} >= {CONFIDENCE_AUTO_THRESHOLD}",
        )
    ]
    return {"decision": Decision.AUTO_RESOLVED, "trace": trace}


def escalate_node(state: AgentState) -> dict:
    trace = state.get("trace", []) + [
        TraceStep(
            node="escalate",
            summary="Confidence below threshold -- routing to a human agent (human-in-the-loop)",
            detail=f"confidence={state['draft'].confidence:.2f} < {CONFIDENCE_AUTO_THRESHOLD}",
        )
    ]
    return {"decision": Decision.ESCALATED, "trace": trace}


def build_graph(llm_client: LLMClient | None = None):
    """Build and compile the graph.

    Pass `llm_client` to point the graph at a different LLMClient instance
    (e.g. one configured with a different fixtures file for evaluation).
    Defaults to a fresh LLMClient() using the app's normal config, exactly
    like before this function took a parameter.
    """
    llm = llm_client or LLMClient()

    graph = StateGraph(AgentState)
    graph.add_node("classify", _make_classify_node(llm))
    graph.add_node("retrieve_and_draft", _make_retrieve_and_draft_node(llm))
    graph.add_node("auto_resolve", auto_resolve_node)
    graph.add_node("escalate", escalate_node)

    graph.add_edge(START, "classify")
    graph.add_edge("classify", "retrieve_and_draft")
    graph.add_conditional_edges(
        "retrieve_and_draft",
        route_on_confidence,
        {"auto_resolve": "auto_resolve", "escalate": "escalate"},
    )
    graph.add_edge("auto_resolve", END)
    graph.add_edge("escalate", END)
    return graph.compile()


_compiled_graph = None


def get_graph():
    """Lazily compile the default (production-config) graph once per process."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph
