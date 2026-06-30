"""Pydantic schemas and shared types for the ticket-triage agent.

Every structured agent output (classification, draft) is a Pydantic model.
This is what makes the pipeline testable and what Ragas evaluation (added
later) plugs into without any glue code.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional, TypedDict

from pydantic import BaseModel, Field


class Category(str, Enum):
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    FEATURE_REQUEST = "feature_request"
    OTHER = "other"


class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class Decision(str, Enum):
    AUTO_RESOLVED = "auto_resolved"
    ESCALATED = "escalated"


class TicketInput(BaseModel):
    """A single incoming support ticket."""

    ticket_id: str
    subject: str
    body: str
    customer_email: Optional[str] = None


class ClassificationResult(BaseModel):
    """Structured output of the classifier agent."""

    category: Category
    priority: Priority
    reasoning: str = Field(description="One-sentence justification for the category and priority")


class RetrievedChunk(BaseModel):
    """A single knowledge-base excerpt returned by the RAG search."""

    text: str
    score: float


class DraftResponse(BaseModel):
    """Structured output of the draft/response agent."""

    answer: str
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


class TraceStep(BaseModel):
    """One step of the agent's execution, surfaced to the UI for transparency.

    This is what makes the Streamlit demo show *how* the agent decided
    something, not just the final answer -- the single most convincing
    thing in a 30-second interview demo.
    """

    node: str
    summary: str
    detail: Optional[str] = None


class TicketResult(BaseModel):
    """Final result returned by the graph to the API / UI caller."""

    ticket_id: str
    classification: ClassificationResult
    retrieved: list[RetrievedChunk]
    draft: DraftResponse
    decision: Decision
    trace: list[TraceStep]


class AgentState(TypedDict, total=False):
    """LangGraph state. Each node reads a subset of these keys and returns
    a partial dict that LangGraph merges back into the state."""

    ticket: TicketInput
    classification: ClassificationResult
    retrieved: list[RetrievedChunk]
    draft: DraftResponse
    decision: Decision
    trace: list[TraceStep]
