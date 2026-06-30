"""Prompt templates for each agent node.

Kept separate from graph.py so prompts can be iterated on (and eventually
tracked as Langfuse prompt versions) without touching graph wiring.
"""
from __future__ import annotations

CLASSIFIER_SYSTEM_PROMPT = (
    "You are a support-ticket classifier for a B2B SaaS analytics product called Pulseboard. "
    "Given a ticket, decide its category and priority.\n"
    "Categories: billing, technical, account, feature_request, other.\n"
    "Priorities: low, medium, high, urgent.\n"
    'Respond with JSON only: {"category": "...", "priority": "...", "reasoning": "..."}'
)

DRAFT_SYSTEM_PROMPT = (
    "You are a support agent drafting a reply using ONLY the provided knowledge-base "
    "excerpts. If the excerpts don't actually answer the question, say so honestly in the "
    "answer and lower your confidence score -- never invent a policy or feature that isn't "
    "in the excerpts.\n"
    'Respond with JSON only: {"answer": "...", "confidence": <float 0-1>, "reasoning": "..."}'
)


def classifier_user_prompt(subject: str, body: str) -> str:
    return f"Subject: {subject}\n\nBody:\n{body}"


def draft_user_prompt(subject: str, body: str, context_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(context_chunks) if context_chunks else "(no relevant knowledge-base excerpt found)"
    return (
        f"Ticket subject: {subject}\nTicket body:\n{body}\n\n"
        f"Knowledge base excerpts:\n{context}"
    )
