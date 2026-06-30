"""Streamlit demo UI.

Run from the project root with:
    streamlit run ui/streamlit_app.py

The point of this UI is not just "type a ticket, get an answer" -- it's
showing the agent's reasoning step by step (the trace panel) and a small
aggregate view (the metrics panel), so a recruiter who pastes one sample
ticket immediately sees the multi-agent pipeline, not a black box.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.graph import build_graph  # noqa: E402
from src.agents.llm_client import LLMClient  # noqa: E402
from src.agents.runner import run_ticket  # noqa: E402
from src.config import CONFIDENCE_AUTO_THRESHOLD, DEMO_MODE  # noqa: E402
from src.schemas.models import Decision, TicketInput  # noqa: E402

st.set_page_config(page_title="Ticket Triage Agent", page_icon="🎫", layout="centered")

SAMPLE_TICKETS_PATH = PROJECT_ROOT / "data" / "sample_tickets.json"


@st.cache_data
def load_sample_tickets() -> list[dict]:
    return json.loads(SAMPLE_TICKETS_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def _demo_metrics_graph():
    """A dedicated, forced-demo-mode graph just for the aggregate metrics
    panel below. This intentionally ignores the app-wide DEMO_MODE/.env
    setting: the "X auto-resolved" header is a decorative aggregate, not
    the interactive demo, so it has no business spending API quota or
    risking a rate limit on every single page load -- that was a real bug,
    not a hypothetical one (it's what caused the 429 you hit)."""
    return build_graph(llm_client=LLMClient(force_demo_mode=True))


@st.cache_data(show_spinner="Running sample tickets through the agent for the metrics panel...")
def compute_sample_metrics() -> dict:
    samples = load_sample_tickets()
    graph = _demo_metrics_graph()
    results = [run_ticket(TicketInput(**t), graph=graph) for t in samples]
    auto = sum(1 for r in results if r.decision == Decision.AUTO_RESOLVED)
    return {"total": len(results), "auto": auto, "escalated": len(results) - auto}


st.title("🎫 Ticket triage agent")
st.caption(
    "Multi-agent support automation: classify -> RAG-grounded draft -> "
    "confidence check -> auto-reply or escalate to a human."
)

if DEMO_MODE:
    st.info(
        "Running in **demo mode**: no live LLM call is made. Sample tickets replay a "
        "recorded agent trace, so this page works even if the LLM gateway is unreachable.",
        icon="ℹ️",
    )

metrics = compute_sample_metrics()
m1, m2, m3 = st.columns(3)
m1.metric("Sample tickets", metrics["total"])
m2.metric("Auto-resolved", metrics["auto"])
m3.metric("Escalated to human", metrics["escalated"])

st.divider()
st.subheader("Try a ticket")

samples = load_sample_tickets()

# Subject/body/ticket_id live in session_state as the single source of
# truth. We deliberately never pass `value=` to the widgets below: doing
# so alongside a `key=` raises an error, and recomputing a "default" value
# on every rerun is exactly what caused the fields to go blank after
# clicking "Process ticket" (that rerun has no sample button pressed, so
# the recomputed default was empty and silently overwrote what the user
# had just typed or picked).
st.session_state.setdefault("ticket_subject", "")
st.session_state.setdefault("ticket_body", "")
st.session_state.setdefault("ticket_id", "manual-ticket")

cols = st.columns(len(samples))
for col, sample in zip(cols, samples):
    if col.button(sample["subject"], use_container_width=True, key=f"sample_{sample['ticket_id']}"):
        st.session_state["ticket_subject"] = sample["subject"]
        st.session_state["ticket_body"] = sample["body"]
        st.session_state["ticket_id"] = sample["ticket_id"]

with st.form("ticket_form"):
    subject = st.text_input("Subject", key="ticket_subject")
    body = st.text_area("Body", key="ticket_body", height=120)
    submitted = st.form_submit_button("Process ticket", type="primary")

if submitted:
    if not subject.strip() or not body.strip():
        st.warning("Please fill in both subject and body.")
    else:
        ticket = TicketInput(ticket_id=st.session_state["ticket_id"], subject=subject, body=body)
        with st.spinner("Running the agent graph..."):
            result = run_ticket(ticket)

        st.subheader("Agent trace")
        for i, step in enumerate(result.trace, start=1):
            with st.expander(f"{i}. {step.node} -- {step.summary}", expanded=(i == len(result.trace))):
                if step.detail:
                    st.write(step.detail)

        st.subheader("Result")
        if result.decision == Decision.AUTO_RESOLVED:
            st.success(f"Auto-resolved (confidence {result.draft.confidence:.2f} >= {CONFIDENCE_AUTO_THRESHOLD})")
        else:
            st.warning(f"Escalated to a human (confidence {result.draft.confidence:.2f} < {CONFIDENCE_AUTO_THRESHOLD})")

        st.markdown(f"**Category:** {result.classification.category.value} | **Priority:** {result.classification.priority.value}")
        st.markdown("**Drafted reply:**")
        st.write(result.draft.answer)

        with st.expander("Retrieved knowledge-base context"):
            for chunk in result.retrieved:
                st.markdown(f"_score: {chunk.score:.2f}_")
                st.text(chunk.text)