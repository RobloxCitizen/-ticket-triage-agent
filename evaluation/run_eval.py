"""Evaluation harness for the ticket-triage agent.

Two layers, run separately on purpose:

1. Business metrics -- ALWAYS run, fully offline, free, deterministic.
   Classification accuracy, decision-routing accuracy, and retrieval
   hit-rate@3, computed against evaluation/eval_fixtures.json (the same
   demo-mode mechanism the public Streamlit/FastAPI demo uses). This is
   also exercised by tests/test_eval_business_metrics.py as a CI quality
   gate -- but note it mostly checks that routing/retrieval logic hasn't
   regressed, since the fixtures were hand-written to be "correct"; it does
   NOT measure how good the actual LLM is at classifying tickets.

2. Ragas metrics -- opt-in via `--live`, needs LLM_API_KEY and costs a
   small amount of real API usage. Runs the graph against the live
   gateway (no fixtures), so this DOES measure real LLM + retrieval
   quality: Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall,
   judged by an LLM pointed at whichever gateway is configured in .env (AIHubMix, Gemini, etc.) -- the same one the app uses.

Usage:
    python evaluation/run_eval.py            # business metrics only, free
    python evaluation/run_eval.py --live      # also runs Ragas (costs a little)

`--live` needs two extra installs not in the base requirements.txt:
    pip install ragas sentence-transformers "langchain-community<0.4"
(the langchain-community pin matters -- see requirements.txt comment for why)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.graph import build_graph  # noqa: E402
from src.agents.llm_client import LLMClient  # noqa: E402
from src.agents.runner import run_ticket  # noqa: E402
from src.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL  # noqa: E402
from src.schemas.models import TicketInput  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVAL_DIR / "eval_dataset.json"
FIXTURES_PATH = EVAL_DIR / "eval_fixtures.json"
RESULTS_DIR = EVAL_DIR / "results"


def load_dataset() -> list[dict]:
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def run_predictions(*, force_demo_mode: bool) -> list[dict]:
    """Run every eval ticket through the graph, bundling predictions with ground truth."""
    llm = LLMClient(fixtures_path=FIXTURES_PATH, force_demo_mode=force_demo_mode)
    graph = build_graph(llm_client=llm)

    rows = []
    for item in load_dataset():
        ticket = TicketInput(ticket_id=item["ticket_id"], subject=item["subject"], body=item["body"])
        result = run_ticket(ticket, graph=graph)
        rows.append(
            {
                **item,
                "predicted_category": result.classification.category.value,
                "predicted_priority": result.classification.priority.value,
                "predicted_decision": result.decision.value,
                "answer": result.draft.answer,
                "confidence": result.draft.confidence,
                "retrieved_contexts": [c.text for c in result.retrieved],
            }
        )
    return rows


def compute_business_metrics(rows: list[dict]) -> dict:
    n = len(rows)
    category_correct = sum(1 for r in rows if r["predicted_category"] == r["expected_category"])
    priority_correct = sum(1 for r in rows if r["predicted_priority"] == r["expected_priority"])
    decision_correct = sum(1 for r in rows if r["predicted_decision"] == r["expected_decision"])

    retrieval_rows = [r for r in rows if r["relevant_faq_question"]]
    hits = sum(
        1
        for r in retrieval_rows
        if any(r["relevant_faq_question"] in ctx for ctx in r["retrieved_contexts"])
    )

    return {
        "n_tickets": n,
        "category_accuracy": category_correct / n,
        "priority_accuracy": priority_correct / n,
        "decision_accuracy": decision_correct / n,
        "retrieval_hit_rate_at_3": hits / len(retrieval_rows) if retrieval_rows else float("nan"),
        "n_retrieval_eval_tickets": len(retrieval_rows),
    }


def write_business_report(rows: list[dict], metrics: dict, *, filename: str, mode_label: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename

    lines = [
        "# Business metrics",
        "",
        f"_Mode: {mode_label}_",
        "",
        f"- Tickets evaluated: {metrics['n_tickets']}",
        f"- Category accuracy: {metrics['category_accuracy']:.0%}",
        f"- Priority accuracy: {metrics['priority_accuracy']:.0%}",
        f"- Decision-routing accuracy: {metrics['decision_accuracy']:.0%}",
        f"- Retrieval hit-rate@3: {metrics['retrieval_hit_rate_at_3']:.0%} "
        f"(over {metrics['n_retrieval_eval_tickets']} tickets with a known relevant FAQ entry)",
        "",
        "| ticket_id | category | priority | decision | confidence |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        cat_mark = "OK" if r["predicted_category"] == r["expected_category"] else f"MISMATCH (expected {r['expected_category']})"
        dec_mark = "OK" if r["predicted_decision"] == r["expected_decision"] else f"MISMATCH (expected {r['expected_decision']})"
        lines.append(
            f"| {r['ticket_id']} | {cat_mark} | {r['predicted_priority']} | {dec_mark} | {r['confidence']:.2f} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _safe_mean(values: list[float]) -> float:
    clean = [v for v in values if not math.isnan(v)]
    return sum(clean) / len(clean) if clean else float("nan")


def run_ragas_eval(rows: list[dict]) -> dict:
    """Run Ragas LLM-judge metrics against the live LLM gateway configured in .env.

    Verified against ragas==0.4.3's actual API (see requirements.txt for the
    langchain-community pin this needs). Faithfulness can legitimately
    return NaN for answers with no extractable factual statements (e.g. a
    pure "I don't know, escalating" reply) -- that's expected for the
    out-of-scope tickets in this eval set, and _safe_mean() ignores NaNs
    rather than letting one ticket poison the whole average.
    """
    from openai import OpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    if not LLM_API_KEY:
        raise SystemExit("--live requires LLM_API_KEY to be set (see .env.example).")

    client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    judge_llm = llm_factory(model=LLM_MODEL, provider="openai", client=client)
    embeddings = HuggingFaceEmbeddings(model="all-MiniLM-L6-v2")

    faithfulness = Faithfulness(llm=judge_llm)
    answer_relevancy = AnswerRelevancy(llm=judge_llm, embeddings=embeddings)
    context_precision = ContextPrecision(llm=judge_llm)
    context_recall = ContextRecall(llm=judge_llm)

    scores: dict[str, list[float]] = {"faithfulness": [], "answer_relevancy": [], "context_precision": [], "context_recall": []}
    for r in rows:
        contexts = r["retrieved_contexts"] or ["(no relevant context found)"]
        scores["faithfulness"].append(
            faithfulness.score(user_input=r["subject"], response=r["answer"], retrieved_contexts=contexts).value
        )
        scores["answer_relevancy"].append(
            answer_relevancy.score(user_input=r["subject"], response=r["answer"]).value
        )
        scores["context_precision"].append(
            context_precision.score(
                user_input=r["subject"], reference=r["reference_answer"], retrieved_contexts=contexts
            ).value
        )
        scores["context_recall"].append(
            context_recall.score(
                user_input=r["subject"], retrieved_contexts=contexts, reference=r["reference_answer"]
            ).value
        )

    return {metric: _safe_mean(values) for metric, values in scores.items()}


def write_ragas_report(ragas_metrics: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "ragas_metrics.md"
    lines = ["# Ragas metrics (LLM-judge, live run)", ""]
    for metric, value in ragas_metrics.items():
        lines.append(f"- **{metric}**: {value:.2f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the ticket-triage agent.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Also run against the real LLM gateway + Ragas LLM-judge metrics (costs a small amount of API usage).",
    )
    args = parser.parse_args()

    if args.live and not LLM_API_KEY:
        raise SystemExit("--live requires LLM_API_KEY to be set in .env (see .env.example).")

    print("Running business metrics in demo mode (offline, free, deterministic)...")
    demo_rows = run_predictions(force_demo_mode=True)
    demo_metrics = compute_business_metrics(demo_rows)
    demo_report = write_business_report(
        demo_rows,
        demo_metrics,
        filename="business_metrics_demo_mode.md",
        mode_label="demo mode (recorded fixtures) -- a regression check on routing/retrieval logic, not a measure of LLM quality",
    )
    _print_metrics(demo_metrics)
    print(f"  report written to {demo_report.relative_to(PROJECT_ROOT)}")

    if args.live:
        print("\nRunning against the live LLM gateway (real LLM calls)...")
        live_rows = run_predictions(force_demo_mode=False)
        live_metrics = compute_business_metrics(live_rows)
        live_report = write_business_report(
            live_rows,
            live_metrics,
            filename="business_metrics_live.md",
            mode_label="live gateway -- real measure of LLM classification/routing quality",
        )
        _print_metrics(live_metrics)
        print(f"  report written to {live_report.relative_to(PROJECT_ROOT)}")

        print("\nRunning Ragas LLM-judge metrics (this costs a small amount of API usage)...")
        ragas_metrics = run_ragas_eval(live_rows)
        ragas_report = write_ragas_report(ragas_metrics)
        for metric, value in ragas_metrics.items():
            print(f"  {metric}: {value:.2f}")
        print(f"  report written to {ragas_report.relative_to(PROJECT_ROOT)}")


def _print_metrics(metrics: dict) -> None:
    print(f"  category accuracy:        {metrics['category_accuracy']:.0%}")
    print(f"  priority accuracy:        {metrics['priority_accuracy']:.0%}")
    print(f"  decision-routing accuracy: {metrics['decision_accuracy']:.0%}")
    print(f"  retrieval hit-rate@3:      {metrics['retrieval_hit_rate_at_3']:.0%}")


if __name__ == "__main__":
    main()
