"""Runs the offline (demo-mode) business-metrics evaluation as a CI quality
gate. This is a regression check on the graph's routing/retrieval logic
against evaluation/eval_fixtures.json -- it does NOT measure real LLM
quality (that needs `python evaluation/run_eval.py --live`, see
evaluation/run_eval.py's module docstring).
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.run_eval import compute_business_metrics, run_predictions  # noqa: E402


def test_offline_business_metrics_meet_quality_bar():
    rows = run_predictions(force_demo_mode=True)
    metrics = compute_business_metrics(rows)

    assert metrics["n_tickets"] == 18
    assert metrics["category_accuracy"] >= 0.8
    assert metrics["decision_accuracy"] >= 0.8
    assert metrics["retrieval_hit_rate_at_3"] >= 0.7
