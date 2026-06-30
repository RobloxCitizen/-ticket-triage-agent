"""Thin wrapper around an OpenAI-compatible LLM gateway (AIHubMix, Google
Gemini's OpenAI-compatible endpoint, or any other provider that speaks the
same API shape).

Two design choices make this resilient to provider changes or outages:

1. The client only ever talks through the OpenAI-compatible interface
   (`base_url` + `api_key`), so swapping gateways is a `.env` edit, never a
   code change.
2. DEMO_MODE replays cached fixtures from data/demo_fixtures.json instead
   of calling the network. The public demo keeps working even if the
   gateway is down, rate-limited, or blocked in a given region -- which is
   the whole point, for a portfolio piece that needs to still work in
   front of a recruiter a year from now.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Type, TypeVar

from openai import OpenAI, RateLimitError
from pydantic import BaseModel

from src.config import LLM_API_KEY, LLM_BASE_URL, DEMO_MODE, LLM_MODEL

T = TypeVar("T", bound=BaseModel)

FIXTURES_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "demo_fixtures.json"

# Free-tier gateways (Gemini's free tier in particular) enforce a low
# requests-per-minute limit. A couple of automatic retries with a real
# wait turns a transient 429 into a few extra seconds of spinner instead
# of a crash -- this is standard practice for any agent calling a rate-
# limited API, not specific to Gemini.
MAX_RATE_LIMIT_RETRIES = 3
RATE_LIMIT_BACKOFF_SECONDS = 15


def _load_fixtures(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


class LLMClient:
    def __init__(
        self,
        *,
        fixtures_path: Path | None = None,
        force_demo_mode: bool | None = None,
    ) -> None:
        """
        fixtures_path: defaults to data/demo_fixtures.json (the app's normal
            sample-ticket fixtures). The evaluation harness passes its own
            evaluation/eval_fixtures.json here instead.
        force_demo_mode: defaults to the app-wide DEMO_MODE setting. Pass
            True/False explicitly to override it regardless of .env -- the
            evaluation harness uses this so `python evaluation/run_eval.py`
            is deterministic and free by default, with `--live` forcing
            False to exercise the real gateway.
        """
        self.demo_mode = DEMO_MODE if force_demo_mode is None else force_demo_mode
        self._fixtures = _load_fixtures(fixtures_path or FIXTURES_PATH)
        if not self.demo_mode:
            self._client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

    def structured_call(
        self,
        *,
        ticket_id: str,
        step: str,
        system_prompt: str,
        user_prompt: str,
        schema: Type[T],
    ) -> T:
        """Call the LLM and parse its JSON reply into `schema`.

        In demo mode, replays the fixture for (ticket_id, step) instead of
        calling the network. If a ticket_id has no matching fixture (e.g. a
        ticket typed by hand in the UI while DEMO_MODE is on), falls back to
        a generic low-confidence placeholder rather than crashing the demo.
        """
        if self.demo_mode:
            payload = self._fixtures.get(ticket_id, {}).get(step)
            if payload is None:
                payload = _fallback_payload(step)
            return schema.model_validate(payload)

        response = self._call_with_retry(system_prompt=system_prompt, user_prompt=user_prompt)
        raw = (response.choices[0].message.content or "{}").strip()
        for fence in ("```json", "```"):
            if raw.startswith(fence):
                raw = raw[len(fence):]
            if raw.endswith("```"):
                raw = raw[: -len("```")]
        return schema.model_validate(json.loads(raw.strip()))

    def _call_with_retry(self, *, system_prompt: str, user_prompt: str):
        for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
            try:
                return self._client.chat.completions.create(
                    model=LLM_MODEL,
                    temperature=0.1,
                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt + "\nReply with JSON only, no surrounding text.",
                        },
                        {"role": "user", "content": user_prompt},
                    ],
                )
            except RateLimitError:
                if attempt == MAX_RATE_LIMIT_RETRIES:
                    raise
                time.sleep(RATE_LIMIT_BACKOFF_SECONDS)


def _fallback_payload(step: str) -> dict:
    """Used only in demo mode for a ticket without a recorded fixture."""
    if step == "classification":
        return {"category": "other", "priority": "medium", "reasoning": "No fixture recorded for this ticket in demo mode."}
    return {
        "answer": "This is demo mode with no recorded answer for this exact ticket -- in a live deployment this would be a real LLM call.",
        "confidence": 0.2,
        "reasoning": "No fixture recorded; defaulting to a low-confidence placeholder so the routing logic still escalates correctly.",
    }