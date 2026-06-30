"""Central configuration, entirely driven by environment variables.

Keeping every external dependency behind an env var means swapping providers
(LLM gateway, vector store) is a `.env` edit, never a code change. That is
the single most important property for a portfolio demo that has to keep
working a year from now regardless of which APIs are reachable then.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# --- LLM gateway: any OpenAI-compatible endpoint (AIHubMix, Gemini, etc.) ---
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

# --- Demo / offline mode ---
# When true (or when no API key is configured at all), the LLM client
# replays cached fixtures from data/demo_fixtures.json instead of calling
# the network. The public demo never appears broken, even if the gateway
# is unreachable, rate-limited, or blocked in a given region.
DEMO_MODE = os.environ.get("DEMO_MODE", "false").lower() == "true" or not LLM_API_KEY

# --- Vector store ---
# Local/embedded Qdrant by default: data lives on disk inside the
# container, no cloud cluster to forget about or have auto-suspended after
# a week of inactivity. Set QDRANT_URL to point at a managed cluster later
# -- nothing else in the code changes.
QDRANT_PATH = os.environ.get("QDRANT_PATH", str(BASE_DIR / "data" / "qdrant_local"))
QDRANT_URL = os.environ.get("QDRANT_URL", "")
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "faq_kb")

# --- Embeddings ---
# "hashing" = scikit-learn HashingVectorizer: zero model downloads, runs
# anywhere instantly. Flip to "sentence-transformers" in .env once you want
# real semantic embeddings -- the dimension below matches all-MiniLM-L6-v2
# exactly, so there is no Qdrant schema migration when you switch.
EMBEDDING_BACKEND = os.environ.get("EMBEDDING_BACKEND", "hashing")
EMBEDDING_DIM = 384

CONFIDENCE_AUTO_THRESHOLD = float(os.environ.get("CONFIDENCE_AUTO_THRESHOLD", "0.75"))

FAQ_DATA_PATH = BASE_DIR / "data" / "faq_kb.json"
