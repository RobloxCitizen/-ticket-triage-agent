"""Local/embedded Qdrant-backed knowledge base for the RAG agent.

Runs entirely on disk inside the container -- no cloud cluster, no
credentials, no risk of a free-tier cluster being auto-suspended after a
week of inactivity (Qdrant Cloud's free tier does exactly that). Set
QDRANT_URL in .env to point at a managed cluster later; nothing else in
this file changes.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.config import (
    EMBEDDING_BACKEND,
    EMBEDDING_DIM,
    FAQ_DATA_PATH,
    QDRANT_COLLECTION,
    QDRANT_PATH,
    QDRANT_URL,
)
from src.database.embeddings import get_embedder
from src.schemas.models import RetrievedChunk


class KnowledgeBase:
    """Thin wrapper that owns the embedder + the Qdrant collection."""

    def __init__(self) -> None:
        self._embedder = get_embedder(EMBEDDING_BACKEND)
        if QDRANT_URL:
            self._client = QdrantClient(url=QDRANT_URL)
        else:
            Path(QDRANT_PATH).mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=QDRANT_PATH)
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self._client.get_collections().collections}
        if QDRANT_COLLECTION in existing:
            return
        self._client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
        self._load_faq_into_collection()

    def _load_faq_into_collection(self) -> None:
        if not FAQ_DATA_PATH.exists():
            return
        entries = json.loads(FAQ_DATA_PATH.read_text(encoding="utf-8"))
        if not entries:
            return
        texts = [f"{e['question']}\n{e['answer']}" for e in entries]
        vectors = self._embedder.embed(texts)
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector.tolist(),
                payload={"question": e["question"], "answer": e["answer"]},
            )
            for e, vector in zip(entries, vectors)
        ]
        self._client.upsert(collection_name=QDRANT_COLLECTION, points=points)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        query_vector = self._embedder.embed([query])[0]
        result = self._client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=query_vector.tolist(),
            limit=top_k,
        )
        return [
            RetrievedChunk(
                text=f"Q: {hit.payload['question']}\nA: {hit.payload['answer']}",
                score=float(hit.score),
            )
            for hit in result.points
        ]


_kb_singleton: KnowledgeBase | None = None


def get_knowledge_base() -> KnowledgeBase:
    """Lazily build a single KnowledgeBase instance per process."""
    global _kb_singleton
    if _kb_singleton is None:
        _kb_singleton = KnowledgeBase()
    return _kb_singleton
