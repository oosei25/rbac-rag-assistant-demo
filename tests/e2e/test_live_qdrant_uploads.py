from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from app.services.indexer import IndexerService
from app.services.registry import DocumentRegistry
from app.services.uploads import DocumentLifecycleService


pytestmark = pytest.mark.e2e


class SmallLiveIndexer(IndexerService):
    """Exercise real Qdrant lifecycle calls without downloading an embed model."""

    def __init__(self, qdrant_url: str):
        previous_url = os.environ.get("QDRANT_URL")
        os.environ["QDRANT_URL"] = qdrant_url
        try:
            super().__init__()
        finally:
            if previous_url is None:
                os.environ.pop("QDRANT_URL", None)
            else:
                os.environ["QDRANT_URL"] = previous_url
        self.vector_db = "qdrant"
        self.embed_model = "deterministic-live-test"
        self.embed_dim = 4
        self.collection_name = f"upload_lifecycle_{uuid.uuid4().hex}"
        self._qdrant_client = QdrantClient(url=qdrant_url)

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [
            [float(len(text) % 7), 1.0, float(index + 1), 0.5]
            for index, text in enumerate(texts)
        ]


def test_real_qdrant_upload_reindex_and_delete_lifecycle():
    qdrant_url = os.getenv("E2E_QDRANT_URL", "http://localhost:6333")
    indexer = SmallLiveIndexer(qdrant_url)
    client = indexer._qdrant_client
    runtime = Path(tempfile.mkdtemp(prefix="rbac-rag-qdrant-e2e-"))
    registry = DocumentRegistry(runtime / "registry.sqlite3")
    lifecycle = DocumentLifecycleService(
        registry,
        indexer,
        runtime / "uploads",
        chunk_size=6,
        chunk_overlap=1,
    )
    try:
        record = lifecycle.upload(
            user={"username": "Tony", "role": "engineering"},
            filename="qdrant-runbook.md",
            media_type="text/markdown",
            content=(
                b"# Qdrant lifecycle\nEvery uploaded vector retains document "
                b"identity department sensitivity and ready status metadata."
            ),
            department="engineering",
            sensitivity="internal",
        )
        points, _ = client.scroll(
            collection_name=indexer.collection_name,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=record.id),
                    )
                ]
            ),
            limit=100,
            with_payload=True,
        )
        original_ids = {str(point.id) for point in points}

        assert record.status == "ready"
        assert len(points) == record.chunk_count > 0
        assert all(point.payload["department"] == "engineering" for point in points)
        assert all(point.payload["sensitivity"] == "internal" for point in points)
        assert all(point.payload["status"] == "ready" for point in points)

        reindexed = lifecycle.reindex(
            record.id, {"username": "Tony", "role": "engineering"}
        )
        points_after, _ = client.scroll(
            collection_name=indexer.collection_name,
            limit=100,
            with_payload=True,
        )
        assert reindexed.chunk_count == record.chunk_count
        assert {str(point.id) for point in points_after} == original_ids

        deleted = lifecycle.delete(
            record.id, {"username": "Tony", "role": "engineering"}
        )
        assert deleted.status == "deleted"
        assert indexer.count_document_chunks(record.id) == 0
        assert registry.get(record.id) is None
    finally:
        if client.collection_exists(indexer.collection_name):
            client.delete_collection(indexer.collection_name)
