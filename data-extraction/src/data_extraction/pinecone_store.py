"""Pinecone vector database storage adapter for KnowMyBank extracted chunks."""

from __future__ import annotations

import logging
import time
from typing import Any

from data_extraction.config import Settings
from data_extraction.models import NormalizedChunk

logger = logging.getLogger(__name__)


class PineconeStore:
    """Manages Pinecone serverless index lifecycle, idempotent upserts, and filtered queries."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: Any | None = None,
        index: Any | None = None,
    ) -> None:
        self.settings = settings
        self.index_name = settings.pinecone_index_name
        self.namespace = settings.pinecone_namespace
        self._pc = client
        self._index = index

    def _get_client(self) -> Any:
        if self._pc is not None:
            return self._pc
        if not self.settings.pinecone_api_key:
            raise ValueError(
                "PINECONE_API_KEY is not set. Provide it via environment/.env or run with --dry-run."
            )
        from pinecone import Pinecone

        self._pc = Pinecone(api_key=self.settings.pinecone_api_key)
        return self._pc

    def ensure_index(self, *, dimension: int | None = None) -> Any:
        """Return an active Pinecone Index handle, auto-creating a serverless index if configured."""
        if self._index is not None:
            return self._index

        target_dim = dimension or self.settings.embedding_dimension
        pc = self._get_client()

        if not pc.has_index(self.index_name):
            if not self.settings.pinecone_auto_create_index:
                raise ValueError(
                    f"Pinecone index '{self.index_name}' does not exist and "
                    "PINECONE_AUTO_CREATE_INDEX=false."
                )
            from pinecone import ServerlessSpec

            logger.info(
                "Creating Pinecone serverless index '%s' (dim=%d, cloud=%s, region=%s)",
                self.index_name,
                target_dim,
                self.settings.pinecone_cloud,
                self.settings.pinecone_region,
            )
            pc.create_index(
                name=self.index_name,
                dimension=target_dim,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=self.settings.pinecone_cloud,
                    region=self.settings.pinecone_region,
                ),
            )
            # Wait briefly for index readiness
            for _ in range(30):
                desc = pc.describe_index(self.index_name)
                status = getattr(desc, "status", None) or {}
                ready = status.get("ready") if isinstance(status, dict) else getattr(status, "ready", False)
                if ready:
                    break
                time.sleep(2.0)
        else:
            desc = pc.describe_index(self.index_name)
            existing_dim = getattr(desc, "dimension", None)
            if existing_dim is not None and int(existing_dim) != int(target_dim):
                raise ValueError(
                    f"Pinecone index '{self.index_name}' has dimension {existing_dim}, "
                    f"but EMBEDDING_DIMENSION is {target_dim}."
                )

        self._index = pc.Index(self.index_name)
        return self._index

    def delete_document_vectors(self, doc_id: str) -> None:
        """Delete previous vectors belonging to a document ID before replacing its version."""
        index = self.ensure_index()
        try:
            index.delete(filter={"doc_id": {"$eq": doc_id}}, namespace=self.namespace)
        except Exception as exc:  # noqa: BLE001
            # Empty namespaces or pods not yet initialized may return a 404/NamespaceNotFound.
            msg = str(exc).lower()
            if "namespace" in msg and "not found" in msg:
                return
            if "404" in msg:
                return
            raise

    def upsert_chunks(
        self,
        chunks: list[NormalizedChunk],
        embeddings: list[list[float]],
        *,
        replace_doc_id: str | None = None,
    ) -> int:
        """Upsert chunk vectors and flat metadata into Pinecone in batches."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        dim = len(embeddings[0])
        index = self.ensure_index(dimension=dim)

        if replace_doc_id:
            self.delete_document_vectors(replace_doc_id)

        records = [
            {
                "id": chunk.vector_id,
                "values": vec,
                "metadata": chunk.to_pinecone_metadata(),
            }
            for chunk, vec in zip(chunks, embeddings, strict=True)
        ]

        batch_size = self.settings.pinecone_batch_size
        total = 0
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            index.upsert(vectors=batch, namespace=self.namespace)
            total += len(batch)
        return total

    def query(
        self,
        vector: list[float],
        *,
        top_k: int = 5,
        filter_dict: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Query Pinecone for nearest banking document chunks."""
        index = self.ensure_index(dimension=len(vector))
        kwargs: dict[str, Any] = {
            "vector": vector,
            "top_k": top_k,
            "include_metadata": True,
            "namespace": self.namespace,
        }
        if filter_dict:
            kwargs["filter"] = filter_dict
        response = index.query(**kwargs)
        matches = response.get("matches", []) if isinstance(response, dict) else getattr(response, "matches", [])
        results: list[dict[str, Any]] = []
        for m in matches:
            if isinstance(m, dict):
                results.append(m)
            else:
                results.append(
                    {
                        "id": getattr(m, "id", None),
                        "score": getattr(m, "score", None),
                        "metadata": getattr(m, "metadata", {}),
                    }
                )
        return results

    def describe_stats(self) -> dict[str, Any]:
        """Return Pinecone index statistics."""
        index = self.ensure_index()
        stats = index.describe_index_stats()
        if isinstance(stats, dict):
            return stats
        if hasattr(stats, "to_dict"):
            return stats.to_dict()
        return {"raw": str(stats)}
