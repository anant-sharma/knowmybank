"""Pluggable embedding providers: local FastEmbed (ONNX), Pinecone Inference, or mock (tests)."""

from __future__ import annotations

import hashlib
import math
import os
from abc import ABC, abstractmethod
from typing import Literal

import numpy as np

from data_extraction.config import Settings

InputType = Literal["passage", "query"]


class EmbeddingProvider(ABC):
    """Abstract base class for dense vector embedding generation."""

    dimension: int
    model_name: str

    @abstractmethod
    def embed_texts(self, texts: list[str], *, input_type: InputType = "passage") -> list[list[float]]:
        """Embed a batch of texts into normalized float vectors."""


class FastEmbedProvider(EmbeddingProvider):
    """Local CPU-friendly ONNX embeddings via FastEmbed (default: BAAI/bge-small-en-v1.5)."""

    def __init__(self, settings: Settings) -> None:
        from fastembed import TextEmbedding

        cache_dir = str(settings.fastembed_cache_path)
        settings.fastembed_cache_path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("FASTEMBED_CACHE_PATH", cache_dir)

        self.model_name = settings.embedding_model
        self.dimension = settings.embedding_dimension
        self._batch_size = settings.embedding_batch_size
        self._model = TextEmbedding(model_name=self.model_name, cache_dir=cache_dir)

    def embed_texts(self, texts: list[str], *, input_type: InputType = "passage") -> list[list[float]]:
        if not texts:
            return []
        prepared = texts
        if "e5" in self.model_name.lower():
            prefix = "query: " if input_type == "query" else "passage: "
            prepared = [f"{prefix}{t}" for t in texts]
        vectors = list(self._model.embed(prepared, batch_size=self._batch_size))
        result = [np.asarray(vec, dtype=np.float32).tolist() for vec in vectors]
        if result and len(result[0]) != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch for {self.model_name}: "
                f"model produced {len(result[0])}, but EMBEDDING_DIMENSION={self.dimension}."
            )
        return result


class PineconeInferenceProvider(EmbeddingProvider):
    """Hosted embeddings via Pinecone Inference API (requires PINECONE_API_KEY)."""

    def __init__(self, settings: Settings) -> None:
        if not settings.pinecone_api_key:
            raise ValueError("PINECONE_API_KEY is required when EMBEDDING_PROVIDER=pinecone.")
        from pinecone import Pinecone

        self.model_name = (
            settings.embedding_model
            if settings.embedding_model != "BAAI/bge-small-en-v1.5"
            else "multilingual-e5-large"
        )
        self.dimension = settings.embedding_dimension
        self._batch_size = settings.embedding_batch_size
        self._pc = Pinecone(api_key=settings.pinecone_api_key)

    def embed_texts(self, texts: list[str], *, input_type: InputType = "passage") -> list[list[float]]:
        if not texts:
            return []
        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            response = self._pc.inference.embed(
                model=self.model_name,
                inputs=batch,
                parameters={"input_type": input_type, "truncate": "END"},
            )
            all_vectors.extend([list(item.values) for item in response])
        if all_vectors and len(all_vectors[0]) != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch for {self.model_name}: "
                f"model produced {len(all_vectors[0])}, but EMBEDDING_DIMENSION={self.dimension}."
            )
        return all_vectors


class MockEmbeddingProvider(EmbeddingProvider):
    """Deterministic hash-based unit vectors strictly for offline unit tests and dry-runs."""

    def __init__(self, dimension: int = 384) -> None:
        self.model_name = "mock-sha256-hash"
        self.dimension = dimension

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = text.lower().split() or [""]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_texts(self, texts: list[str], *, input_type: InputType = "passage") -> list[list[float]]:
        _ = input_type
        return [self._embed_one(t) for t in texts]


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "fastembed":
        return FastEmbedProvider(settings)
    if settings.embedding_provider == "pinecone":
        return PineconeInferenceProvider(settings)
    if settings.embedding_provider == "mock":
        return MockEmbeddingProvider(dimension=settings.embedding_dimension)
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {settings.embedding_provider}")
