from types import SimpleNamespace

import pytest

from data_extraction.config import Settings
from data_extraction.models import NormalizedChunk, ProductCategory, SourceType
from data_extraction.pinecone_store import PineconeStore


class FakeIndex:
    def __init__(self) -> None:
        self.deleted = []
        self.upserted = []
        self.last_query = None

    def delete(self, *, filter, namespace):
        self.deleted.append((filter, namespace))

    def upsert(self, *, vectors, namespace):
        self.upserted.append((vectors, namespace))

    def query(self, **kwargs):
        self.last_query = kwargs
        return {"matches": [{"id": "v1", "score": 0.91, "metadata": {"bank_code": "HDFC"}}]}

    def describe_index_stats(self):
        return {"total_vector_count": 2}


class FakePineconeClient:
    def __init__(self, *, exists: bool = False, dimension: int = 4) -> None:
        self.exists = exists
        self.dimension = dimension
        self.created = []
        self.fake_index = FakeIndex()

    def has_index(self, name: str) -> bool:
        return self.exists

    def create_index(self, **kwargs) -> None:
        self.created.append(kwargs)
        self.exists = True

    def describe_index(self, name: str):
        return SimpleNamespace(dimension=self.dimension, status={"ready": True})

    def Index(self, name: str) -> FakeIndex:
        return self.fake_index


def _sample_chunk(idx: int) -> NormalizedChunk:
    return NormalizedChunk(
        vector_id=f"hdfc-abc::hash::p1::c{idx}",
        doc_id="hdfc-abc",
        content_sha256="hash",
        bank_code="HDFC",
        source_url="https://www.hdfc.bank.in/mitc.pdf",
        source_type=SourceType.MITC_PDF,
        product_category=ProductCategory.CREDIT_CARD,
        page_number=1,
        chunk_index=idx,
        authority_score=100,
        text=f"Chunk {idx} fee ₹2,500 + GST",
        char_count=26,
        fetched_at="2026-12-31T00:00:00+00:00",
    )


def test_pinecone_store_creates_replaces_batches_and_queries() -> None:
    settings = Settings(
        PINECONE_API_KEY="pc-test",
        PINECONE_INDEX_NAME="test-idx",
        PINECONE_NAMESPACE="ns-test",
        EMBEDDING_DIMENSION=8,
        PINECONE_BATCH_SIZE=2,
    )
    fake_pc = FakePineconeClient(exists=False, dimension=8)
    store = PineconeStore(settings, client=fake_pc)

    chunks = [_sample_chunk(0), _sample_chunk(1), _sample_chunk(2)]
    vectors = [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]] * 3

    count = store.upsert_chunks(chunks, vectors, replace_doc_id="hdfc-abc")
    assert count == 3
    assert len(fake_pc.created) == 1
    assert fake_pc.fake_index.deleted == [({"doc_id": {"$eq": "hdfc-abc"}}, "ns-test")]
    assert [len(b[0]) for b in fake_pc.fake_index.upserted] == [2, 1]

    matches = store.query(
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        top_k=3,
        filter_dict={"bank_code": {"$eq": "HDFC"}},
    )
    assert len(matches) == 1
    assert fake_pc.fake_index.last_query["namespace"] == "ns-test"
    assert store.describe_stats() == {"total_vector_count": 2}


def test_pinecone_store_rejects_dimension_mismatch() -> None:
    settings = Settings(
        PINECONE_API_KEY="pc-test",
        PINECONE_INDEX_NAME="test-idx",
        EMBEDDING_DIMENSION=384,
    )
    fake_pc = FakePineconeClient(exists=True, dimension=1024)
    store = PineconeStore(settings, client=fake_pc)
    with pytest.raises(ValueError, match="dimension 1024"):
        store.ensure_index()
