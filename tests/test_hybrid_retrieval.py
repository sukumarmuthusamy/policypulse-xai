"""Tests for hybrid policy retrieval in agent tools."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from app.agents.tools import PolicyIndexStore
from app.rag.hybrid import tokenize
from scripts.build_index import build_bm25_index


class FakeEmbedder:
    def embed_text(self, text: str, *, task_type: str = "retrieval_query") -> list[float]:
        if "pay" in text.lower() or "hour" in text.lower():
            return [1.0, 0.0, 0.0]
        return [0.0, 1.0, 0.0]


PAY_CHUNK_TEXT = "Contractor pay per hour ranges from $80-$105 depending on experience."
# Dense (mocked FAISS) order: chunk 1 first, the keyword chunk 0 last.
DENSE_ORDER = [1, 3, 2, 0]


def _make_store() -> PolicyIndexStore:
    chunks = [
        {"chunk_id": 0, "source_file": "pay.pdf", "page": 1, "text": PAY_CHUNK_TEXT},
        {
            "chunk_id": 1,
            "source_file": "pay.pdf",
            "page": 2,
            "text": "Employers of record manage reimbursements and expense approvals.",
        },
        {
            "chunk_id": 2,
            "source_file": "pay.pdf",
            "page": 3,
            "text": "General reimbursement policy for travel and meals.",
        },
        {
            "chunk_id": 3,
            "source_file": "pay.pdf",
            "page": 4,
            "text": "Employers of record compliance requirements and reporting.",
        },
    ]

    store = PolicyIndexStore()
    store._chunks = chunks
    store._metadata = {"chunk_count": len(chunks)}
    store._bm25 = build_bm25_index(chunks)

    index = MagicMock()
    index.ntotal = len(chunks)

    def fake_faiss_search(_query_vector: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        # Honour k like FAISS does, so tests catch callers that rely on extra results.
        scores = np.array([[0.95, 0.90, 0.85, 0.80][:k]], dtype=np.float32)
        return scores, np.array([DENSE_ORDER[:k]], dtype=np.int64)

    index.search = MagicMock(side_effect=fake_faiss_search)
    store._index = index
    return store


def test_hybrid_search_prefers_keyword_match_for_short_pay_query() -> None:
    """Both retrieval legs must contribute to the fused ranking.

    top_k is smaller than the corpus, so the result is a real selection:
    - BM25 is the only leg that ranks the pay chunk highly (dense ranks it last),
      so it can only come first if the sparse leg contributes.
    - BM25 matches nothing else, so a second result can only come from the dense leg.
    Removing either leg, or fusing only one list, makes this test fail.
    """
    store = _make_store()

    results = store.search("whats the pay per hour?", top_k=2, embedder=FakeEmbedder())

    assert len(results) == 2
    assert results[0].text == PAY_CHUNK_TEXT
    assert results[0].score == 1.0
    assert results[1].page == 2  # chunk 1: the dense leg's top hit
    assert 0 < results[1].score < 1.0
    store._index.search.assert_called_once()


def test_hybrid_search_ranks_chunk_found_by_both_legs_above_single_leg_hits() -> None:
    store = _make_store()

    results = store.search("whats the pay per hour?", top_k=4, embedder=FakeEmbedder())

    # Chunk 0 appears in both lists; RRF must lift it from dense rank 4 to first.
    assert [result.page for result in results] == [1, 2, 4, 3]


def test_search_without_bm25_index_falls_back_to_dense_order() -> None:
    """Documents the degraded mode used when bm25.pkl is missing: dense ranking only."""
    store = _make_store()
    store._bm25 = None

    results = store.search("whats the pay per hour?", top_k=2, embedder=FakeEmbedder())

    assert [result.page for result in results] == [2, 4]
    assert all(result.text != PAY_CHUNK_TEXT for result in results)


@pytest.mark.parametrize(
    "disabled_leg",
    ["_search_dense_ranked", "_search_sparse_ranked"],
)
def test_disabling_either_retrieval_leg_changes_fused_results(
    monkeypatch: pytest.MonkeyPatch, disabled_leg: str
) -> None:
    """Guards the guard: the expected hybrid ranking must not survive losing a leg."""
    expected = [
        result.page
        for result in _make_store().search(
            "whats the pay per hour?", top_k=2, embedder=FakeEmbedder()
        )
    ]
    assert expected == [1, 2]

    monkeypatch.setattr(PolicyIndexStore, disabled_leg, lambda self, query, **kwargs: [])
    degraded = [
        result.page
        for result in _make_store().search(
            "whats the pay per hour?", top_k=2, embedder=FakeEmbedder()
        )
    ]

    assert degraded != expected
