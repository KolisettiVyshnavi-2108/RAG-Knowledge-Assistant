
import pytest
from types import SimpleNamespace

from src import reranking


@pytest.fixture
def fake_cohere_client(monkeypatch):
    """Create a fake Cohere client for reranking tests."""

    api_calls = []

    class FakeClient:

        def __init__(self, api_key):
            self.api_key = api_key

        def rerank(self, model, query, documents, top_n):

            api_calls.append({
                "model": model,
                "query": query,
                "documents": documents,
                "top_n": top_n
            })

            # Simulate Cohere reranking results.
            # Document index 1 has the highest relevance.
            fake_results = [
                SimpleNamespace(
                    index=1,
                    relevance_score=0.95
                ),
                SimpleNamespace(
                    index=0,
                    relevance_score=0.75
                )
            ]

            if top_n is not None:
                fake_results = fake_results[:top_n]

            return SimpleNamespace(results=fake_results)

    monkeypatch.setattr(
        reranking.cohere,
        "ClientV2",
        FakeClient
    )

    return api_calls


def test_rerank_documents_success(
    monkeypatch,
    fake_cohere_client
):

    monkeypatch.setattr(
        reranking,
        "COHERE_API_KEY",
        "test-api-key"
    )

    retrieval_results = {
        "ids": [["chunk_1", "chunk_2"]],
        "documents": [[
            "Python is a programming language.",
            "Machine Learning is a subset of AI."
        ]],
        "metadatas": [[
            {"source": "python.pdf"},
            {"source": "ml.pdf"}
        ]],
        "distances": [[0.25, 0.15]]
    }

    result = reranking.rerank_documents(
        query="What is Machine Learning?",
        retrieval_results=retrieval_results,
        top_n=2
    )

    # Verify relevance ordering
    assert len(result) == 2

    assert result[0]["document"] == (
        "Machine Learning is a subset of AI."
    )

    assert result[0]["relevance_score"] == 0.95

    assert result[1]["document"] == (
        "Python is a programming language."
    )

    # Verify metadata and original IDs are preserved
    assert result[0]["id"] == "chunk_2"
    assert result[0]["metadata"] == {"source": "ml.pdf"}
    assert result[0]["distance"] == 0.15

    # Verify Cohere received the correct query
    assert fake_cohere_client[0]["query"] == (
        "What is Machine Learning?"
    )

    assert fake_cohere_client[0]["top_n"] == 2


def test_empty_query():

    with pytest.raises(
        ValueError,
        match="User query cannot be empty"
    ):
        reranking.rerank_documents(
            "",
            {"documents": [["Sample document"]]}
        )


def test_empty_retrieval_results():

    result = reranking.rerank_documents(
        "What is AI?",
        {"documents": [[]]}
    )

    assert result == []


def test_invalid_top_n():

    with pytest.raises(
        ValueError,
        match="top_n must be greater than zero"
    ):
        reranking.rerank_documents(
            "What is AI?",
            {"documents": [["Sample document"]]},
            top_n=0
        )


def test_missing_api_key(monkeypatch):

    monkeypatch.setattr(
        reranking,
        "COHERE_API_KEY",
        None
    )

    retrieval_results = {
        "documents": [["Sample document"]]
    }

    with pytest.raises(
        ValueError,
        match="COHERE_API_KEY is missing"
    ):
        reranking.rerank_documents(
            "What is AI?",
            retrieval_results
        )
