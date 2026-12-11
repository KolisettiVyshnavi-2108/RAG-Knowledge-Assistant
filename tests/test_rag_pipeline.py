
import pytest

from src import rag_pipeline


def test_answer_question_success(monkeypatch):

    def fake_retrieve_documents(query, n_results):
        return {
            "ids": [["chunk_1", "chunk_2"]],
            "documents": [[
                "Machine Learning is a subset of AI.",
                "Deep Learning is a subset of Machine Learning."
            ]],
            "metadatas": [[
                {"source": "ml.pdf", "page_number": 1},
                {"source": "dl.pdf", "page_number": 2}
            ]],
            "distances": [[0.15, 0.25]]
        }

    def fake_rerank_documents(query, retrieval_results, top_n):
        return [
            {
                "rank": 1,
                "document": "Machine Learning is a subset of AI.",
                "metadata": {
                    "source": "ml.pdf",
                    "page_number": 1
                },
                "relevance_score": 0.95
            },
            {
                "rank": 2,
                "document": "Deep Learning is a subset of Machine Learning.",
                "metadata": {
                    "source": "dl.pdf",
                    "page_number": 2
                },
                "relevance_score": 0.88
            }
        ][:top_n]

    def fake_generate_answer(query, reranked_documents):
        return "Machine Learning is a subset of AI."

    monkeypatch.setattr(
        rag_pipeline, "retrieve_documents", fake_retrieve_documents
    )
    monkeypatch.setattr(
        rag_pipeline, "rerank_documents", fake_rerank_documents
    )
    monkeypatch.setattr(
        rag_pipeline, "generate_answer", fake_generate_answer
    )

    result = rag_pipeline.answer_question(
        query="What is Machine Learning?",
        top_k=5,
        top_n=2
    )

    assert result["question"] == "What is Machine Learning?"
    assert result["answer"] == "Machine Learning is a subset of AI."
    assert result["sources"] == [
        {"source": "ml.pdf", "page_number": 1},
        {"source": "dl.pdf", "page_number": 2}
    ]
    assert result["retrieved_count"] == 2
    assert result["reranked_count"] == 2


def test_empty_query():
    with pytest.raises(ValueError, match="User query cannot be empty"):
        rag_pipeline.answer_question("")


def test_invalid_top_k():
    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        rag_pipeline.answer_question("What is AI?", top_k=0)


def test_invalid_top_n():
    with pytest.raises(ValueError, match="top_n must be greater than zero"):
        rag_pipeline.answer_question("What is AI?", top_n=0)


def test_empty_retrieval_results(monkeypatch):

    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_documents",
        lambda query, n_results: {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }
    )

    monkeypatch.setattr(
        rag_pipeline,
        "rerank_documents",
        lambda query, retrieval_results, top_n: []
    )

    monkeypatch.setattr(
        rag_pipeline,
        "generate_answer",
        lambda query, reranked_documents:
            "Answer not found in the provided documents."
    )

    result = rag_pipeline.answer_question("What is AI?")

    assert result["answer"] == (
        "Answer not found in the provided documents."
    )
    assert result["sources"] == []
    assert result["retrieved_count"] == 0
    assert result["reranked_count"] == 0


def test_duplicate_sources_removed(monkeypatch):

    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_documents",
        lambda query, n_results: {
            "documents": [[
                "First chunk",
                "Second chunk",
                "Third chunk"
            ]]
        }
    )

    monkeypatch.setattr(
        rag_pipeline,
        "rerank_documents",
        lambda query, retrieval_results, top_n: [
            {
                "document": "First chunk",
                "metadata": {
                    "source": "ml.pdf",
                    "page_number": 1
                }
            },
            {
                "document": "Second chunk",
                "metadata": {
                    "source": "ml.pdf",
                    "page_number": 1
                }
            },
            {
                "document": "Third chunk",
                "metadata": {
                    "source": "ai.pdf",
                    "page_number": 3
                }
            }
        ]
    )

    monkeypatch.setattr(
        rag_pipeline,
        "generate_answer",
        lambda query, reranked_documents: "AI answer"
    )

    result = rag_pipeline.answer_question("What is AI?")

    assert result["sources"] == [
        {"source": "ml.pdf", "page_number": 1},
        {"source": "ai.pdf", "page_number": 3}
    ]
    assert result["retrieved_count"] == 3
    assert result["reranked_count"] == 3
