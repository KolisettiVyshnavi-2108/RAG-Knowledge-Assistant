
import pytest
from src import retrieval


def test_retrieve_documents_success(monkeypatch):

    # 1. Mock registered documents
    active_documents = [
        {"document_id": "active_doc_1"}
    ]

    monkeypatch.setattr(
        retrieval,
        "list_documents",
        lambda: active_documents
    )

    # 2. Mock query embedding generation
    def fake_generate_embeddings(texts, input_type):
        assert texts == ["What is Artificial Intelligence?"]
        assert input_type == "search_query"

        return [[0.1, 0.2, 0.3]]

    monkeypatch.setattr(
        retrieval,
        "generate_embeddings",
        fake_generate_embeddings
    )

    # 3. Mock ChromaDB collection
    fake_collection = object()

    monkeypatch.setattr(
        retrieval,
        "get_vector_store",
        lambda: fake_collection
    )

    # 4. Prepare fake search results
    fake_results = {
        "ids": [["chunk_1"]],
        "documents": [
            [
                "Artificial Intelligence enables machines "
                "to perform intelligent tasks."
            ]
        ],
        "metadatas": [
            [
                {
                    "source": "ai_notes.pdf",
                    "chunk_index": 0,
                    "document_id": "active_doc_1"
                }
            ]
        ],
        "distances": [[0.15]]
    }

    # 5. Mock document search
    def fake_search_documents(
        collection,
        query_embedding,
        n_results,
        where=None
    ):
        assert collection is fake_collection
        assert query_embedding == [0.1, 0.2, 0.3]
        assert n_results == 5

        assert where == {
            "document_id": {
                "$in": ["active_doc_1"]
            }
        }

        return fake_results

    monkeypatch.setattr(
        retrieval,
        "search_documents",
        fake_search_documents
    )

    # 6. Execute retrieval
    result = retrieval.retrieve_documents(
        "What is Artificial Intelligence?"
    )

    # 7. Verify results
    assert result == fake_results


def test_empty_query():
    with pytest.raises(
        ValueError,
        match="User query cannot be empty."
    ):
        retrieval.retrieve_documents("")


def test_invalid_n_results():
    with pytest.raises(
        ValueError,
        match="n_results must be greater than zero."
    ):
        retrieval.retrieve_documents(
            "What is AI?",
            n_results=0
        )


def test_empty_query_embedding(monkeypatch):

    monkeypatch.setattr(
        retrieval,
        "list_documents",
        lambda: [{"document_id": "active_doc_1"}]
    )

    monkeypatch.setattr(
        retrieval,
        "generate_embeddings",
        lambda texts, input_type: []
    )

    with pytest.raises(
        ValueError,
        match="Failed to generate query embedding."
    ):
        retrieval.retrieve_documents("What is AI?")


def test_no_registered_documents(monkeypatch):

    def unexpected_embedding_call(*args, **kwargs):
        pytest.fail(
            "Embedding should not be generated "
            "when no documents are registered."
        )

    monkeypatch.setattr(
        retrieval,
        "list_documents",
        lambda: []
    )

    monkeypatch.setattr(
        retrieval,
        "generate_embeddings",
        unexpected_embedding_call
    )

    result = retrieval.retrieve_documents("What is AI?")

    assert result == {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]]
    }
