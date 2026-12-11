
import pytest
from types import SimpleNamespace

from src import embeddings


@pytest.fixture
def fake_cohere_client(monkeypatch):
    """Create a fake Cohere client and track API calls."""

    api_calls = []

    class FakeClient:

        def __init__(self, api_key):
            self.api_key = api_key

        def embed(self, texts, model, input_type, embedding_types):

            api_calls.append({
                "texts": texts,
                "model": model,
                "input_type": input_type,
                "embedding_types": embedding_types
            })

            fake_vectors = [
                [0.1, 0.2, 0.3] for _ in texts
            ]

            return SimpleNamespace(
                embeddings=SimpleNamespace(float=fake_vectors)
            )

    monkeypatch.setattr(
        embeddings.cohere,
        "ClientV2",
        FakeClient
    )

    return api_calls


def test_empty_input():

    result = embeddings.generate_embeddings([])

    assert result == []


def test_missing_api_key(monkeypatch):

    monkeypatch.setattr(
        embeddings,
        "COHERE_API_KEY",
        None
    )

    with pytest.raises(
        ValueError,
        match="COHERE_API_KEY is missing"
    ):
        embeddings.generate_embeddings(
            ["Artificial Intelligence"]
        )


def test_invalid_input_type(monkeypatch, fake_cohere_client):

    monkeypatch.setattr(
        embeddings,
        "COHERE_API_KEY",
        "test-api-key"
    )

    with pytest.raises(
        ValueError,
        match="Invalid input_type"
    ):
        embeddings.generate_embeddings(
            ["Artificial Intelligence"],
            input_type="invalid_type"
        )

    assert fake_cohere_client == []


def test_embedding_batching(
    monkeypatch,
    fake_cohere_client
):

    monkeypatch.setattr(
        embeddings,
        "COHERE_API_KEY",
        "test-api-key"
    )

    texts = [
        f"Sample document chunk {i}"
        for i in range(200)
    ]

    result = embeddings.generate_embeddings(texts)

    batch_sizes = [
        len(call["texts"])
        for call in fake_cohere_client
    ]

    assert batch_sizes == [96, 96, 8]

    assert len(result) == 200

    assert all(
        call["input_type"] == "search_document"
        for call in fake_cohere_client
    )


def test_search_query_input_type(
    monkeypatch,
    fake_cohere_client
):

    monkeypatch.setattr(
        embeddings,
        "COHERE_API_KEY",
        "test-api-key"
    )

    result = embeddings.generate_embeddings(
        ["What is Artificial Intelligence?"],
        input_type="search_query"
    )

    assert len(result) == 1

    assert fake_cohere_client[0]["input_type"] == "search_query"

    assert len(fake_cohere_client[0]["texts"]) == 1


