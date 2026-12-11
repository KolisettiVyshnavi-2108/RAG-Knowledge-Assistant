
import pytest
from types import SimpleNamespace

from src import generation


@pytest.fixture
def fake_cohere_client(monkeypatch):
    """Create a fake Cohere Chat client."""

    api_calls = []

    class FakeClient:

        def __init__(self, api_key):
            self.api_key = api_key

        def chat(self, model, messages):

            api_calls.append({
                "model": model,
                "messages": messages
            })

            return SimpleNamespace(
                message=SimpleNamespace(
                    content=[
                        SimpleNamespace(
                            text="Machine Learning is a subset of AI."
                        )
                    ]
                )
            )

    monkeypatch.setattr(
        generation.cohere,
        "ClientV2",
        FakeClient
    )

    return api_calls


def test_generate_answer_success(
    monkeypatch,
    fake_cohere_client
):

    monkeypatch.setattr(
        generation,
        "COHERE_API_KEY",
        "test-api-key"
    )

    reranked_documents = [
        {
            "rank": 1,
            "document": "Machine Learning is a subset of AI.",
            "metadata": {"source": "ml.pdf"},
            "relevance_score": 0.95
        },
        {
            "rank": 2,
            "document": "Deep Learning is a subset of Machine Learning.",
            "metadata": {"source": "dl.pdf"},
            "relevance_score": 0.88
        }
    ]

    answer = generation.generate_answer(
        query="What is Machine Learning?",
        reranked_documents=reranked_documents
    )

    # Verify generated answer
    assert answer == "Machine Learning is a subset of AI."

    # Verify Cohere API call
    assert len(fake_cohere_client) == 1

    call = fake_cohere_client[0]

    assert call["model"] == generation.COHERE_CHAT_MODEL

    # Verify system and user messages
    messages = call["messages"]

    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"

    # Verify document context is included
    assert "Machine Learning is a subset of AI." in (
        messages[1]["content"]
    )

    assert "ml.pdf" in messages[1]["content"]

    assert "What is Machine Learning?" in (
        messages[1]["content"]
    )


def test_empty_query():

    with pytest.raises(
        ValueError,
        match="User query cannot be empty"
    ):
        generation.generate_answer(
            "",
            [{"document": "Sample document"}]
        )


def test_empty_document_context():

    answer = generation.generate_answer(
        "What is AI?",
        []
    )

    assert answer == (
        "Answer not found in the provided documents."
    )


def test_missing_api_key(monkeypatch):

    monkeypatch.setattr(
        generation,
        "COHERE_API_KEY",
        None
    )

    reranked_documents = [
        {
            "document": "Artificial Intelligence is AI.",
            "metadata": {"source": "ai.pdf"}
        }
    ]

    with pytest.raises(
        ValueError,
        match="COHERE_API_KEY is missing"
    ):
        generation.generate_answer(
            "What is AI?",
            reranked_documents
        )


def test_whitespace_query():

    with pytest.raises(
        ValueError,
        match="User query cannot be empty"
    ):
        generation.generate_answer(
            "   ",
            [{"document": "Sample document"}]
        )
