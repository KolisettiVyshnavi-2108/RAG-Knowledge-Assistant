
import pytest

from src import ingestion


def test_ingest_pdf_success(monkeypatch):

    # 1. Mock page-by-page PDF text extraction
    monkeypatch.setattr(
        ingestion,
        "extract_pages_from_pdf",
        lambda pdf_path: [
            {
                "page_number": 1,
                "text": (
                    "Artificial Intelligence is a field "
                    "of computer science."
                )
            }
        ]
    )

    # 2. Mock text chunking
    monkeypatch.setattr(
        ingestion,
        "split_text_into_chunks",
        lambda text: [text]
    )

    # 3. Mock Cohere embedding generation
    monkeypatch.setattr(
        ingestion,
        "generate_embeddings",
        lambda chunks: [[0.1, 0.2, 0.3]]
    )

    # 4. Fake ChromaDB collection
    class FakeCollection:
        def __init__(self):
            self.documents = []
            self.embeddings = []
            self.metadatas = []

    fake_collection = FakeCollection()

    monkeypatch.setattr(
        ingestion,
        "get_vector_store",
        lambda: fake_collection
    )

    # 5. Mock document storage
    def fake_add_documents(
        collection,
        documents,
        embeddings,
        metadatas
    ):
        collection.documents = documents
        collection.embeddings = embeddings
        collection.metadatas = metadatas

    monkeypatch.setattr(
        ingestion,
        "add_documents",
        fake_add_documents
    )

    # 6. Run ingestion
    result = ingestion.ingest_pdf("sample.pdf")

    # 7. Verify results
    assert result == 1

    assert fake_collection.documents == [
        "Artificial Intelligence is a field "
        "of computer science."
    ]

    assert fake_collection.embeddings == [
        [0.1, 0.2, 0.3]
    ]

    assert fake_collection.metadatas == [
        {
            "source": "sample.pdf",
            "page_number": 1,
            "chunk_index": 0
        }
    ]


def test_ingest_pdf_empty_text(monkeypatch):

    # Simulate a PDF with no extractable text
    monkeypatch.setattr(
        ingestion,
        "extract_pages_from_pdf",
        lambda pdf_path: []
    )

    # Verify expected error
    with pytest.raises(
        ValueError,
        match="No extractable text found"
    ):
        ingestion.ingest_pdf("empty.pdf")


def test_ingest_pdf_no_chunks(monkeypatch):

    # Simulate successful PDF page extraction
    monkeypatch.setattr(
        ingestion,
        "extract_pages_from_pdf",
        lambda pdf_path: [
            {
                "page_number": 1,
                "text": "Some extracted text"
            }
        ]
    )

    # Simulate chunking that produces no chunks
    monkeypatch.setattr(
        ingestion,
        "split_text_into_chunks",
        lambda text: []
    )

    # Verify expected error
    with pytest.raises(
        ValueError,
        match="No text chunks were generated"
    ):
        ingestion.ingest_pdf("sample.pdf")
