
import hashlib

import pytest

from src import ingestion


def test_ingest_pdf_success(monkeypatch, tmp_path):

    pdf_path = tmp_path / "sample.pdf"
    pdf_content = b"Sample PDF content for testing"
    pdf_path.write_bytes(pdf_content)

    expected_document_id = hashlib.sha256(
        pdf_content
    ).hexdigest()

    monkeypatch.setattr(
        ingestion,
        "get_document",
        lambda document_id: None
    )

    monkeypatch.setattr(
        ingestion,
        "extract_pages_from_pdf",
        lambda pdf_path: [
            {
                "page_number": 1,
                "text": "Artificial Intelligence is a field of computer science."
            }
        ]
    )

    monkeypatch.setattr(
        ingestion,
        "split_text_into_chunks",
        lambda text: [text]
    )

    monkeypatch.setattr(
        ingestion,
        "generate_embeddings",
        lambda chunks: [[0.1, 0.2, 0.3]]
    )

    class FakeCollection:
        pass

    fake_collection = FakeCollection()

    monkeypatch.setattr(
        ingestion,
        "get_vector_store",
        lambda: fake_collection
    )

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

    registered_documents = []

    def fake_register_document(**kwargs):
        registered_documents.append(kwargs)
        return kwargs

    monkeypatch.setattr(
        ingestion,
        "register_document",
        fake_register_document
    )

    result = ingestion.ingest_pdf(pdf_path)

    assert result == 1

    assert fake_collection.documents == [
        "Artificial Intelligence is a field of computer science."
    ]

    assert fake_collection.embeddings == [
        [0.1, 0.2, 0.3]
    ]

    assert fake_collection.metadatas == [
        {
            "document_id": expected_document_id,
            "source": "sample.pdf",
            "page_number": 1,
            "chunk_index": 0
        }
    ]

    assert len(registered_documents) == 1

    assert registered_documents[0]["document_id"] == (
        expected_document_id
    )

    assert registered_documents[0]["source"] == "sample.pdf"

    assert registered_documents[0]["chunk_count"] == 1


def test_ingest_pdf_empty_text(monkeypatch, tmp_path):

    pdf_path = tmp_path / "empty.pdf"
    pdf_path.write_bytes(b"empty PDF test content")

    monkeypatch.setattr(
        ingestion,
        "get_document",
        lambda document_id: None
    )

    monkeypatch.setattr(
        ingestion,
        "extract_pages_from_pdf",
        lambda pdf_path: []
    )

    with pytest.raises(
        ValueError,
        match="No extractable text found"
    ):
        ingestion.ingest_pdf(pdf_path)


def test_ingest_pdf_no_chunks(monkeypatch, tmp_path):

    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"sample PDF test content")

    monkeypatch.setattr(
        ingestion,
        "get_document",
        lambda document_id: None
    )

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

    monkeypatch.setattr(
        ingestion,
        "split_text_into_chunks",
        lambda text: []
    )

    with pytest.raises(
        ValueError,
        match="No text chunks were generated"
    ):
        ingestion.ingest_pdf(pdf_path)


def test_duplicate_pdf_not_ingested(monkeypatch, tmp_path):

    pdf_path = tmp_path / "duplicate.pdf"
    pdf_content = b"Already registered PDF"
    pdf_path.write_bytes(pdf_content)

    expected_document_id = hashlib.sha256(
        pdf_content
    ).hexdigest()

    monkeypatch.setattr(
        ingestion,
        "get_document",
        lambda document_id: {
            "document_id": document_id,
            "source": "duplicate.pdf"
        }
    )

    def should_not_extract(pdf_path):
        pytest.fail("Duplicate PDF should not be extracted.")

    monkeypatch.setattr(
        ingestion,
        "extract_pages_from_pdf",
        should_not_extract
    )

    result = ingestion.ingest_pdf(pdf_path)

    assert result == 0


def test_calculate_document_id(tmp_path):

    pdf_path = tmp_path / "sample.pdf"
    content = b"Testing SHA-256 document ID"

    pdf_path.write_bytes(content)

    expected_id = hashlib.sha256(content).hexdigest()

    result = ingestion.calculate_document_id(pdf_path)

    assert result == expected_id


def test_calculate_document_id_missing_file(tmp_path):

    pdf_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        ingestion.calculate_document_id(pdf_path)


def test_calculate_document_id_invalid_extension(tmp_path):

    file_path = tmp_path / "sample.txt"
    file_path.write_text("Not a PDF", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="Only PDF files are supported"
    ):
        ingestion.calculate_document_id(file_path)
