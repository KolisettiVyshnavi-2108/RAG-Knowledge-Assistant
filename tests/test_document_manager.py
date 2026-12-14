
import pytest
from unittest.mock import MagicMock

from src import document_manager


def test_load_empty_registry(tmp_path, monkeypatch):

    registry_path = tmp_path / "document_registry.json"

    monkeypatch.setattr(
        document_manager,
        "REGISTRY_PATH",
        registry_path
    )

    assert document_manager.load_registry() == {
        "documents": []
    }


def test_register_document(tmp_path, monkeypatch):

    registry_path = tmp_path / "document_registry.json"

    monkeypatch.setattr(
        document_manager,
        "REGISTRY_PATH",
        registry_path
    )

    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"sample")

    monkeypatch.setattr(
        document_manager,
        "BASE_DIR",
        tmp_path
    )

    result = document_manager.register_document(
        document_id="abc123",
        source="sample.pdf",
        stored_path=pdf_path,
        chunk_count=5
    )

    assert result["document_id"] == "abc123"
    assert result["source"] == "sample.pdf"
    assert result["chunk_count"] == 5

    assert len(
        document_manager.list_documents()
    ) == 1


def test_duplicate_registration(tmp_path, monkeypatch):

    registry_path = tmp_path / "document_registry.json"

    monkeypatch.setattr(
        document_manager,
        "REGISTRY_PATH",
        registry_path
    )

    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"sample")

    monkeypatch.setattr(
        document_manager,
        "BASE_DIR",
        tmp_path
    )

    first = document_manager.register_document(
        "abc123",
        "sample.pdf",
        pdf_path,
        5
    )

    second = document_manager.register_document(
        "abc123",
        "sample.pdf",
        pdf_path,
        5
    )

    assert first == second

    assert len(
        document_manager.list_documents()
    ) == 1


def test_get_document(tmp_path, monkeypatch):

    registry_path = tmp_path / "document_registry.json"

    monkeypatch.setattr(
        document_manager,
        "REGISTRY_PATH",
        registry_path
    )

    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"sample")

    monkeypatch.setattr(
        document_manager,
        "BASE_DIR",
        tmp_path
    )

    document_manager.register_document(
        "abc123",
        "sample.pdf",
        pdf_path,
        5
    )

    result = document_manager.get_document("abc123")

    assert result is not None
    assert result["source"] == "sample.pdf"

    assert document_manager.get_document(
        "unknown"
    ) is None


def test_remove_document_record(tmp_path, monkeypatch):

    registry_path = tmp_path / "document_registry.json"

    monkeypatch.setattr(
        document_manager,
        "REGISTRY_PATH",
        registry_path
    )

    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"sample")

    monkeypatch.setattr(
        document_manager,
        "BASE_DIR",
        tmp_path
    )

    document_manager.register_document(
        "abc123",
        "sample.pdf",
        pdf_path,
        5
    )

    removed = document_manager.remove_document_record(
        "abc123"
    )

    assert removed["document_id"] == "abc123"
    assert document_manager.list_documents() == []


def test_invalid_registry_format(tmp_path, monkeypatch):

    registry_path = tmp_path / "document_registry.json"

    registry_path.write_text(
        "[]",
        encoding="utf-8"
    )

    monkeypatch.setattr(
        document_manager,
        "REGISTRY_PATH",
        registry_path
    )

    with pytest.raises(
        ValueError,
        match="Invalid document registry format"
    ):
        document_manager.load_registry()


# --------------------------------------------------
# Helper for document deletion tests
# --------------------------------------------------

def setup_deletion_test(tmp_path, monkeypatch, create_pdf=True):

    base_dir = tmp_path

    documents_dir = base_dir / "data" / "documents"

    documents_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    registry_path = base_dir / "data" / "document_registry.json"

    pdf_path = documents_dir / "sample.pdf"

    if create_pdf:
        pdf_path.write_bytes(b"sample PDF content")

    monkeypatch.setattr(
        document_manager,
        "BASE_DIR",
        base_dir
    )

    monkeypatch.setattr(
        document_manager,
        "DOCUMENTS_DIR",
        documents_dir
    )

    monkeypatch.setattr(
        document_manager,
        "REGISTRY_PATH",
        registry_path
    )

    document_manager.register_document(
        document_id="abc123",
        source="sample.pdf",
        stored_path=pdf_path,
        chunk_count=3
    )

    collection = MagicMock()

    collection.get.return_value = {
        "ids": ["chunk_1", "chunk_2", "chunk_3"]
    }

    monkeypatch.setattr(
        document_manager,
        "get_vector_store",
        lambda: collection
    )

    monkeypatch.setattr(
        document_manager,
        "delete_documents_by_document_id",
        lambda collection, document_id: 3
    )

    return pdf_path, collection


# --------------------------------------------------
# Complete document deletion tests
# --------------------------------------------------

def test_delete_document_success(tmp_path, monkeypatch):

    pdf_path, collection = setup_deletion_test(
        tmp_path,
        monkeypatch
    )

    result = document_manager.delete_document(
        "abc123"
    )

    assert result["document_id"] == "abc123"
    assert result["source"] == "sample.pdf"
    assert result["deleted_chunks"] == 3
    assert result["file_deleted"] is True

    assert not pdf_path.exists()

    assert document_manager.get_document(
        "abc123"
    ) is None


def test_delete_document_empty_id():

    with pytest.raises(
        ValueError,
        match="Document ID cannot be empty"
    ):

        document_manager.delete_document("")


def test_delete_document_not_found(tmp_path, monkeypatch):

    monkeypatch.setattr(
        document_manager,
        "REGISTRY_PATH",
        tmp_path / "document_registry.json"
    )

    with pytest.raises(
        ValueError,
        match="Document not found"
    ):

        document_manager.delete_document(
            "unknown"
        )


def test_delete_document_invalid_path(tmp_path, monkeypatch):

    base_dir = tmp_path

    documents_dir = base_dir / "data" / "documents"
    documents_dir.mkdir(parents=True)

    outside_pdf = base_dir / "outside.pdf"
    outside_pdf.write_bytes(b"sample")

    monkeypatch.setattr(
        document_manager,
        "BASE_DIR",
        base_dir
    )

    monkeypatch.setattr(
        document_manager,
        "DOCUMENTS_DIR",
        documents_dir
    )

    monkeypatch.setattr(
        document_manager,
        "REGISTRY_PATH",
        base_dir / "data" / "document_registry.json"
    )

    document_manager.register_document(
        "abc123",
        "outside.pdf",
        outside_pdf,
        3
    )

    collection = MagicMock()

    monkeypatch.setattr(
        document_manager,
        "get_vector_store",
        lambda: collection
    )

    with pytest.raises(
        ValueError,
        match="Invalid document path"
    ):

        document_manager.delete_document(
            "abc123"
        )

    assert outside_pdf.exists()

    assert document_manager.get_document(
        "abc123"
    ) is not None

    collection.get.assert_not_called()


def test_delete_document_missing_pdf_file(tmp_path, monkeypatch):

    setup_deletion_test(
        tmp_path,
        monkeypatch,
        create_pdf=False
    )

    result = document_manager.delete_document(
        "abc123"
    )

    assert result["deleted_chunks"] == 3
    assert result["file_deleted"] is True

    assert document_manager.get_document(
        "abc123"
    ) is None
