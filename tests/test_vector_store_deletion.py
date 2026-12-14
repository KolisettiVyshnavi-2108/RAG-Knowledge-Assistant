
import pytest
from unittest.mock import MagicMock

from src.vector_store import delete_documents_by_document_id


def test_delete_document_chunks_success():

    collection = MagicMock()

    collection.get.return_value = {
        "ids": ["chunk_1", "chunk_2", "chunk_3"]
    }

    deleted_count = delete_documents_by_document_id(
        collection,
        "document_123"
    )

    assert deleted_count == 3

    collection.get.assert_called_once_with(
        where={"document_id": "document_123"},
        include=[]
    )

    collection.delete.assert_called_once_with(
        ids=["chunk_1", "chunk_2", "chunk_3"]
    )


def test_delete_document_with_no_chunks():

    collection = MagicMock()

    collection.get.return_value = {
        "ids": []
    }

    deleted_count = delete_documents_by_document_id(
        collection,
        "document_123"
    )

    assert deleted_count == 0

    collection.delete.assert_not_called()


def test_delete_document_empty_id():

    collection = MagicMock()

    with pytest.raises(
        ValueError,
        match="Document ID cannot be empty"
    ):

        delete_documents_by_document_id(
            collection,
            ""
        )

    collection.get.assert_not_called()


def test_delete_document_whitespace_id():

    collection = MagicMock()

    with pytest.raises(
        ValueError,
        match="Document ID cannot be empty"
    ):

        delete_documents_by_document_id(
            collection,
            "   "
        )

    collection.get.assert_not_called()
