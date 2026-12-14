
import json
from datetime import datetime, timezone
from pathlib import Path

from src.config import BASE_DIR, DOCUMENTS_DIR
from src.vector_store import (
    get_vector_store,
    delete_documents_by_document_id
)


# Registry file location
REGISTRY_PATH = DOCUMENTS_DIR.parent / "document_registry.json"


def load_registry() -> dict:
    """Load the document registry."""

    if not REGISTRY_PATH.exists():
        return {"documents": []}

    with REGISTRY_PATH.open("r", encoding="utf-8") as file:
        registry = json.load(file)

    if not isinstance(registry, dict):
        raise ValueError("Invalid document registry format.")

    if not isinstance(registry.get("documents"), list):
        raise ValueError("Invalid documents list in registry.")

    return registry


def save_registry(registry: dict) -> None:
    """Save the registry using a temporary file."""

    REGISTRY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = REGISTRY_PATH.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            registry,
            file,
            indent=4,
            ensure_ascii=False
        )

    temporary_path.replace(REGISTRY_PATH)


def list_documents() -> list:
    """Return registered documents, newest first."""

    registry = load_registry()

    return sorted(
        registry["documents"],
        key=lambda document: document.get("uploaded_at", ""),
        reverse=True
    )


def get_document(document_id: str) -> dict | None:
    """Find a document using its unique ID."""

    registry = load_registry()

    for document in registry["documents"]:
        if document.get("document_id") == document_id:
            return document

    return None


def register_document(
    document_id: str,
    source: str,
    stored_path: str | Path,
    chunk_count: int
) -> dict:
    """Register a successfully ingested PDF."""

    if not document_id:
        raise ValueError("Document ID cannot be empty.")

    if chunk_count < 0:
        raise ValueError("Chunk count cannot be negative.")

    stored_path = Path(stored_path).resolve()

    try:
        relative_path = stored_path.relative_to(
            BASE_DIR.resolve()
        )
    except ValueError as error:
        raise ValueError(
            "Stored PDF must be inside the project directory."
        ) from error

    registry = load_registry()

    for document in registry["documents"]:
        if document.get("document_id") == document_id:
            return document

    document_record = {
        "document_id": document_id,
        "source": source,
        "stored_path": relative_path.as_posix(),
        "chunk_count": chunk_count,
        "uploaded_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    registry["documents"].append(document_record)

    save_registry(registry)

    return document_record


def remove_document_record(document_id: str) -> dict | None:
    """Remove a document entry from the registry."""

    registry = load_registry()

    for index, document in enumerate(registry["documents"]):

        if document.get("document_id") == document_id:

            removed_document = registry["documents"].pop(index)

            save_registry(registry)

            return removed_document

    return None


def delete_document(document_id: str) -> dict:
    """
    Delete a registered PDF, its vector chunks,
    and its registry entry.
    """

    if not document_id or not document_id.strip():
        raise ValueError("Document ID cannot be empty.")

    # Step 1: Find the document
    document = get_document(document_id)

    if document is None:
        raise ValueError("Document not found in registry.")

    # Step 2: Validate the stored PDF path
    stored_path = (
        BASE_DIR / document["stored_path"]
    ).resolve()

    documents_directory = DOCUMENTS_DIR.resolve()

    try:
        stored_path.relative_to(documents_directory)
    except ValueError as error:
        raise ValueError(
            "Invalid document path. Deletion is restricted "
            "to the documents directory."
        ) from error

    # Step 3: Delete vector chunks
    collection = get_vector_store()

    deleted_chunks = delete_documents_by_document_id(
        collection=collection,
        document_id=document_id
    )

    # Step 4: Delete the physical PDF
    if stored_path.exists():
        if not stored_path.is_file():
            raise ValueError(
                "Stored document path is not a file."
            )

        stored_path.unlink()

    # Step 5: Remove registry entry last
    removed_document = remove_document_record(document_id)

    if removed_document is None:
        raise RuntimeError(
            "PDF and vector chunks were deleted, "
            "but registry removal failed."
        )

    return {
        "document_id": document_id,
        "source": removed_document["source"],
        "deleted_chunks": deleted_chunks,
        "file_deleted": not stored_path.exists()
    }
