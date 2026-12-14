
import chromadb
import hashlib
import json

from src.config import TOP_K, VECTORSTORE_DIR


def get_vector_store():
    """
    Initialize and return the persistent ChromaDB collection.
    """

    client = chromadb.PersistentClient(
        path=str(VECTORSTORE_DIR)
    )

    collection = client.get_or_create_collection(
        name="rag_documents",
        metadata={"hnsw:space": "cosine"}
    )

    return collection


def generate_chunk_id(
    document: str,
    metadata: dict
) -> str:
    """
    Generate a stable unique ID for each document chunk.
    """

    document_id = metadata.get("document_id")
    page_number = metadata.get("page_number")
    chunk_index = metadata.get("chunk_index")

    if (
        document_id is not None
        and page_number is not None
        and chunk_index is not None
    ):
        unique_value = (
            f"{document_id}_{page_number}_{chunk_index}"
        )

    else:
        source = metadata.get("source", "unknown")

        if (
            page_number is not None
            and chunk_index is not None
        ):
            unique_value = (
                f"{source}_{page_number}_{chunk_index}"
            )
        else:
            unique_value = json.dumps(
                {
                    "metadata": metadata,
                    "document": document
                },
                sort_keys=True
            )

    return hashlib.sha256(
        unique_value.encode("utf-8")
    ).hexdigest()


def add_documents(
    collection,
    documents: list,
    embeddings: list,
    metadatas: list
) -> None:
    """
    Add or update document chunks in ChromaDB.
    """

    if not documents:
        return

    if len(documents) != len(embeddings):
        raise ValueError(
            "Documents and embeddings count mismatch."
        )

    if len(documents) != len(metadatas):
        raise ValueError(
            "Documents and metadata count mismatch."
        )

    ids = [
        generate_chunk_id(document, metadata)
        for document, metadata in zip(
            documents,
            metadatas
        )
    ]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )


def search_documents(
    collection,
    query_embedding,
    n_results=TOP_K,
    where=None
) -> dict:
    """
    Search for relevant document chunks.

    When a metadata filter is provided, only matching
    document chunks are searched.
    """

    if query_embedding is None or len(query_embedding) == 0:
        raise ValueError(
            "Query embedding cannot be empty."
        )

    if n_results <= 0:
        raise ValueError(
            "n_results must be greater than zero."
        )

    if where:
        matching_documents = collection.get(
            where=where,
            include=[]
        )

        available_count = len(
            matching_documents["ids"]
        )

    else:
        available_count = collection.count()

    if available_count == 0:
        return {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, available_count),
        where=where
    )

    return results


def delete_documents_by_document_id(
    collection,
    document_id: str
) -> int:
    """
    Delete all chunks belonging to a specific PDF.

    Returns:
        Number of deleted chunks.
    """

    if not document_id or not document_id.strip():
        raise ValueError(
            "Document ID cannot be empty."
        )

    matching_documents = collection.get(
        where={
            "document_id": document_id
        },
        include=[]
    )

    chunk_ids = matching_documents["ids"]

    if not chunk_ids:
        return 0

    collection.delete(
        ids=chunk_ids
    )

    return len(chunk_ids)
