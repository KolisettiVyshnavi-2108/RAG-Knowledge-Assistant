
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


def generate_chunk_id(document, metadata=None):
    """
    Generate a stable and unique ID for each document chunk.

    When source, page_number and chunk_index are available,
    they identify the chunk independently of its text.

    Otherwise, use the document text and metadata as a fallback.
    """

    metadata = metadata or {}

    if all(
        key in metadata
        for key in ("source", "page_number", "chunk_index")
    ):

        identity = {
            "source": metadata["source"],
            "page_number": metadata["page_number"],
            "chunk_index": metadata["chunk_index"]
        }

    else:

        identity = {
            "metadata": metadata,
            "document": document
        }

    identity_string = json.dumps(
        identity,
        sort_keys=True,
        ensure_ascii=False
    )

    unique_hash = hashlib.sha256(
        identity_string.encode("utf-8")
    ).hexdigest()

    return f"chunk_{unique_hash}"


def add_documents(
    collection,
    documents,
    embeddings,
    metadatas=None
) -> None:
    """
    Add or update document chunks in ChromaDB.

    Duplicate chunk IDs are updated using upsert.
    """

    if not documents:
        return

    if len(documents) != len(embeddings):
        raise ValueError(
            "Number of documents must match number of embeddings."
        )

    if metadatas is not None and len(documents) != len(metadatas):
        raise ValueError(
            "Number of documents must match number of metadata entries."
        )

    if metadatas is None:
        metadatas = [{} for _ in documents]

    ids = [
        generate_chunk_id(document, metadata)
        for document, metadata in zip(documents, metadatas)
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
    n_results=TOP_K
) -> dict:
    """
    Search for the most relevant document chunks.
    """

    if not query_embedding:
        raise ValueError(
            "Query embedding cannot be empty."
        )

    if n_results <= 0:
        raise ValueError(
            "n_results must be greater than zero."
        )

    total_documents = collection.count()

    if total_documents == 0:
        return {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, total_documents)
    )

    return results
