from src.embeddings import generate_embeddings
from src.vector_store import get_vector_store, search_documents
from src.document_manager import list_documents
from src.config import TOP_K


def retrieve_documents(
    query: str,
    n_results: int = TOP_K
) -> dict:
    """
    Retrieve relevant chunks only from registered documents.
    """

    if not query or not query.strip():
        raise ValueError("User query cannot be empty.")

    if n_results <= 0:
        raise ValueError("n_results must be greater than zero.")

    # Get currently registered documents.
    documents = list_documents()

    active_document_ids = [
        document["document_id"]
        for document in documents
        if document.get("document_id")
    ]

    # Return empty results if no active documents exist.
    if not active_document_ids:
        return {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }

    # Generate query embedding.
    query_embeddings = generate_embeddings(
        [query],
        input_type="search_query"
    )

    if not query_embeddings:
        raise ValueError("Failed to generate query embedding.")

    # Initialize ChromaDB.
    collection = get_vector_store()

    # Restrict retrieval to registered documents.
    results = search_documents(
        collection=collection,
        query_embedding=query_embeddings[0],
        n_results=n_results,
        where={
            "document_id": {
                "$in": active_document_ids
            }
        }
    )

    return results