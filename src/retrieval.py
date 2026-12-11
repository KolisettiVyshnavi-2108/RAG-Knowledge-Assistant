
from src.embeddings import generate_embeddings
from src.vector_store import get_vector_store, search_documents
from src.config import TOP_K


def retrieve_documents(
    query: str,
    n_results: int = TOP_K
) -> dict:
    """
    Retrieve relevant document chunks for a user query.

    Args:
        query: User's question.
        n_results: Maximum number of relevant chunks to retrieve.

    Returns:
        Dictionary containing retrieved documents,
        metadata, IDs, and similarity distances.
    """

    # Step 1: Validate user query
    if not query or not query.strip():
        raise ValueError("User query cannot be empty.")

    # Step 2: Validate number of results
    if n_results <= 0:
        raise ValueError("n_results must be greater than zero.")

    # Step 3: Generate query embedding
    query_embeddings = generate_embeddings(
        [query],
        input_type="search_query"
    )

    if not query_embeddings:
        raise ValueError("Failed to generate query embedding.")

    # Step 4: Initialize ChromaDB collection
    collection = get_vector_store()

    # Step 5: Search for relevant document chunks
    results = search_documents(
        collection=collection,
        query_embedding=query_embeddings[0],
        n_results=n_results
    )

    # Step 6: Return retrieved results
    return results
