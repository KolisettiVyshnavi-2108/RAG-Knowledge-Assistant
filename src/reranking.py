
import cohere

from src.config import COHERE_RERANK_MODEL
from src.settings import COHERE_API_KEY


def rerank_documents(
    query: str,
    retrieval_results: dict,
    top_n: int | None = None
) -> list[dict]:
    """
    Rerank retrieved document chunks using Cohere Rerank.

    Args:
        query: Original user question.
        retrieval_results: Results returned by ChromaDB retrieval.
        top_n: Number of top-ranked documents to return.
              If None, return all reranked documents.

    Returns:
        List of documents sorted by relevance score.
    """

    # Step 1: Validate user query
    if not query or not query.strip():
        raise ValueError("User query cannot be empty.")

    # Step 2: Extract retrieved documents
    documents = retrieval_results.get("documents", [[]])[0]

    if not documents:
        return []

    # Step 3: Validate top_n
    if top_n is not None and top_n <= 0:
        raise ValueError("top_n must be greater than zero.")

    if top_n is not None:
        top_n = min(top_n, len(documents))

    # Step 4: Validate API key
    if not COHERE_API_KEY:
        raise ValueError(
            "COHERE_API_KEY is missing. Please configure it in your .env file."
        )

    # Step 5: Initialize Cohere client
    client = cohere.ClientV2(api_key=COHERE_API_KEY)

    # Step 6: Call Cohere Rerank API
    response = client.rerank(
        model=COHERE_RERANK_MODEL,
        query=query,
        documents=documents,
        top_n=top_n
    )

    # Step 7: Prepare ranked results
    ids = retrieval_results.get("ids", [[]])[0]
    metadatas = retrieval_results.get("metadatas", [[]])[0]
    distances = retrieval_results.get("distances", [[]])[0]

    ranked_documents = []

    for rank, result in enumerate(response.results, start=1):
        index = result.index

        ranked_documents.append({
            "rank": rank,
            "id": ids[index] if index < len(ids) else None,
            "document": documents[index],
            "metadata": (
                metadatas[index]
                if index < len(metadatas)
                else None
            ),
            "distance": (
                distances[index]
                if index < len(distances)
                else None
            ),
            "relevance_score": result.relevance_score
        })

    return ranked_documents
