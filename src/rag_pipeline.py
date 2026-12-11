from src.config import TOP_K
from src.retrieval import retrieve_documents
from src.reranking import rerank_documents
from src.generation import generate_answer


def answer_question(
    query: str,
    top_k: int = TOP_K,
    top_n: int = 3
) -> dict:

    if not query or not query.strip():
        raise ValueError("User query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if top_n <= 0:
        raise ValueError("top_n must be greater than zero.")

    # Step 1: Retrieve relevant documents
    retrieval_results = retrieve_documents(
        query=query,
        n_results=top_k
    )

    # Step 2: Rerank retrieved documents
    reranked_documents = rerank_documents(
        query=query,
        retrieval_results=retrieval_results,
        top_n=top_n
    )

    # Step 3: Generate final answer
    answer = generate_answer(
        query=query,
        reranked_documents=reranked_documents
    )

    # Step 4: Collect unique source citations
    sources = []

    for document in reranked_documents:
        metadata = document.get("metadata") or {}

        source_info = {
            "source": metadata.get("source", "Unknown source"),
            "page_number": metadata.get("page_number")
        }

        if source_info not in sources:
            sources.append(source_info)

    return {
        "question": query,
        "answer": answer,
        "sources": sources,
        "retrieved_count": len(
            retrieval_results.get("documents", [[]])[0]
        ),
        "reranked_count": len(reranked_documents)
    }