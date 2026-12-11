
import cohere

from src.config import COHERE_CHAT_MODEL
from src.settings import COHERE_API_KEY


def generate_answer(
    query: str,
    reranked_documents: list[dict]
) -> str:
    """
    Generate an answer using Cohere Chat API,
    grounded in the retrieved and reranked documents.

    Args:
        query: User's question.
        reranked_documents: Documents returned by reranking.

    Returns:
        Generated answer as a string.
    """

    # Step 1: Validate user query
    if not query or not query.strip():
        raise ValueError("User query cannot be empty.")

    # Step 2: Handle empty document context
    if not reranked_documents:
        return "Answer not found in the provided documents."

    # Step 3: Validate API key
    if not COHERE_API_KEY:
        raise ValueError(
            "COHERE_API_KEY is missing. Please configure it in your .env file."
        )

    # Step 4: Prepare document context
    context_parts = []

    for document in reranked_documents:
        source = document.get("metadata") or {}
        source_name = source.get("source", "Unknown source")

        context_parts.append(
            f"Source: {source_name}\n"
            f"Content: {document['document']}"
        )

    context = "\n\n".join(context_parts)

    # Step 5: Prepare system instructions
    system_message = """
    You are a reliable document-based question answering assistant.

    Answer the user's question using only the information
    available in the provided document context.

    Rules:
    1. Do not use outside knowledge.
    2. Do not invent facts or unsupported information.
    3. If the answer is not available in the context,
       respond exactly:
       "Answer not found in the provided documents."
    4. Give clear and relevant answers.
    5. Mention the source name when appropriate.
    """

    # Step 6: Prepare user message
    user_message = f"""
    Document Context:

    {context}

    User Question:

    {query}

    Answer based only on the document context.
    """

    # Step 7: Initialize Cohere client
    client = cohere.ClientV2(api_key=COHERE_API_KEY)

    # Step 8: Call Cohere Chat API
    response = client.chat(
        model=COHERE_CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_message
            },
            {
                "role": "user",
                "content": user_message
            }
        ]
    )

    # Step 9: Extract generated answer
    answer = response.message.content[0].text

    return answer.strip()
