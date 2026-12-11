
import cohere

from src.config import COHERE_EMBED_MODEL
from src.settings import COHERE_API_KEY


def generate_embeddings(
    texts: list[str],
    input_type: str = "search_document"
) -> list[list[float]]:
    """
    Generate embeddings using the Cohere Embed API.

    Args:
        texts: List of text chunks or user queries.
        input_type: Type of input.
                    search_document for document chunks.
                    search_query for user queries.

    Returns:
        List of embedding vectors.
    """

    # Step 1: Handle empty input
    if not texts:
        return []

    # Step 2: Validate API key
    if not COHERE_API_KEY:
        raise ValueError(
            "COHERE_API_KEY is missing. Please configure it in your .env file."
        )

    # Step 3: Validate input type
    valid_input_types = {
        "search_document",
        "search_query"
    }

    if input_type not in valid_input_types:
        raise ValueError(
            f"Invalid input_type: {input_type}. "
            f"Use 'search_document' or 'search_query'."
        )

    # Step 4: Initialize Cohere client
    client = cohere.ClientV2(api_key=COHERE_API_KEY)

    # Step 5: Prepare embedding storage
    all_embeddings = []

    # Cohere batch size
    batch_size = 96

    # Step 6: Generate embeddings in batches
    for start in range(0, len(texts), batch_size):

        batch = texts[start:start + batch_size]

        response = client.embed(
            texts=batch,
            model=COHERE_EMBED_MODEL,
            input_type=input_type,
            embedding_types=["float"]
        )

        # Step 7: Collect generated vectors
        all_embeddings.extend(response.embeddings.float)

    return all_embeddings
