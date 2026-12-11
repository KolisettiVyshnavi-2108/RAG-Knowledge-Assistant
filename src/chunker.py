
from src.config import CHUNK_SIZE, CHUNK_OVERLAP


def split_text_into_chunks(text: str) -> list[str]:
    """
    Split text into overlapping chunks.
    """

    if not text or not text.strip():
        return []

    if CHUNK_SIZE <= 0:
        raise ValueError("CHUNK_SIZE must be greater than zero.")

    if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError(
            "CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE."
        )

    chunks = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks
