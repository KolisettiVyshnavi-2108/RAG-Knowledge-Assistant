
from pathlib import Path

from src.document_processor import extract_pages_from_pdf
from src.chunker import split_text_into_chunks
from src.embeddings import generate_embeddings
from src.vector_store import get_vector_store, add_documents


def ingest_pdf(pdf_path: str | Path) -> int:
    """
    Process a PDF page by page and store its chunks
    and embeddings in ChromaDB.

    Returns:
        Number of chunks stored.
    """

    pdf_path = Path(pdf_path)

    # Step 1: Extract individual PDF pages
    pages = extract_pages_from_pdf(pdf_path)

    if not pages:
        raise ValueError("No extractable text found in the PDF.")

    # Step 2: Split each page into chunks
    chunks = []
    metadatas = []

    for page in pages:

        page_chunks = split_text_into_chunks(page["text"])

        for chunk in page_chunks:

            chunks.append(chunk)

            metadatas.append({
                "source": pdf_path.name,
                "page_number": page["page_number"],
                "chunk_index": len(chunks) - 1
            })

    if not chunks:
        raise ValueError("No text chunks were generated.")

    # Step 3: Generate Cohere embeddings
    embeddings = generate_embeddings(chunks)

    # Step 4: Initialize ChromaDB
    collection = get_vector_store()

    # Step 5: Store chunks, embeddings and metadata
    add_documents(
        collection=collection,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(chunks)
