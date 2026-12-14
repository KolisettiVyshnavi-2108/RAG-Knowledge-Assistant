
import hashlib
from pathlib import Path

from src.document_processor import extract_pages_from_pdf
from src.chunker import split_text_into_chunks
from src.embeddings import generate_embeddings
from src.vector_store import get_vector_store, add_documents
from src.document_manager import register_document, get_document


def calculate_document_id(pdf_path: str | Path) -> str:
    """Generate a SHA-256 ID based on PDF contents."""

    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            "Only PDF files are supported."
        )

    file_hash = hashlib.sha256()

    with pdf_path.open("rb") as pdf_file:
        for block in iter(
            lambda: pdf_file.read(1024 * 1024),
            b""
        ):
            file_hash.update(block)

    return file_hash.hexdigest()


def ingest_pdf(
    pdf_path: str | Path,
    source_name: str | None = None
) -> int:
    """
    Ingest a PDF into ChromaDB and register it.

    Duplicate PDFs are skipped.

    source_name preserves the original uploaded filename,
    even when the stored filename is based on SHA-256.

    Returns:
        Number of chunks stored, or 0 for a duplicate.
    """

    pdf_path = Path(pdf_path)

    # Step 1: Calculate document ID
    document_id = calculate_document_id(pdf_path)

    # Step 2: Determine original filename
    original_filename = source_name or pdf_path.name

    # Step 3: Check for duplicates
    existing_document = get_document(document_id)

    if existing_document is not None:
        return 0

    # Step 4: Extract PDF pages
    pages = extract_pages_from_pdf(pdf_path)

    if not pages:
        raise ValueError(
            "No extractable text found in the PDF."
        )

    # Step 5: Generate chunks and metadata
    chunks = []
    metadatas = []

    for page in pages:

        page_chunks = split_text_into_chunks(
            page["text"]
        )

        for chunk in page_chunks:

            chunks.append(chunk)

            metadatas.append({
                "document_id": document_id,
                "source": original_filename,
                "page_number": page["page_number"],
                "chunk_index": len(chunks) - 1
            })

    if not chunks:
        raise ValueError(
            "No text chunks were generated."
        )

    # Step 6: Generate embeddings
    embeddings = generate_embeddings(chunks)

    if len(embeddings) != len(chunks):
        raise ValueError(
            "Number of embeddings does not match number of chunks."
        )

    # Step 7: Initialize vector store
    collection = get_vector_store()

    # Step 8: Store chunks
    add_documents(
        collection=collection,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )

    # Step 9: Register document
    chunk_count = len(chunks)

    register_document(
        document_id=document_id,
        source=original_filename,
        stored_path=pdf_path,
        chunk_count=chunk_count
    )

    return chunk_count
