
from pathlib import Path
from pypdf import PdfReader


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """
    Extract text from all pages of a PDF file.

    Args:
        pdf_path: Path to the PDF document.

    Returns:
        Extracted text from the PDF.
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("The provided file is not a PDF.")

    reader = PdfReader(str(pdf_path))

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        if page_text.strip():
            extracted_pages.append(
                f"\n--- Page {page_number} ---\n{page_text}"
            )

    return "\n".join(extracted_pages)
def extract_pages_from_pdf(pdf_path: str | Path) -> list[dict]:
    """
    Extract text from each PDF page separately.

    Returns:
        A list containing page numbers and extracted text.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("The provided file is not a PDF.")

    reader = PdfReader(str(pdf_path))

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text() or ""

        if page_text.strip():
            extracted_pages.append({
                "page_number": page_number,
                "text": page_text.strip()
            })

    return extracted_pages