
from src.document_processor import extract_text_from_pdf

pdf_path = "data/documents/sample.pdf"

extracted_text = extract_text_from_pdf(pdf_path)

print("Extracted PDF Text:")
print("-------------------")
print(extracted_text)
