
from src.document_processor import extract_text_from_pdf
from src.chunker import split_text_into_chunks

# Step 1: Extract text from PDF
pdf_path = "data/documents/sample.pdf"

extracted_text = extract_text_from_pdf(pdf_path)

print("PDF text extracted successfully!")
print("Total extracted characters:", len(extracted_text))

# Step 2: Split extracted text into chunks
chunks = split_text_into_chunks(extracted_text)

print("\nText chunking completed!")
print("Total chunks:", len(chunks))

# Step 3: Display each chunk
for index, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {index}:")
    print(chunk)

# Step 4: Validate the pipeline
assert extracted_text.strip() != ""
assert len(chunks) > 0

print("\nPDF extraction + chunking pipeline passed!")
