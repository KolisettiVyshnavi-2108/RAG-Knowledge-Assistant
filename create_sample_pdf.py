
from pathlib import Path
from pypdf import PdfWriter
from reportlab.pdfgen import canvas

output_path = Path("data/documents/sample.pdf")

output_path.parent.mkdir(parents=True, exist_ok=True)

pdf = canvas.Canvas(str(output_path))
pdf.drawString(72, 750, "RAG Knowledge Assistant")
pdf.drawString(72, 720, "Retrieval Augmented Generation combines")
pdf.drawString(72, 690, "document retrieval with language model generation.")
pdf.save()

print("Sample PDF created:", output_path)
