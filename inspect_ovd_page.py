
import fitz
from pathlib import Path

pdf_path = Path("data/raw/nbfc_kyc_2025.pdf")

with fitz.open(pdf_path) as pdf:
    # PDF page numbers are zero-indexed in PyMuPDF.
    page = pdf[6]
    text = page.get_text("text")

    print("PDF Page: 7")
    print("Extracted characters:", len(text))
    print("\nComplete page text:\n")
    print(text)
