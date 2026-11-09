
from pathlib import Path
import pymupdf

# Locate the folder containing our regulatory PDFs
PDF_FOLDER = Path("data/raw")

# Find all PDF files in that folder
pdf_files = list(PDF_FOLDER.glob("*.pdf"))

if not pdf_files:
    print("No PDF files found. Check data/raw/")
else:
    for pdf_path in pdf_files:
        print("\n" + "=" * 60)
        print(f"File: {pdf_path.name}")

        # Open the PDF document
        with pymupdf.open(pdf_path) as doc:
            print(f"Number of pages: {len(doc)}")
            print(f"Metadata: {doc.metadata}")

            # Extract text from the first page
            if len(doc) > 0:
                first_page_text = doc[0].get_text()

                print("\nFirst page text preview:")
                print(first_page_text[:500])

                if first_page_text.strip():
                    print("\nText extraction: SUCCESS")
                else:
                    print("\nText extraction: NO TEXT FOUND")
