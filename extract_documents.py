
import csv
import json
from pathlib import Path

import pymupdf

# Project folders
REGISTRY_FILE = Path("source_registry.csv")
PDF_FOLDER = Path("data/raw")
OUTPUT_FILE = Path("data/processed/regulatory_chunks.jsonl")

# Chunk configuration
CHUNK_SIZE = 1800
CHUNK_OVERLAP = 250


def split_into_chunks(text):
    """Split page text into overlapping character-based chunks."""
    text = " ".join(text.split())
    chunks = []

    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def main():
    if not REGISTRY_FILE.exists():
        print("ERROR: source_registry.csv not found.")
        return

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with REGISTRY_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        documents = list(csv.DictReader(file))

    if not documents:
        print("ERROR: No documents found in the registry.")
        return

    total_chunks = 0

    with OUTPUT_FILE.open("w", encoding="utf-8") as output:
        for document in documents:
            pdf_path = PDF_FOLDER / document["local_filename"]

            if not pdf_path.exists():
                print(f"WARNING: Missing PDF: {pdf_path}")
                continue

            print(f"\nProcessing: {pdf_path.name}")

            with pymupdf.open(pdf_path) as pdf:
                for page_index, page in enumerate(pdf):
                    page_text = page.get_text("text")

                    if not page_text.strip():
                        continue

                    chunks = split_into_chunks(page_text)

                    for chunk_index, chunk_text in enumerate(chunks):
                        record = {
                            "chunk_id": (
                                f'{document["document_id"]}'
                                f'_P{page_index + 1:03d}'
                                f'_C{chunk_index + 1:02d}'
                            ),
                            "document_id": document["document_id"],
                            "title": document["title"],
                            "rbi_reference_number": (
                                document["rbi_reference_number"]
                            ),
                            "source_url": document["source_url"],
                            "updated_as_of": document["updated_as_of"],
                            "page_number": page_index + 1,
                            "chunk_text": chunk_text,
                        }

                        output.write(
                            json.dumps(record, ensure_ascii=False) + "\n"
                        )
                        total_chunks += 1

            print(f"Finished: {pdf_path.name}")

    print("\n" + "=" * 45)
    print(f"Total chunks created: {total_chunks}")
    print(f"Output saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
