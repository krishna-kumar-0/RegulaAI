
import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = Path("data/processed/regulatory_chunks.jsonl")
INDEX_FILE = Path("data/processed/regulatory.index")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5


def main():
    # Load document chunks and their source metadata
    with CHUNKS_FILE.open("r", encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    # Load the saved FAISS index
    index = faiss.read_index(str(INDEX_FILE))

    # Load the same model used to build the index
    model = SentenceTransformer(MODEL_NAME)

    query = input("Ask a regulatory question: ").strip()

    if not query:
        print("Please enter a question.")
        return

    # Convert the query into a vector
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    # Search for the five most similar chunks
    scores, indices = index.search(query_embedding, TOP_K)

    print("\n" + "=" * 60)
    print("TOP MATCHING REGULATORY PASSAGES")
    print("=" * 60)

    for rank, (score, idx) in enumerate(
        zip(scores[0], indices[0]), start=1
    ):
        if idx < 0:
            continue

        record = records[int(idx)]

        print(f"\nResult {rank} | Similarity: {score:.4f}")
        print(f"Document: {record['title']}")
        print(f"Reference: {record['rbi_reference_number']}")
        print(f"Page: {record['page_number']}")
        print(f"Source: {record['source_url']}")
        print(f"Chunk ID: {record['chunk_id']}")
        print(f"Text:\n{record['chunk_text']}")


if __name__ == "__main__":
    main()
