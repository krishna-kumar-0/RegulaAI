
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

CHUNKS_FILE = Path("data/processed/regulatory_chunks.jsonl")
TOP_K = 5


def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b\w+\b", text.lower())


def main():
    with CHUNKS_FILE.open("r", encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    # Tokenize every document chunk
    tokenized_chunks = [
        tokenize(record["chunk_text"])
        for record in records
    ]

    # Build the BM25 keyword search index
    bm25 = BM25Okapi(tokenized_chunks)

    query = input("Ask a regulatory question: ").strip()

    if not query:
        print("Please enter a question.")
        return

    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)

    # Get indices of the top-scoring chunks
    top_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )[:TOP_K]

    print("\n" + "=" * 60)
    print("TOP BM25 KEYWORD MATCHES")
    print("=" * 60)

    for rank, idx in enumerate(top_indices, start=1):
        record = records[idx]

        print(f"\nResult {rank} | BM25 score: {scores[idx]:.4f}")
        print(f"Document: {record['title']}")
        print(f"Page: {record['page_number']}")
        print(f"Chunk ID: {record['chunk_id']}")
        print(f"Text:\n{record['chunk_text']}")


if __name__ == "__main__":
    main()
