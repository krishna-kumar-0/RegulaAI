
import json
import re
from pathlib import Path

import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = Path("data/processed/regulatory_chunks.jsonl")
INDEX_FILE = Path("data/processed/regulatory.index")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5
RETRIEVAL_K = 20
RRF_K = 60


def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b\w+\b", text.lower())


def retrieve_chunks(query, top_k=TOP_K):
    """Retrieve relevant regulatory chunks using hybrid search."""

    with CHUNKS_FILE.open("r", encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    index = faiss.read_index(str(INDEX_FILE))

    if index.ntotal != len(records):
        raise ValueError(
            "FAISS index size does not match the chunk records."
        )

    tokenized_chunks = [
        tokenize(record["chunk_text"])
        for record in records
    ]
    bm25 = BM25Okapi(tokenized_chunks)

    model = SentenceTransformer(MODEL_NAME)
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    _, semantic_indices = index.search(
        query_embedding,
        min(RETRIEVAL_K, len(records)),
    )

    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_indices = sorted(
        range(len(records)),
        key=lambda i: bm25_scores[i],
        reverse=True,
    )[:RETRIEVAL_K]

    fused_scores = {}

    for rank, idx in enumerate(semantic_indices[0], start=1):
        if idx >= 0:
            idx = int(idx)
            fused_scores[idx] = (
                fused_scores.get(idx, 0)
                + 1 / (RRF_K + rank)
            )

    for rank, idx in enumerate(bm25_indices, start=1):
        fused_scores[idx] = (
            fused_scores.get(idx, 0)
            + 1 / (RRF_K + rank)
        )

    ranked_indices = sorted(
        fused_scores,
        key=lambda idx: fused_scores[idx],
        reverse=True,
    )[:top_k]

    return [records[idx] for idx in ranked_indices]


def main():
    query = input("Ask a regulatory question: ").strip()

    if not query:
        print("Please enter a question.")
        return

    results = retrieve_chunks(query)

    print("\n" + "=" * 60)
    print("HYBRID SEARCH RESULTS (RRF)")
    print("=" * 60)

    for rank, record in enumerate(results, start=1):
        print(f"\nResult {rank}")
        print(f"Document: {record['title']}")
        print(f"Reference: {record['rbi_reference_number']}")
        print(f"Page: {record['page_number']}")
        print(f"Source: {record['source_url']}")
        print(f"Chunk ID: {record['chunk_id']}")
        print(f"Text:\n{record['chunk_text']}")


if __name__ == "__main__":
    main()
