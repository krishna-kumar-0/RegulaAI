
import json
import re
from pathlib import Path

import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = Path("data/processed/regulatory_chunks.jsonl")
INDEX_FILE = Path("data/processed/regulatory.index")
QUERIES_FILE = Path("evaluation_queries.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RETRIEVAL_K = 10
TOP_K = 5
RRF_K = 60


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def main():
    with CHUNKS_FILE.open("r", encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    with QUERIES_FILE.open("r", encoding="utf-8") as file:
        test_cases = json.load(file)

    index = faiss.read_index(str(INDEX_FILE))

    if index.ntotal != len(records):
        raise ValueError("FAISS index and chunk records do not match.")

    bm25 = BM25Okapi([
        tokenize(record["chunk_text"])
        for record in records
    ])

    model = SentenceTransformer(MODEL_NAME)

    total_hits = 0

    for case in test_cases:
        query = case["query"]
        relevant_ids = set(case["relevant_chunk_ids"])

        # Semantic retrieval
        query_vector = model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        _, semantic_indices = index.search(
            query_vector,
            min(RETRIEVAL_K, len(records)),
        )

        # BM25 retrieval
        bm25_scores = bm25.get_scores(tokenize(query))

        bm25_indices = sorted(
            range(len(records)),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )[:RETRIEVAL_K]

        # Reciprocal Rank Fusion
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
        )

        top_indices = ranked_indices[:TOP_K]

        retrieved_ids = {
            records[idx]["chunk_id"]
            for idx in top_indices
        }

        hits = relevant_ids.intersection(retrieved_ids)
        total_hits += len(hits)

        print("\n" + "=" * 60)
        print(f"Query: {query}")
        print(f"Expected relevant IDs: {sorted(relevant_ids)}")
        print(f"Retrieved IDs: {[records[i]['chunk_id'] for i in top_indices]}")
        print(f"Relevant chunks found: {len(hits)} / {len(relevant_ids)}")

    total_relevant = sum(
        len(case["relevant_chunk_ids"])
        for case in test_cases
    )

    recall = total_hits / total_relevant if total_relevant else 0

    print("\n" + "=" * 60)
    print(f"Overall Recall@{TOP_K}: {recall:.2%}")
    print(f"Queries evaluated: {len(test_cases)}")


if __name__ == "__main__":
    main()
