
import json
import re
from pathlib import Path

import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = Path("data/processed/regulatory_chunks.jsonl")
INDEX_FILE = Path("data/processed/regulatory.index")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

RETRIEVAL_K = 10
RRF_K = 60

QUERY = (
    "Which Officially Valid Documents can be used "
    "for customer identification?"
)

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

# 1. Load records and FAISS index
with CHUNKS_FILE.open("r", encoding="utf-8") as file:
    records = [json.loads(line) for line in file if line.strip()]

index = faiss.read_index(str(INDEX_FILE))

if index.ntotal != len(records):
    raise ValueError("Index and chunk count do not match.")

# 2. Semantic search
model = SentenceTransformer(MODEL_NAME)

query_embedding = model.encode(
    [QUERY],
    normalize_embeddings=True,
    convert_to_numpy=True,
)

semantic_scores, semantic_indices = index.search(
    query_embedding,
    min(RETRIEVAL_K, len(records)),
)

# 3. BM25 search
tokenized_chunks = [
    tokenize(record["chunk_text"])
    for record in records
]

bm25 = BM25Okapi(tokenized_chunks)

bm25_scores = bm25.get_scores(tokenize(QUERY))

bm25_indices = sorted(
    range(len(records)),
    key=lambda i: bm25_scores[i],
    reverse=True,
)[:RETRIEVAL_K]

# 4. Display semantic results
print("\n" + "=" * 70)
print("SEMANTIC SEARCH - TOP 10")
print("=" * 70)

for rank, idx in enumerate(semantic_indices[0], start=1):
    if idx < 0:
        continue

    record = records[int(idx)]

    print(
        f"\nRank: {rank} | Score: "
        f"{semantic_scores[0][rank - 1]:.4f}"
    )
    print("Chunk ID:", record["chunk_id"])
    print("Page:", record["page_number"])
    print("Text:", record["chunk_text"][:350])

# 5. Display BM25 results
print("\n" + "=" * 70)
print("BM25 SEARCH - TOP 10")
print("=" * 70)

for rank, idx in enumerate(bm25_indices, start=1):
    record = records[idx]

    print(f"\nRank: {rank} | Score: {bm25_scores[idx]:.4f}")
    print("Chunk ID:", record["chunk_id"])
    print("Page:", record["page_number"])
    print("Text:", record["chunk_text"][:350])

# 6. RRF fusion
fused_scores = {}

for rank, idx in enumerate(semantic_indices[0], start=1):
    if idx >= 0:
        idx = int(idx)
        fused_scores[idx] = fused_scores.get(idx, 0) + (
            1 / (RRF_K + rank)
        )

for rank, idx in enumerate(bm25_indices, start=1):
    fused_scores[idx] = fused_scores.get(idx, 0) + (
        1 / (RRF_K + rank)
    )

fused_indices = sorted(
    fused_scores,
    key=lambda idx: fused_scores[idx],
    reverse=True,
)[:10]

print("\n" + "=" * 70)
print("RRF FUSION - TOP 10")
print("=" * 70)

for rank, idx in enumerate(fused_indices, start=1):
    record = records[idx]

    print(f"\nRank: {rank} | RRF Score: {fused_scores[idx]:.5f}")
    print("Chunk ID:", record["chunk_id"])
    print("Page:", record["page_number"])
    print("Text:", record["chunk_text"][:350])

# 7. Check the expected OVD chunk
target_id = "RBI001_P007_C03"

target_indices = [
    i for i, record in enumerate(records)
    if record["chunk_id"] == target_id
]

print("\n" + "=" * 70)
print("TARGET CHUNK DIAGNOSTIC")
print("=" * 70)

if target_indices:
    target_idx = target_indices[0]

    semantic_rank = (
        list(semantic_indices[0]).index(target_idx) + 1
        if target_idx in semantic_indices[0]
        else "Not in top 10"
    )

    bm25_rank = (
        bm25_indices.index(target_idx) + 1
        if target_idx in bm25_indices
        else "Not in top 10"
    )

    rrf_rank = (
        fused_indices.index(target_idx) + 1
        if target_idx in fused_indices
        else "Not in top 10"
    )

    print("Target:", target_id)
    print("Semantic rank:", semantic_rank)
    print("BM25 rank:", bm25_rank)
    print("RRF rank:", rrf_rank)
    print("Text:", records[target_idx]["chunk_text"][:700])

else:
    print("Target chunk not found in JSONL.")