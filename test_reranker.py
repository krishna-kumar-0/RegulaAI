from search_hybrid import retrieve_chunks
from reranker import load_reranker, rerank_chunks

QUESTION =(
    "whuch officially valid Documents can be used "
    "for customer identification?"
)

# Step 1: Retrive 20 chunks using hybrid search
print("\nRetrieving chunks using Hybrid Search...")

chunks= retrieve_chunks(QUESTION, top_k=20)

print("Retrieved chunks:", len(chunks))

#step 2: display initial ranking
print("\n" + "=" * 70)
print("BEFORE RERANKING - HYBRID SEARCH")
print("=" * 70)

for rank, chunk in enumerate(chunks[:5], start=1):
    print(f"\nRank: {rank}")
    print("Chunk ID:", chunk["chunk_id"])
    print("Page:", chunk["page_number"])
    print("Text:", chunk["chunk_text"][:300])

#step 3 Load Cross-Encoder
model = load_reranker()

#step4: reran retieved chunks
print("\nReranking retrieved chunks...")

reranked_chunks = rerank_chunks(
    QUESTION,
    chunks,
    model,
    top_k=5,
)
print("\nOVD TARGET RANKING")

for rank, chunk in enumerate(reranked_chunks, start=1):
    if chunk["chunk_id"] == "RBI001_P007_C03":
        print("OVD Definition Rank:", rank)
        break
else:
    print("OVD Definition not found in final top 5.")

# Step 5: Display final ranking
print("\n" + "=" * 70)
print("AFTER RERANKING - CROSS-ENCODER")
print("=" * 70)

for rank, chunk in enumerate(reranked_chunks, start=1):
    print(f"\nRank: {rank}")
    print("Chunk ID:", chunk["chunk_id"])
    print("Page:", chunk["page_number"])
    print("Relevance Score:", round(chunk["rerank_score"], 4))
    print("Text:", chunk["chunk_text"][:300])