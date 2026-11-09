
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Input and output paths
CHUNKS_FILE = Path("data/processed/regulatory_chunks.jsonl")
INDEX_FILE = Path("data/processed/regulatory.index")

# Pre-trained embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {CHUNKS_FILE}"
        )

    # Load the extracted chunks
    with CHUNKS_FILE.open("r", encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if not records:
        raise ValueError("No chunks found to embed.")

    texts = [record["chunk_text"] for record in records]

    print(f"Loaded chunks: {len(texts)}")
    print(f"Loading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    # Convert text into normalized numerical vectors
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    # FAISS requires float32 vectors
    embeddings = np.asarray(embeddings, dtype=np.float32)

    # Inner product of normalized vectors = cosine similarity
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    # Save the vector index
    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))

    print("\n" + "=" * 40)
    print(f"Chunks indexed: {index.ntotal}")
    print(f"Vector dimensions: {embeddings.shape[1]}")
    print(f"Index saved to: {INDEX_FILE}")


if __name__ == "__main__":
    main()
