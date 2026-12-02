
from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

TOP_K = 5


def load_reranker():
    """Load the pretrained cross-encoder model."""

    print("Loading Cross-Encoder model...")

    model = CrossEncoder(MODEL_NAME)

    print("Cross-Encoder model loaded successfully!")

    return model


def rerank_chunks(query, chunks, model, top_k=TOP_K):
    """
    Rerank retrieved chunks using Cross-Encoder relevance scores.
    """

    if not chunks:
        return []

    # Create query-document pairs
    pairs = [
        [query, chunk["chunk_text"]]
        for chunk in chunks
    ]

    # Calculate relevance scores
    scores = model.predict(pairs)

    # Attach scores to corresponding chunks
    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = float(score)

    # Sort chunks by relevance score
    reranked_chunks = sorted(
        chunks,
        key=lambda chunk: chunk["rerank_score"],
        reverse=True,
    )

    return reranked_chunks[:top_k]


if __name__ == "__main__":
    reranker = load_reranker()

    print("\nModel:", MODEL_NAME)
