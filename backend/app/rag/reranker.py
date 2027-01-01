from sentence_transformers import CrossEncoder

# Load the pretrained reranking model
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2"
)


def rerank_chunks(
    query: str,
    chunks: list[dict],
    top_k: int = 5
) -> list[dict]:

    # Combine query with each retrieved chunk
    pairs = [
        [query, chunk["text"]]
        for chunk in chunks
    ]

    # Calculate relevance scores
    scores = reranker.predict(pairs)

    # Sort chunks by relevance score
    ranked_chunks = sorted(
        zip(chunks, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    # Return top relevant chunks
    return [
        {
            **chunk,
            "rerank_score": float(score)
        }
        for chunk, score in ranked_chunks[:top_k]
    ]