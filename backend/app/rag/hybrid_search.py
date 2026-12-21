from app.rag.bm25_search import bm25_search
from app.rag.vector_store import semantic_search


def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int = 60) -> list[dict]:
    """Merge several ranked lists into one using Reciprocal Rank Fusion."""
    scores = {}   # chunk_id -> total RRF score
    chunks = {}   # chunk_id -> the chunk itself

    for results in result_lists:
        for rank, chunk in enumerate(results, start=1):
            chunk_id = chunk["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)
            chunks[chunk_id] = chunk

    fused = sorted(chunks.values(), key=lambda c: scores[c["chunk_id"]], reverse=True)
    return [{**c, "score": round(scores[c["chunk_id"]], 5)} for c in fused]


def hybrid_search(query: str, top_k: int = 5, document_names: list[str] | None = None,
                  candidates: int = 20) -> list[dict]:
    vector_hits = semantic_search(query, candidates, document_names)
    keyword_hits = bm25_search(query, candidates, document_names)
    return reciprocal_rank_fusion([vector_hits, keyword_hits])[:top_k]