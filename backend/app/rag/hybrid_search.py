from app.rag.bm25_search import bm25_search
from app.rag.vector_store import semantic_search
from app.rag.reranker import rerank_chunks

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


def hybrid_search(
    query: str,
    top_k: int = 5,
    document_names: list[str] | None = None,
    candidates: int = 20
) -> list[dict]:

    # 1. Vector search
    vector_hits = semantic_search(query, candidates, document_names)

    # 2. Keyword search
    keyword_hits = bm25_search(query, candidates, document_names)

    # 3. Combine results using RRF
    fused_results = reciprocal_rank_fusion([vector_hits, keyword_hits])

    # 4. Rerank the candidate chunks
    reranked_results = rerank_chunks(query, fused_results, top_k)

    return reranked_results