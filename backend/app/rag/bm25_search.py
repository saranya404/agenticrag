import re
from rank_bm25 import BM25Okapi

from app.rag.vector_store import get_all_chunks


def tokenize(text: str) -> list[str]:
    """Lowercase the text and split it into words."""
    return re.findall(r"\w+", text.lower())


def bm25_search(query: str, top_k: int = 5, document_names: list[str] | None = None) -> list[dict]:
    chunks = get_all_chunks(document_names)
    if not chunks:
        return []

    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    scores = bm25.get_scores(tokenize(query))

    ranked = sorted(zip(chunks, scores), key=lambda pair: pair[1], reverse=True)
    return [
        {**chunk, "score": round(float(score), 4)}
        for chunk, score in ranked[:top_k]
        if score > 0  # ignore chunks that share no words with the query
    ]