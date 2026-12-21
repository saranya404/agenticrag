import chromadb

from app.config import CHROMA_DIR
from app.rag.embedder import embed_texts

_collection = None  # created once, then reused


def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = client.get_or_create_collection(
            name="documents",
            configuration={"hnsw": {"space": "cosine"}},
        )
    return _collection


def add_chunks(chunks: list[dict]) -> None:
    """Embed chunks and save them in ChromaDB."""
    if not chunks:
        return
    texts = [c["text"] for c in chunks]
    get_collection().upsert(
        ids=[c["chunk_id"] for c in chunks],
        documents=texts,
        embeddings=embed_texts(texts),
        metadatas=[
            {"document_name": c["document_name"], "page_number": c["page_number"]}
            for c in chunks
        ],
    )


def delete_document(document_name: str) -> None:
    """Remove all chunks of one document (used before re-uploading it)."""
    get_collection().delete(where={"document_name": document_name})


def semantic_search(query: str, top_k: int = 5, document_names: list[str] | None = None) -> list[dict]:
    """Find the chunks whose meaning is closest to the query."""
    collection = get_collection()
    if collection.count() == 0:
        return []

    where = {"document_name": {"$in": document_names}} if document_names else None
    result = collection.query(
        query_embeddings=embed_texts([query]),
        n_results=min(top_k, collection.count()),
        where=where,
    )

    hits = []
    for i in range(len(result["ids"][0])):
        metadata = result["metadatas"][0][i]
        hits.append({
            "chunk_id": result["ids"][0][i],
            "document_name": metadata["document_name"],
            "page_number": metadata["page_number"],
            "text": result["documents"][0][i],
            "score": round(1 - result["distances"][0][i], 4),
        })
    return hits


def get_all_chunks(document_names: list[str] | None = None) -> list[dict]:
    """Return every stored chunk (optionally only from some documents)."""
    where = {"document_name": {"$in": document_names}} if document_names else None
    result = get_collection().get(where=where, include=["documents", "metadatas"])

    chunks = []
    for i, chunk_id in enumerate(result["ids"]):
        chunks.append({
            "chunk_id": chunk_id,
            "document_name": result["metadatas"][i]["document_name"],
            "page_number": result["metadatas"][i]["page_number"],
            "text": result["documents"][i],
        })
    return chunks   