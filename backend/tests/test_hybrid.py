from app.rag import vector_store
from app.rag.bm25_search import bm25_search
from app.rag.hybrid_search import hybrid_search, reciprocal_rank_fusion

from app.rag.reranker import rerank_chunks

def make_chunk(doc, page, text):
    return {"chunk_id": f"{doc}_p{page}_c0", "document_name": doc,
            "page_number": page, "text": text}


def test_rrf_rewards_chunks_found_by_both_methods():
    a, b, c = {"chunk_id": "A"}, {"chunk_id": "B"}, {"chunk_id": "C"}
    fused = reciprocal_rank_fusion([[a, b], [c, a]])
    assert fused[0]["chunk_id"] == "A"


def test_rrf_score_formula():
    fused = reciprocal_rank_fusion([[{"chunk_id": "A"}]], k=60)
    assert fused[0]["score"] == round(1 / 61, 5)


def seed(store):
    vector_store.add_chunks([
        make_chunk("manual.pdf", 1, "To fix error code 4021 restart the router."),
        make_chunk("manual.pdf", 2, "The warranty covers hardware defects for two years."),
        make_chunk("policy.pdf", 1, "Customers can return items for a full refund within 30 days."),
        make_chunk("nature.pdf", 1, "The mountain peak is covered in snow all winter."),
    ])


def test_bm25_finds_exact_keyword(empty_store):
    seed(empty_store)
    hits = bm25_search("4021", top_k=1)
    assert hits[0]["page_number"] == 1 and hits[0]["document_name"] == "manual.pdf"


def test_reranker_returns_top_k_chunks():

    chunks = [
        make_chunk("a.pdf", 1, "The weather is sunny today."),
        make_chunk("b.pdf", 2, "Customers can request a refund within 30 days."),
        make_chunk("c.pdf", 3, "Refund requests are processed by customer support."),
    ]

    results = rerank_chunks(
        "How can I request a refund?",
        chunks,
        top_k=2
    )

    assert len(results) == 2
    assert all("rerank_score" in chunk for chunk in results)
    
    
def test_hybrid_has_no_duplicates(empty_store):
    seed(empty_store)
    hits = hybrid_search("refund money back", top_k=4)
    ids = [h["chunk_id"] for h in hits]
    assert len(ids) == len(set(ids))
    assert hits[0]["document_name"] == "policy.pdf"