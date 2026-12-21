import pytest
from app.agent import graph

CHUNKS = [{"chunk_id": "a_p1_c0", "document_name": "a.pdf", "page_number": 1,
           "text": "Items can be returned within 30 days."}]
FAKE_RESULT = {"answer": "ok [1]", "citations": [], "retrieved_context": []}


def test_greeting_skips_retrieval(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("Retrieval must not run for a greeting")
    monkeypatch.setattr(graph, "hybrid_search", fail)

    result = graph.run_agent("hello")
    assert "Upload a PDF" in result["answer"]


def test_sufficient_context_does_not_retry(monkeypatch):
    monkeypatch.setattr(graph, "hybrid_search", lambda *a, **k: CHUNKS)
    monkeypatch.setattr(graph, "call_gemini", lambda prompt, system="": "YES")
    monkeypatch.setattr(graph, "finish_answer", lambda q, c: FAKE_RESULT)

    result = graph.run_agent("How long to return items?")
    assert result["retries"] == 0


def test_insufficient_context_retries_exactly_once(monkeypatch):
    queries = []

    def fake_search(query, *args, **kwargs):
        queries.append(query)
        return CHUNKS

    def fake_gemini(prompt, system=""):
        return "NO" if "YES or NO" in prompt else "refund policy"

    monkeypatch.setattr(graph, "hybrid_search", fake_search)
    monkeypatch.setattr(graph, "call_gemini", fake_gemini)
    monkeypatch.setattr(graph, "finish_answer", lambda q, c: FAKE_RESULT)

    result = graph.run_agent("what about the money thing")
    assert result["retries"] == 1
    assert queries == ["what about the money thing", "refund policy"]