import pytest
from fastapi.testclient import TestClient

from app.agent import graph
from app.main import app

CHUNK = {"chunk_id": "a_p1_c0", "document_name": "a.pdf", "page_number": 1, "text": "Returns within 30 days."}
RESULT = {"answer": "the answer", "citations": [], "retrieved_context": []}


def install_fakes(monkeypatch, clarify="CLEAR"):
    searched = []

    def fake_search(query, *args, **kwargs):
        searched.append(query)
        return [CHUNK]

    def fake_gemini(prompt, system=""):
        if system == graph.CLARIFY_INSTRUCTION:
            return clarify
        return "YES"

    monkeypatch.setattr(graph, "hybrid_search", fake_search)
    monkeypatch.setattr(graph, "call_gemini", fake_gemini)
    monkeypatch.setattr(graph, "finish_answer", lambda q, c: RESULT)
    return searched


def test_clear_question_never_pauses(monkeypatch):
    install_fakes(monkeypatch)
    result = graph.run_agent("How long do customers have to return items?")
    assert result["status"] == "completed"


def test_flagged_but_clear_question_does_not_pause(monkeypatch):
    install_fakes(monkeypatch, clarify="CLEAR")
    assert graph.run_agent("summarize this document")["status"] == "completed"


def test_ambiguous_question_pauses_then_resumes(monkeypatch):
    searched = install_fakes(monkeypatch, clarify="Which topic do you mean?")

    paused = graph.run_agent("tell me more")
    assert paused["status"] == "needs_input"
    assert paused["request"]["type"] == "clarification"
    assert paused["request"]["message"] == "Which topic do you mean?"
    assert searched == []                       # nothing was searched while paused

    done = graph.resume_agent(paused["thread_id"], "the refund policy")
    assert done["status"] == "completed"
    assert "refund policy" in searched[0]


def test_it_asks_only_once(monkeypatch):
    install_fakes(monkeypatch, clarify="Which topic do you mean?")
    paused = graph.run_agent("tell me more")
    done = graph.resume_agent(paused["thread_id"], "it")   # still vague, but we don't ask again
    assert done["status"] == "completed"


def test_cannot_resume_a_finished_run(monkeypatch):
    install_fakes(monkeypatch)
    done = graph.run_agent("How long do customers have to return items?")
    with pytest.raises(ValueError):
        graph.resume_agent(done["thread_id"], "anything")


def test_resume_unknown_thread_returns_404():
    client = TestClient(app)
    response = client.post("/chat/resume", json={"thread_id": "does-not-exist", "response": "x"})
    assert response.status_code == 404