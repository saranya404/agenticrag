import re
import uuid
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.rag.generator import finish_answer
from app.rag.hybrid_search import hybrid_search
from app.rag.llm import call_gemini

MAX_RETRIES = 1
TOP_K = 5


class AgentState(TypedDict, total=False):
    question: str
    document_names: list[str] | None
    search_query: str            # the query used for retrieval (may be rewritten)
    needs_retrieval: bool
    needs_clarification: bool
    clarifying_question: str
    clarified: bool
    chunks: list[dict]
    is_sufficient: bool
    retries: int
    answer: str
    citations: list[dict]
    retrieved_context: list[str]
    
    
SMALL_TALK = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|bye|good (morning|afternoon|evening))\b[\s!.?]*$",
    re.IGNORECASE,
)

GRADER_INSTRUCTION = (
    "You judge whether passages contain enough information to answer a question. "
    "Reply with only YES or NO."
)

CLARIFY_INSTRUCTION = (
    "You check whether a question about uploaded documents is too vague to search for. "
    "If the question is clear enough, reply with only the word CLEAR. "
    "If it is too vague, reply with ONE short clarifying question for the user."
)
VAGUE_WORDS = re.compile(r"\b(it|this|that|they|them|those|these)\b", re.IGNORECASE)


def looks_ambiguous(question: str) -> bool:
    """Cheap first filter. Only suspicious questions are sent to Gemini."""
    words = question.split()
    return len(words) < 4 or (len(words) <= 6 and bool(VAGUE_WORDS.search(question)))

def receive_question(state: AgentState) -> dict:
    return {"search_query": state["question"].strip(), "retries": 0}


def decide_retrieval(state: AgentState) -> dict:
    return {"needs_retrieval": not SMALL_TALK.match(state["question"])}


def direct_reply(state: AgentState) -> dict:
    return {
        "answer": "Hello! Upload a PDF and ask me a question about it.",
        "citations": [],
        "retrieved_context": [],
    }
    
    
def check_ambiguity(state: AgentState) -> dict:
    question = state["question"]
    if state.get("clarified") or not looks_ambiguous(question):
        return {"needs_clarification": False}

    reply = call_gemini(f"QUESTION: {question}", CLARIFY_INSTRUCTION)
    if reply.upper().startswith("CLEAR"):
        return {"needs_clarification": False}
    return {"needs_clarification": True, "clarifying_question": reply}


def ask_clarification(state: AgentState) -> dict:
    # Nothing risky happens before interrupt(), because this node runs again on resume.
    answer = interrupt({"type": "clarification", "message": state["clarifying_question"]})
    answer = str(answer).strip()
    new_question = f"{state['question']} ({answer})" if answer else state["question"]
    return {"question": new_question, "search_query": new_question, "clarified": True}



def retrieve(state: AgentState) -> dict:
    chunks = hybrid_search(state["search_query"], TOP_K, state.get("document_names"))
    return {"chunks": chunks}


def grade_context(state: AgentState) -> dict:
    chunks = state["chunks"]
    if not chunks:
        return {"is_sufficient": False}

    passages = "\n\n".join(c["text"] for c in chunks)
    prompt = (
        f"QUESTION: {state['question']}\n\nPASSAGES:\n{passages}\n\n"
        "Do the passages contain enough information to answer the question? "
        "Reply with only YES or NO."
    )
    reply = call_gemini(prompt, GRADER_INSTRUCTION)
    return {"is_sufficient": reply.upper().startswith("YES")}


def rewrite_query(state: AgentState) -> dict:
    prompt = (
        f"Original question: {state['question']}\n"
        "Rewrite it as a short search query using keywords likely to appear in a document. "
        "Reply with only the rewritten query."
    )
    new_query = call_gemini(prompt)
    return {"search_query": new_query or state["question"], "retries": state["retries"] + 1}


def generate(state: AgentState) -> dict:
    return finish_answer(state["question"], state["chunks"])



def route_after_decide(state: AgentState) -> str:
    return "check_ambiguity" if state["needs_retrieval"] else "direct_reply"


def route_after_ambiguity(state: AgentState) -> str:
    return "ask_clarification" if state["needs_clarification"] else "retrieve"


def route_after_grade(state: AgentState) -> str:
    if state["is_sufficient"] or state["retries"] >= MAX_RETRIES:
        return "generate"
    return "rewrite_query"


def build_agent():
    graph = StateGraph(AgentState)

    graph.add_node("receive_question", receive_question)
    graph.add_node("decide_retrieval", decide_retrieval)
    graph.add_node("direct_reply", direct_reply)
    graph.add_node("check_ambiguity", check_ambiguity)
    graph.add_node("ask_clarification", ask_clarification)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade_context", grade_context)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("generate", generate)

    graph.add_edge(START, "receive_question")
    graph.add_edge("receive_question", "decide_retrieval")
    graph.add_conditional_edges("decide_retrieval", route_after_decide,
                                {"check_ambiguity": "check_ambiguity", "direct_reply": "direct_reply"})
    graph.add_conditional_edges("check_ambiguity", route_after_ambiguity,
                                {"ask_clarification": "ask_clarification", "retrieve": "retrieve"})
    graph.add_edge("ask_clarification", "retrieve")
    graph.add_edge("retrieve", "grade_context")
    graph.add_conditional_edges("grade_context", route_after_grade,
                                {"generate": "generate", "rewrite_query": "rewrite_query"})
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", END)
    graph.add_edge("direct_reply", END)

    return graph.compile(checkpointer=InMemorySaver())   # the checkpointer enables pause/resume


agent = build_agent()


def package_result(config: dict) -> dict:
    """Look at the saved state and report either 'needs_input' or 'completed'."""
    thread_id = config["configurable"]["thread_id"]
    snapshot = agent.get_state(config)

    if snapshot.next:   # the graph is paused, waiting for a human
        request = snapshot.tasks[0].interrupts[0].value
        return {"status": "needs_input", "thread_id": thread_id, "request": request}

    values = snapshot.values
    return {
        "status": "completed",
        "thread_id": thread_id,
        "answer": values.get("answer"),
        "citations": values.get("citations", []),
        "retrieved_context": values.get("retrieved_context", []),
        "retries": values.get("retries", 0),
    }


def run_agent(question: str, document_names: list[str] | None = None) -> dict:
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    agent.invoke({"question": question, "document_names": document_names}, config)
    return package_result(config)


def resume_agent(thread_id: str, response: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    if not agent.get_state(config).next:
        raise ValueError("Nothing to resume for this thread (it finished, or the server restarted).")
    agent.invoke(Command(resume=response), config)
    return package_result(config)

