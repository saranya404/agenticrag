import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.rag.generator import finish_answer
from app.rag.hybrid_search import hybrid_search
from app.rag.llm import call_gemini

MAX_RETRIES = 1
TOP_K = 5

class AgentState(TypedDict, total=False):
    question: str
    document_names: list[str] | None
    search_query: str        # the query used for retrieval (may be rewritten)
    needs_retrieval: bool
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
    return "retrieve" if state["needs_retrieval"] else "direct_reply"


def route_after_grade(state: AgentState) -> str:
    if state["is_sufficient"] or state["retries"] >= MAX_RETRIES:
        return "generate"
    return "rewrite_query"


def build_agent():
    graph = StateGraph(AgentState)

    graph.add_node("receive_question", receive_question)
    graph.add_node("decide_retrieval", decide_retrieval)
    graph.add_node("direct_reply", direct_reply)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade_context", grade_context)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("generate", generate)

    graph.add_edge(START, "receive_question")
    graph.add_edge("receive_question", "decide_retrieval")
    graph.add_conditional_edges("decide_retrieval", route_after_decide,
                                {"retrieve": "retrieve", "direct_reply": "direct_reply"})
    graph.add_edge("retrieve", "grade_context")
    graph.add_conditional_edges("grade_context", route_after_grade,
                                {"generate": "generate", "rewrite_query": "rewrite_query"})
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", END)
    graph.add_edge("direct_reply", END)

    return graph.compile()


agent = build_agent()


def run_agent(question: str, document_names: list[str] | None = None) -> dict:
    result = agent.invoke({"question": question, "document_names": document_names})
    return {key: result[key] for key in ("answer", "citations", "retrieved_context", "retries")}