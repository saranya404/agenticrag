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
    
    history: list[dict] #for prev conversation messages
    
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
    "You are a question contextualization and ambiguity-checking assistant "
    "for a document-based RAG chatbot.\n\n"

    "You will receive:\n"
    "1. Previous conversation history.\n"
    "2. The user's latest question.\n\n"

    "Follow these rules:\n"
    "1. If the latest question is independent and clear, "
    "return CLEAR.\n"

    "2. If the latest question depends on previous messages "
    "but its meaning can be understood from the conversation, "
    "rewrite it as a standalone question using the conversation history.\n"

    "3. If the question is too vague and its meaning cannot "
    "be determined even with the conversation history, "
    "ask ONE short clarifying question.\n\n"

    "Do not answer the user's question.\n"
    "Return only one of the following:\n"
    "- CLEAR\n"
    "- REWRITTEN: followed by the standalone question\n"
    "- CLARIFY: followed by one short clarifying question."
)

VAGUE_WORDS = re.compile(r"\b(it|this|that|they|them|those|these)\b", re.IGNORECASE)


def looks_ambiguous(question: str) -> bool:
    """Cheap first filter. Only suspicious questions are sent to Gemini."""
    words = question.split()
    return len(words) < 4 or (len(words) <= 6 and bool(VAGUE_WORDS.search(question)))

def receive_question(state: AgentState) -> dict:
    history = state.get("history", [])

    history = history + [
        {
            "role": "user",
            "content": state["question"]
        }
    ]

    return {
        "search_query": state["question"].strip(),
        "retries": 0,
        "clarified": False,
        "needs_clarification": False,
        "history": history,
    }


def decide_retrieval(state: AgentState) -> dict:
    return {"needs_retrieval": not SMALL_TALK.match(state["question"])}


def direct_reply(state: AgentState) -> dict:
    answer = "Hello! Upload a PDF and ask me a question about it."
    history = state.get("history", [])
    history = history + [
        {
        "role": "assistant",
        "content": answer
        }
    ]
    return {
        "answer": answer,
        "citations": [],
        "retrieved_context": [],
        "history": history
    }
   
    
def check_ambiguity(state: AgentState) -> dict:
    question = state["question"]

    if state.get("clarified"):
        return {"needs_clarification": False}

    # receive_question already added the latest question as the last history item,
    # so "previous" means everything before it.
    previous = state.get("history", [])[:-1]

    if not previous and not looks_ambiguous(question):
        return {"needs_clarification": False}   # fresh conversation, clear question: skip Gemini

    prompt = (
        f"PREVIOUS CONVERSATION:\n{format_history(previous) or '(none)'}\n\n"
        f"LATEST QUESTION: {question}"
    )
    reply = call_gemini(prompt, CLARIFY_INSTRUCTION).strip()

    if reply.upper().startswith("CLEAR"):
        return {"needs_clarification": False}
    
    
    elif reply.upper().startswith("REWRITTEN:"):
        standalone_question = reply.split(":", 1)[1].strip() or question
        return {
            "needs_clarification": False,
            "question": standalone_question,        # every later node now sees the full question
            "search_query": standalone_question,
        }
        
    elif reply.upper().startswith("CLARIFY:"):
        clarifying_question = reply.split(":", 1)[1].strip()
        return {
            "needs_clarification": True,
            "clarifying_question": clarifying_question
        }

    return {
        "needs_clarification": True,
        "clarifying_question": "Could you please clarify your question?"
    }

# It implements Human-in-the-Loop (HITL) using LangGraph's interrupt() function.In simple terms, when the user's question is unclear,
# the agent pauses, asks the user for clarification, waits for their response, and then continues processing.

def ask_clarification(state: AgentState) -> dict:
    answer = interrupt({"type": "clarification", "message": state["clarifying_question"]})
    answer = str(answer).strip()
    new_question = f"{state['question']} ({answer})" if answer else state["question"]
    
    
    history = state.get("history", []) + [
        {"role": "assistant", "content": state["clarifying_question"]}
    ]
    if answer:
        history = history + [{"role": "user", "content": answer}]

    
    return {
        "question": new_question,
        "search_query": new_question,
        "clarified": True,
        "history": history,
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
        f"QUESTION: {state['search_query']}\n\nPASSAGES:\n{passages}\n\n"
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
    result = finish_answer(state["search_query"], state["chunks"])
    history = state.get("history", [])
    history = history + [
        {
            "role": "assistant",
            "content": result["answer"]
        }
    ]
    return {
        **result,
        "history": history
    }



def route_after_decide(state: AgentState) -> str:
    return "check_ambiguity" if state["needs_retrieval"] else "direct_reply"


def route_after_ambiguity(state: AgentState) -> str:
    return "ask_clarification" if state["needs_clarification"] else "retrieve"


def route_after_grade(state: AgentState) -> str:
    if state["is_sufficient"] or state["retries"] >= MAX_RETRIES:
        return "generate"
    return "rewrite_query"

CITATION_MARKS = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")


def format_history(history: list[dict], limit: int = 6) -> str:
    """Turn the last few messages into readable lines for the prompt."""
    lines = []
    for message in history[-limit:]:
        text = CITATION_MARKS.sub("", message["content"])[:300]   # drop [1] markers, shorten
        speaker = "User" if message["role"] == "user" else "Assistant"
        lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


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
    graph.add_edge("receive_question", "decide_retrieval") #Whenever receive_question finishes, execution moves to decide_retrieval
    #It decides which node should execute next based on a condition.
    graph.add_conditional_edges("decide_retrieval", route_after_decide,
                                {"check_ambiguity": "check_ambiguity", "direct_reply": "direct_reply"})
    graph.add_conditional_edges("check_ambiguity",
                                route_after_ambiguity,
                                {
                                    "ask_clarification": "ask_clarification", 
                                    "retrieve": "retrieve"
                                })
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

    values = snapshot.values #simply assigns the saved state dictionary to the variable values.
    return {
        "status": "completed",
        "thread_id": thread_id,
        "answer": values.get("answer"),
        "citations": values.get("citations", []),
        "retrieved_context": values.get("retrieved_context", []),
        "retries": values.get("retries", 0),
    }


def run_agent(
    question: str,
    thread_id: str,
    document_names: list[str] | None = None
) -> dict:

    config = {"configurable": {"thread_id": thread_id}}

    agent.invoke(
        {
            "question": question,
            "document_names": document_names
        },
        config
    )

    return package_result(config)


def resume_agent(thread_id: str, response: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}} #This identifies the previously paused graph execution.
    if not agent.get_state(config).next:
        raise ValueError("Nothing to resume for this thread (it finished, or the server restarted).")
    agent.invoke(Command(resume=response), config) #resume a previously paused LangGraph workflow
    return package_result(config)

# - agent.invoke() – Executes the graph.
# - Command() – Sends a command to LangGraph.
# - resume=response – Provides the human's response to the interrupted node.
# - config – Identifies which graph execution should resume.