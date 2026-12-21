import re

from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY, GEMINI_MODEL
from app.rag.hybrid_search import hybrid_search

NOT_FOUND_MESSAGE = "I could not find this information in the uploaded documents."

SYSTEM_INSTRUCTION = f"""You are a document assistant.
Answer the question using ONLY the numbered context passages provided.
Rules:
- Do not use outside knowledge.
- After each statement, cite the passage number like [1] or [2][3].
- Only cite numbers that appear in the context.
- If the context does not contain the answer, reply exactly: {NOT_FOUND_MESSAGE}
"""


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Put the retrieved chunks and the question into one prompt."""
    parts = []
    for number, chunk in enumerate(chunks, start=1):
        header = f"[{number}] (Document: {chunk['document_name']}, Page: {chunk['page_number']})"
        parts.append(f"{header}\n{chunk['text']}")
    context = "\n\n".join(parts)
    return f"CONTEXT:\n{context}\n\nQUESTION: {question}"


def generate_answer(question: str, chunks: list[dict]) -> str:
    """Send the prompt to Gemini and return its text answer."""
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set in the .env file.")

    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=build_prompt(question, chunks),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0,
        ),
    )
    return (response.text or "").strip()


def extract_citations(answer: str, chunks: list[dict]) -> list[dict]:
    """Turn [1] [2] markers in the answer into real document/page citations."""
    numbers = []
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        for part in group.split(","):
            if part.strip().isdigit():
                numbers.append(int(part))

    citations = []
    seen = set()
    for number in sorted(set(numbers)):
        if not 1 <= number <= len(chunks):
            continue  # the model cited something we never gave it, ignore it
        chunk = chunks[number - 1]
        key = (chunk["document_name"], chunk["page_number"])
        if key in seen:
            continue
        seen.add(key)
        citations.append({
            "document_name": chunk["document_name"],
            "page_number": chunk["page_number"],
            "snippet": chunk["text"][:200],
        })
    return citations


def answer_question(question: str, document_names: list[str] | None = None,
                    top_k: int = 5) -> dict:
    """The whole RAG flow: retrieve, generate, attach citations."""
    chunks = hybrid_search(question, top_k, document_names)
    if not chunks:
        return {"answer": NOT_FOUND_MESSAGE, "citations": [], "retrieved_context": []}

    answer = generate_answer(question, chunks)
    contexts = [c["text"] for c in chunks]

    if NOT_FOUND_MESSAGE in answer:
        return {"answer": NOT_FOUND_MESSAGE, "citations": [], "retrieved_context": contexts}

    return {
        "answer": answer,
        "citations": extract_citations(answer, chunks),
        "retrieved_context": contexts,
    }