import json
import sys

from app.config import UPLOAD_DIR
from app.rag.chunker import chunk_pages
from app.rag.llm import call_gemini
from app.rag.pdf_loader import extract_pages

PROMPT = (
    "Read the passage below. Write ONE question a user could ask whose answer is in the passage. "
    "Phrase the question in your own words and do not copy phrases from the passage. "
    "Also write a short expected answer using only the passage. "
    'Reply with only JSON: {"question": "...", "expected_answer": "..."}\n\nPASSAGE:\n'
)


def main(document_name: str, count: int = 3):
    pages = extract_pages(str(UPLOAD_DIR / document_name))
    chunks = [c for c in chunk_pages(pages) if len(c["text"]) > 200]  # skip tiny chunks

    step = max(1, len(chunks) // count)
    selected = chunks[::step][:count]  # spread the cases across the whole document

    cases = []
    for chunk in selected:
        reply = call_gemini(PROMPT + chunk["text"])
        try:
            data = json.loads(reply[reply.find("{"): reply.rfind("}") + 1])
            cases.append({
                "question": data["question"],
                "expected_answer": data["expected_answer"],
                "reference_context": chunk["text"],
                "source_page": chunk["page_number"],
            })
        except (ValueError, KeyError):
            print("Skipped one chunk: could not read the model's reply")

    output = {"document_name": document_name, "test_cases": cases}
    path = "evaluation/golden_dataset_draft.json"
    with open(path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)
    print(f"Wrote {len(cases)} draft cases to {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "rag_test_document.pdf")