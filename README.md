# Agentic RAG: Intelligent Document Assistant

Upload PDFs and have a conversation about them. The assistant retrieves the most relevant passages, writes an answer using **only** those passages, and cites the **document name and page number**. A LangGraph agent remembers the conversation, turns follow-up questions such as "compare both" into standalone questions, checks whether the retrieved text is good enough, retries with a rewritten query when it is not, and asks you to clarify when a question is too vague.



![Chat Interface](screenshots/chat.png)
![Chat Interface](screenshots/chat2.png)


## Features

- **PDF upload** with text extracted page by page, so page numbers are never lost
- **Hybrid retrieval**: semantic vector search plus BM25 keyword search, merged with Reciprocal Rank Fusion
- **Grounded answers** from Gemini, with **document and page citations** taken from stored metadata, never from the model's own words
- **"Not found" handling**: if the documents don't contain the answer, the assistant says so instead of guessing
- **Conversation memory**: each conversation has a thread ID, and LangGraph's checkpointer keeps its history
- **Follow-up understanding**: a question like "compare both" is rewritten into a standalone question using the conversation history
- **LangGraph agent**: decides whether to retrieve, grades the retrieved context, and rewrites the query and retries once when the context is insufficient
- **Human-in-the-Loop**: the agent pauses and asks a clarifying question when a question is too vague, then resumes where it stopped
- **React interface** with upload, document selection, chat, expandable citations, and saved chat history
- **RAG evaluation** with DeepEval (4 metrics) over a golden dataset, using Gemini as the judge
- **Tests**: unit and integration tests with Pytest, plus an end-to-end smoke test

## Tech stack

| Area | Technology |
|---|---|
| Backend | Python, FastAPI |
| LLM | Gemini API (`google-genai`) |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`, 384 dimensions) |
| Vector database | ChromaDB (cosine similarity) |
| Keyword search | BM25 (`rank-bm25`) |
| Agent orchestration and memory | LangGraph (checkpointer, `interrupt` and resume) |
| Evaluation | DeepEval, golden dataset, Pytest |
| Frontend | React, Vite, Tailwind CSS |

## Architecture

```mermaid
flowchart LR
    UI["React + Vite + Tailwind"] -->|HTTP and JSON, thread_id| API["FastAPI"]
    API --> UP["Upload pipeline"]
    UP --> PDF["pypdf: text per page"] --> CH["Chunker"] --> EMB["Sentence Transformers"] --> DB[("ChromaDB")]
    API --> AG["LangGraph agent with checkpointer"]
    AG --> HS["Hybrid search"]
    HS --> VS["Vector search"] --> DB
    HS --> BM["BM25 search"] --> DB
    HS --> RRF["Reciprocal Rank Fusion"]
    AG --> GEM["Gemini API"]
    EV["DeepEval runner (command line)"] --> AG
    EV --> GEM
```

## RAG workflow

1. **Upload.** The PDF is saved and its text is extracted **per page** with page metadata.
2. **Chunk.** Each page is split into overlapping chunks (default 800 characters, 150 overlap, both configurable). Chunks never cross page boundaries, so a chunk's page number is always correct.
3. **Embed and store.** Each chunk is turned into a vector and stored in ChromaDB with its text, document name, and page number.
4. **Retrieve.** For a question, vector search and BM25 each return their top 20 candidates. Reciprocal Rank Fusion merges them and the top 5 are kept.
5. **Generate.** The chunks are numbered `[1]..[5]` in the prompt. Gemini must answer only from them and cite with `[n]`.
6. **Cite.** The code maps each `[n]` back to the real chunk metadata. Numbers the model invents are ignored, so citations cannot be fabricated.

## Hybrid retrieval

| | Vector search | BM25 |
|---|---|---|
| Strong at | Meaning ("get my money back" finds "refund policy") | Exact terms: names, codes, numbers |
| Weak at | Exact identifiers | Paraphrases with no shared words |

Their scores are on different scales, so we don't add them. **Reciprocal Rank Fusion** uses only ranks: each chunk scores `sum of 1 / (60 + rank)` over the lists it appears in. Chunks that both methods rank highly rise to the top.

## LangGraph workflow

```mermaid
flowchart TD
    A["receive question, add it to the history"] --> B{"needs documents?"}
    B -->|greeting| Z["direct reply"]
    B -->|yes| C{"check the question against the history"}
    C -->|clear| E["retrieve"]
    C -->|follow-up| R["rewrite as a standalone question"] --> E
    C -->|still vague| D[/"ask the user to clarify (graph pauses)"/]
    D --> E
    E --> F{"context sufficient?"}
    F -->|yes| G["generate answer with citations, add it to the history"]
    F -->|no, first try| H["rewrite the search query"] --> E
    F -->|no, already retried| G
```

- **State** is a shared dictionary passed through the graph (question, history, retrieved chunks, retry count, answer, and so on).
- **Nodes** are plain Python functions that return the state keys they change.
- **Conditional edges** are routing functions that read the state and pick the next node.
- The retry loop is capped at **one** retry, so it can never run forever.
- **Per-turn versus per-conversation state:** flags such as `retries` and `clarified` are reset at the start of every question, while `history` lives for the whole conversation.

## Conversation memory

- The frontend creates a random **thread ID** for each conversation and sends it with every question. It is stored in the browser, so a page refresh continues the same conversation, and "Clear history" starts a new one.
- LangGraph's checkpointer saves the graph state under that thread ID after every step. The `history` list holds the latest 20 messages, and the last 6 are shown to Gemini when it checks a question.
- A cheap rule skips the extra Gemini call for a clear first question. Every later question in a conversation is checked against the history, so follow-ups work.
- Different thread IDs never share memory.

## Human-in-the-Loop

If a question is too vague even with the conversation history, the agent calls LangGraph's `interrupt()`:

1. The API returns `{"status": "needs_input", "thread_id": ..., "request": {...}}`.
2. The user answers in the chat, which calls `POST /chat/resume` with the same `thread_id`.
3. The graph resumes from its saved checkpoint and finishes the run.

Clear questions never pause, and the agent asks at most once per question. While a thread is waiting for an answer, a new question on that thread gets an HTTP 409 response that repeats the pending question. The frontend saves the waiting state, so it survives a page refresh.

## Evaluation with DeepEval

The evaluation runs every question of the **golden dataset** (`backend/evaluation/golden_dataset.json`, [N] cases written from `sample_docs/rag_test_document.pdf`, each with a question, expected answer, and reference context) through the real agent, using a fresh conversation per case, then scores the results with an LLM judge (Gemini).

| Metric | What it measures | Tests |
|---|---|---|
| Answer Relevancy | Does the answer address the question? | Generator |
| Faithfulness | Is every claim supported by the retrieved context? (hallucination check) | Generator |
| Contextual Precision | Are the useful chunks ranked near the top? | Retriever |
| Contextual Recall | Did retrieval bring back everything needed for the expected answer? | Retriever |

Citations are a user-facing feature. Evaluation is a developer-facing test, and its scores never appear in the chat.

**Latest results** ([date], [N] test cases, pass threshold 0.5):

| Answer Relevancy | Faithfulness | Contextual Precision | Contextual Recall |
|---|---|---|---|
| [0.00] | [0.00] | [0.00] | [0.00] |

The full report is saved to `backend/evaluation/results/latest.json`.

## Project structure

```
agentic-rag/
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI app, CORS, routers
│   │   ├── config.py          # settings from .env
│   │   ├── api/               # documents and chat endpoints
│   │   ├── rag/               # pdf_loader, chunker, embedder, vector_store,
│   │   │                      # bm25_search, hybrid_search, llm, generator
│   │   └── agent/graph.py     # LangGraph workflow, memory, pause and resume
│   ├── evaluation/            # golden dataset, DeepEval runner, Gemini judge
│   ├── tests/                 # unit and integration tests
│   ├── smoke_test.py          # end-to-end check against a running server
│   └── requirements.txt
├── frontend/                  # React + Vite + Tailwind
├── sample_docs/rag_test_document.pdf
├── docs/screenshots/
├── .env.example
└── README.md
```

## Installation and setup

**Prerequisites:** Python 3.10+, Node.js 20.19+, and a free [Gemini API key](https://aistudio.google.com/).

```bash
git clone https://github.com/[YOUR_USERNAME]/agentic-rag.git
cd agentic-rag

# 1. Configuration
cp .env.example .env            # Windows: copy .env.example .env
# then open .env and set GEMINI_API_KEY

# 2. Backend
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Frontend
cd ../frontend
npm install
```

The first backend run downloads the embedding model (about 90 MB).

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | none | Your Gemini key (required) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Characters shared between neighbouring chunks |

## How to run

Open two terminals.

```bash
# Terminal 1: backend, http://localhost:8000 (API docs at /docs)
cd backend
uvicorn app.main:app --reload

# Terminal 2: frontend, http://localhost:5173
cd frontend
npm run dev
```

Open http://localhost:5173, upload `sample_docs/rag_test_document.pdf`, and start asking.

**Run the tests:**
```bash
cd backend
python -m pytest                 # unit and integration tests, no API key needed
python smoke_test.py "What is deep learning?"   # real end-to-end run (server must be running)
```

**Run the evaluation** (uses many Gemini calls, so start with a few cases):
```bash
cd backend
python -m evaluation.run_evaluation 3      # 3 cases
python -m evaluation.run_evaluation        # all cases
```

## API overview

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/documents/upload` | Upload and index a PDF |
| GET | `/documents` | List uploaded documents |
| GET | `/documents/search?query=&top_k=&mode=` | Inspect retrieval (`vector`, `bm25`, or `hybrid`) |
| POST | `/chat` | Ask a question (`question`, `thread_id`, optional `document_names`). Returns `completed` (answer and citations) or `needs_input` (clarification). Returns 409 if the thread is waiting for an answer |
| POST | `/chat/resume` | Answer a clarification (`thread_id`, `response`) and continue |

## Example questions

The sample document is a short three-page test PDF about artificial intelligence and retrieval-augmented generation.

- "What is deep learning?" (a direct factual question)
- "What is machine learning?" followed by **"compare both"** (a follow-up that only makes sense with the conversation)
- "How does BM25 differ from vector search?" (a question that combines several passages)
- "Who won the 2018 World Cup?" (not in the document, so the assistant says it could not find it)
- "tell me more" (too vague, so the assistant asks you to clarify)

## Limitations

- **Text PDFs only.** Scanned or image-only PDFs have no extractable text, and there is no OCR.
- **Simple chunking.** Fixed-size character chunks can split a sentence or an idea. Chunks never cross pages.
- **Memory lives in RAM.** Conversation history and paused clarifications are lost when the server restarts, and old conversations are never expired. A database-backed checkpointer would fix this.
- **Bounded memory.** Only the latest 20 messages are kept per conversation, and only the last 6 are used to understand a follow-up.
- **Extra LLM calls.** Follow-up questions cost one more Gemini call for contextualization, and a normal question costs two calls (grading and answering).
- **Ambiguity detection is heuristic.** A cheap rule for the first question plus one LLM check, so it can miss vague questions or ask unnecessarily.
- **BM25 index is rebuilt per query.** Fine for a few thousand chunks, but it would need caching at scale.
- **LLM-as-judge caveats.** The same Gemini model writes and judges answers, which can inflate scores, and scores vary a little between runs. Evaluation also uses many API calls.
- **Single user.** No authentication; all uploaded documents are shared, and there is no delete button.

## Not included (planned extensions)

- **Document comparison** across several PDFs (retrieve separately per document, then compare).
- **MCP server** exposing `search_documents` and `summarize_document` as tools.
- Database-backed checkpointer with expiry, OCR, streaming answers, a reranker.

## License

[MIT / your choice]
## Screenshots

### Assistant – Chat with citations
![Chat Interface](screenshots/chat.png)
![Chat Interface](screenshots/chat2.png)
![Chat Interface](screenshots/chat4.png)
![Chat Interface](screenshots/chat3.png)
