from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import UPLOAD_DIR
from app.rag.pdf_loader import extract_pages

from app.rag.chunker import chunk_pages
from app.rag.vector_store import add_chunks, delete_document, semantic_search

from typing import Literal
from app.rag.bm25_search import bm25_search
from app.rag.hybrid_search import hybrid_search

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name  # strips any folder path
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    save_path = UPLOAD_DIR / filename
    save_path.write_bytes(await file.read())

    try:
        pages = extract_pages(str(save_path))
    except Exception:
        save_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Could not read this PDF.")

    if not pages:
        save_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail="No text found. Scanned PDFs are not supported.",
        )

    chunks = chunk_pages(pages)
    delete_document(filename)   # remove the old version if this file was uploaded before
    add_chunks(chunks)

    return {
        "document_name": filename,
        "pages_with_text": len(pages),
        "chunks_stored": len(chunks),
    }


@router.get("")
def list_documents():
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in UPLOAD_DIR.glob("*.pdf"))
    return {"documents": names}

@router.get("/search")
def search_documents(query: str, top_k: int = 5,
                     mode: Literal["vector", "bm25", "hybrid"] = "hybrid"):
    if mode == "vector":
        results = semantic_search(query, top_k)
    elif mode == "bm25":
        results = bm25_search(query, top_k)
    else:
        results = hybrid_search(query, top_k)
    return {"query": query, "mode": mode, "results": results}