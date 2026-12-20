from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import UPLOAD_DIR
from app.rag.pdf_loader import extract_pages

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

    return {
        "document_name": filename,
        "pages_with_text": len(pages),
        "preview": pages[0]["text"][:200],
    }


@router.get("")
def list_documents():
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in UPLOAD_DIR.glob("*.pdf"))
    return {"documents": names}