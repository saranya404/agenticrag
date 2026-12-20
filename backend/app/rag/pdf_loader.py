from pathlib import Path
from pypdf import PdfReader


def extract_pages(pdf_path: str) -> list[dict]:
    """Read a PDF and return one dictionary per page that contains text."""
    reader = PdfReader(pdf_path)
    document_name = Path(pdf_path).name
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:  # skip empty pages
            pages.append({
                "document_name": document_name,
                "page_number": page_number,
                "text": text,
            })

    return pages