from app.config import CHUNK_SIZE, CHUNK_OVERLAP


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split one string into overlapping pieces of at most chunk_size characters."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    pieces = []
    start = 0
    while start < len(text):
        piece = text[start:start + chunk_size].strip()
        if piece:
            pieces.append(piece)
        if start + chunk_size >= len(text):
            break  # we reached the end, avoid a tiny duplicate tail chunk
        start += chunk_size - overlap
    return pieces


def chunk_pages(pages: list[dict], chunk_size: int = CHUNK_SIZE,
                overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Turn page dictionaries (from Phase 2) into chunk dictionaries."""
    chunks = []
    for page in pages:
        pieces = split_text(page["text"], chunk_size, overlap)
        for index, piece in enumerate(pieces):
            chunks.append({
                "chunk_id": f'{page["document_name"]}_p{page["page_number"]}_c{index}',
                "document_name": page["document_name"],
                "page_number": page["page_number"],
                "text": piece,
            })
    return chunks