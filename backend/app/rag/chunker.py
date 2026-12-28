from app.config import CHUNK_SIZE, CHUNK_OVERLAP
from langchain_text_splitters import RecursiveCharacterTextSplitter

# def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
#     if overlap >= chunk_size:
#         raise ValueError("overlap must be smaller than chunk_size")
#     pieces = []
#     start = 0
#     while start < len(text):
#         end = start + chunk_size

#         if end < len(text):
#             # Move the ending position to the previous space
#             space = text.rfind(" ", start, end)
#             if space > start:
#                 end = space
#         piece = text[start:end].strip()

#         if piece:
#             pieces.append(piece)

#         if end >= len(text):
#             break

#         start = end - overlap

#     return pieces

def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""],
        length_function=len
    )

    return splitter.split_text(text)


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