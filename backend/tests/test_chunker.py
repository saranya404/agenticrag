from app.rag.chunker import split_text, chunk_pages


def test_split_text_overlaps():
    text = "abcdefghij" * 10  # 100 characters
    chunks = split_text(text, chunk_size=40, overlap=10)
    assert len(chunks[0]) == 40
    assert chunks[0][-10:] == chunks[1][:10]  # the overlap


def test_short_text_gives_one_chunk():
    assert len(split_text("x" * 800, chunk_size=800, overlap=150)) == 1


def test_chunk_pages_keeps_metadata():
    pages = [{"document_name": "a.pdf", "page_number": 3, "text": "hello " * 200}]
    chunks = chunk_pages(pages, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(c["document_name"] == "a.pdf" and c["page_number"] == 3 for c in chunks)
    assert chunks[0]["chunk_id"] == "a.pdf_p3_c0"
    
def test_split_text_does_not_break_words():
    text = "Artificial Intelligence helps computers learn from data."

    chunks = split_text(text, chunk_size=20, overlap=5)

    for chunk in chunks:
        assert not chunk.startswith(" ")
        assert not chunk.endswith(" ")