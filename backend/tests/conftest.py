import pytest
import chromadb

from app.rag import vector_store


@pytest.fixture
def empty_store(monkeypatch):

    # Create an in-memory ChromaDB client
    client = chromadb.EphemeralClient()

    # Create an empty test collection
    collection = client.create_collection(
        name="test_documents",
        configuration={"hnsw": {"space": "cosine"}},
    )

    # Make vector_store use this test collection
    monkeypatch.setattr(
        vector_store,
        "_collection",
        collection
    )

    return collection