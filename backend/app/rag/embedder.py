from sentence_transformers import SentenceTransformer
from app.config import EMBEDDING_MODEL

_model = None  # loaded once, then reused


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Convert a list of texts into a list of vectors."""
    vectors = get_model().encode(texts, normalize_embeddings=True)
    return vectors.tolist()