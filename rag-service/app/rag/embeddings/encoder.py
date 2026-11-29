from functools import cache
from threading import Lock

MODEL_LOCK = Lock()


@cache
def encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def embed(texts):
    with MODEL_LOCK:
        model = encoder()
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
