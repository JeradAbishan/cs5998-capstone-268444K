from functools import cache
from threading import Lock

MODEL_LOCK = Lock()
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # pinned Hugging Face commit


@cache
def encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION)


def embed(texts):
    with MODEL_LOCK:
        model = encoder()
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
