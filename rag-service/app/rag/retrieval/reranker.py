from functools import cache
from threading import Lock

MODEL_LOCK = Lock()
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"  # pinned Hugging Face commit


@cache
def reranker():
    from sentence_transformers import CrossEncoder
    from torch.nn import Sigmoid
    return CrossEncoder(MODEL_NAME, revision=MODEL_REVISION, activation_fn=Sigmoid())


def rerank(question, rows):
    if not rows:
        return []
    with MODEL_LOCK:
        model = reranker()
    pairs = [(question, f"{r['title']} | {r['section']}\n{r['body']}") for r in rows]
    scores = model.predict(pairs, show_progress_bar=False)
    ranked = [dict(row, score=float(score)) for row, score in zip(rows, scores, strict=True)]
    return sorted(ranked, key=lambda r: -r["score"])
