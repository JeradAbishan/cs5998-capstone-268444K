from functools import cache
from threading import Lock

MODEL_LOCK = Lock()


@cache
def reranker():
    from sentence_transformers import CrossEncoder
    from torch.nn import Sigmoid
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", activation_fn=Sigmoid())


def rerank(question, rows):
    if not rows:
        return []
    with MODEL_LOCK:
        model = reranker()
    pairs = [(question, f"{r['title']} | {r['section']}\n{r['body']}") for r in rows]
    scores = model.predict(pairs, show_progress_bar=False)
    ranked = [dict(row, score=float(score)) for row, score in zip(rows, scores, strict=True)]
    return sorted(ranked, key=lambda r: -r["score"])
