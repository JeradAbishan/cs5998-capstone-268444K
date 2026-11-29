from functools import cache
from time import perf_counter

from app.rag.embeddings import encoder
from app.rag.generation.gemini import generate
from app.rag.retrieval.reranker import rerank
from app.rag.retrieval.router import probabilities


def ask(question, store, threshold):
    weights = probabilities(question)
    first = max(weights, key=weights.get)
    elapsed = 0.0
    attempted = []
    seen = {}

    @cache
    def query_vector():
        return encoder.embed([question])[0]

    alternative = "Hierarchical" if first == "Hybrid" else "Hybrid"
    for route in (first, alternative):
        started = perf_counter()
        attempted.append(route)
        rows = store.search(route, question, query_vector)
        fresh = [row for row in rows if row["id"] not in seen]
        for row in rerank(question, fresh):
            seen[row["id"]] = row
        ranked = sorted(seen.values(), key=lambda r: -r["score"])[:5]
        sufficient = [row for row in ranked if row["score"] >= threshold]
        elapsed += perf_counter() - started
        metrics = dict(probabilities=weights, retrieval_ms=round(elapsed * 1000), retrieved_count=len(seen))
        if sufficient:
            result = generate(question, sufficient)
            if result:
                answer, sources = result
                return dict(route=first, attempted=attempted, abstained=False, answer=answer, sources=sources, **metrics)
    return dict(route=first, attempted=attempted, abstained=True, **metrics,
                answer="The indexed sources provide insufficient evidence to answer this question.",
                sources=ranked)
