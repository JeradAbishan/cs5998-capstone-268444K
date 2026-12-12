import logging
from functools import cache
from time import perf_counter

from app.rag.embeddings import encoder
from app.rag.generation.gemini import generate
from app.rag.retrieval.reranker import rerank
from app.rag.retrieval.router import decide

log = logging.getLogger(__name__)


def extractive_answer(passages):
    """Fallback when the LLM is unavailable: return the evidence itself, with citations."""
    excerpts = [f"{p['title']}, {p['section']}: {' '.join(p['body'].split()[:60])}… [{p['id']}]"
                for p in passages]
    return ("Answer generation is unavailable right now, so the most relevant passages are "
            "shown instead.\n\n" + "\n\n".join(excerpts))


def ask(question, store, threshold):
    started = perf_counter()
    first, scores, kind = decide(question)
    elapsed = perf_counter() - started  # routing time counts towards retrieval latency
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
        metrics = dict(strategy_scores=scores, score_kind=kind, retrieval_ms=round(elapsed * 1000),
                       retrieved_count=len(seen))
        if sufficient:
            try:
                result = generate(question, sufficient)
            except Exception:
                # LLM outage, timeout, quota or missing key: degrade to cited extracts.
                log.exception("Answer generation failed; returning extractive fallback")
                return dict(route=first, attempted=attempted, abstained=False, fallback=True,
                            answer=extractive_answer(sufficient), sources=sufficient, **metrics)
            if result:
                answer, sources = result
                return dict(route=first, attempted=attempted, abstained=False, answer=answer, sources=sources, **metrics)
    return dict(route=first, attempted=attempted, abstained=True, **metrics,
                answer="The indexed sources provide insufficient evidence to answer this question.",
                sources=ranked)
