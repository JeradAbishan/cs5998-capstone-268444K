"""Offline replay of the adaptive loop: evidence threshold tuning and the escalation ablation.

``app.services.questions.ask`` routes a question, reranks the candidates, keeps the top five
passages, and answers only if one scores at least the evidence threshold; otherwise it retries
once (Hybrid, or Hierarchical when Hybrid came first) and then abstains. Reranker scores depend
only on the question and passage, so the loop can be replayed exactly from the benchmark logs.

The sufficiency check is evaluated as a classifier: the top reranker score should predict
whether the gold passage is among the five passages the generator would see. The threshold is
chosen on validation by Youden's J (true-positive rate minus false-positive rate) instead of the
untuned 0.5 used at Milestone 2.

    python -m evals.adaptive tune               # validation: ROC, AUC, threshold, escalation ablation
"""
import json
import sys
from statistics import mean, median

import numpy as np

from evals.retrieval_benchmark import K, RESULTS, ROUTES, duplicate_groups, queries, score, strategy_ms

OUT = RESULTS / "adaptive"
TOP_EVIDENCE = 5  # passages passed to the generator, as in the app


def logs(split):
    meta = {q["query_id"]: q for q in queries(split)}
    with (RESULTS / split / "rankings.jsonl").open(encoding="utf-8") as stream:
        return [json.loads(line) | dict(meta=meta[json.loads(line)["query_id"]]) for line in stream]


def alternative(route):
    return "Hierarchical" if route == "Hybrid" else "Hybrid"


def replay(entry, first, threshold, escalate=True):
    """Replay ask() for one logged query. Returns the outcome, the passages shown and the latency."""
    seen, attempted = {}, []
    for route in (first, alternative(first)) if escalate else (first,):
        attempted.append(route)
        for pid, sid, s in entry["strategies"][route]["ranked"]:
            seen.setdefault(pid, (sid, s))
        ranked = sorted(seen.items(), key=lambda kv: -kv[1][1])
        evidence = [sid for _, (sid, s) in ranked[:TOP_EVIDENCE] if s >= threshold]
        if evidence:
            break
    # Embedding is computed once per question; the second pass reuses it.
    ms = sum(strategy_ms(entry, r) for r in attempted)
    if len(attempted) == 2 and "BM25" not in attempted:
        ms -= entry["embed_ms"]
    shown = [sid for _, (sid, _) in ranked]
    return dict(answered=bool(evidence), escalated=len(attempted) == 2, evidence=evidence, shown=shown,
                top_score=ranked[0][1][1] if ranked else 0.0, ms=ms)


def evaluate(entries, routes, threshold, escalate=True):
    groups = duplicate_groups()
    out = []
    for e in entries:
        r = replay(e, routes[e["query_id"]], threshold, escalate)
        gold = groups[e["meta"]["source_id"]] if e["meta"].get("source_id") else frozenset()
        r["ndcg"] = score(r["shown"][:K], gold)["ndcg"]
        r["supported"] = r["answered"] and any(s in gold for s in r["evidence"])
        out.append(r)
    ms = sorted(r["ms"] for r in out)
    answered = [r for r in out if r["answered"]]
    return dict(threshold=threshold, escalate=escalate,
                answer_rate=round(mean(r["answered"] for r in out), 3),
                escalation_rate=round(mean(r["escalated"] for r in out), 3),
                supported_answer_rate=round(mean(r["supported"] for r in out), 3),
                unsupported_among_answered=round(mean(not r["supported"] for r in answered), 3) if answered else None,
                ndcg=round(mean(r["ndcg"] for r in out), 4),
                median_ms=round(median(ms), 1), p95_ms=round(ms[int(np.ceil(0.95 * len(ms))) - 1], 1))


def roc(scores, positives):
    """ROC points and AUC (Mann-Whitney) for 'top score predicts gold in the evidence'."""
    scores, positives = np.asarray(scores), np.asarray(positives, dtype=bool)
    pos, neg = scores[positives], scores[~positives]
    auc = float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])) if len(pos) and len(neg) else None
    points = []
    for t in sorted(set(np.round(scores, 4)) | {0.0, 1.01}):
        tpr = float(np.mean(pos >= t)) if len(pos) else 0.0
        fpr = float(np.mean(neg >= t)) if len(neg) else 0.0
        points.append(dict(threshold=float(t), tpr=round(tpr, 4), fpr=round(fpr, 4), j=round(tpr - fpr, 4)))
    return auc, points


def sufficiency_examples(entries, routes):
    """Per query: top reranker score of the first route and whether gold is in its top five."""
    groups = duplicate_groups()
    rows = []
    for e in entries:
        ranked = e["strategies"][routes[e["query_id"]]]["ranked"]
        gold = groups[e["meta"]["source_id"]]
        rows.append((ranked[0][2] if ranked else 0.0, any(sid in gold for _, sid, _ in ranked[:TOP_EVIDENCE])))
    return rows


def tune(routes_by_split=None):
    entries = logs("validation")
    routes = (routes_by_split or {}).get("validation") or {e["query_id"]: e["routed"] for e in entries}
    examples = sufficiency_examples(entries, routes)
    auc, points = roc([s for s, _ in examples], [p for _, p in examples])
    best = max(points, key=lambda p: (p["j"], -p["threshold"]))
    threshold = round(best["threshold"], 4)
    sweep = [evaluate(entries, routes, t) for t in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, threshold)]
    ablation = [evaluate(entries, routes, threshold, escalate=True), evaluate(entries, routes, threshold, escalate=False)]
    result = dict(split="validation", router="logged router v1" if not routes_by_split else "supplied routes",
                  sufficiency_auc=round(auc, 4), youden_threshold=threshold, youden_point=best,
                  positives=sum(p for _, p in examples), negatives=sum(not p for _, p in examples),
                  threshold_sweep=sweep, escalation_ablation=ablation)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation_tuning.json").write_text(json.dumps(result | dict(roc=points), indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    commands = {"tune": tune}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit("Usage: python -m evals.adaptive tune")
    commands[sys.argv[1]]()
