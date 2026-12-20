"""Offline replay of the adaptive loop: evidence threshold tuning, abstention and escalation.

``app.services.questions.ask`` routes a question, reranks the candidates, keeps the top five
passages, and answers only if one scores at least the evidence threshold; otherwise it retries
once (Hybrid, or Hierarchical when Hybrid came first) and then abstains. Reranker scores depend
only on the question and passage, so the loop can be replayed exactly from the benchmark logs.

The sufficiency check is evaluated as a classifier whose score is the top reranker score:
positives are answerable questions whose gold passage is among the five evidence passages;
negatives are answerable questions whose gold passage is not, plus out-of-scope questions
(``data/challenge.csv``, tuning part). The threshold is chosen on validation by Youden's J
(true-positive rate minus false-positive rate); test answerable questions and the held-out
out-of-scope questions are scored once with it, with and without the escalation pass.

    python -m evals.retrieval_benchmark run challenge   # log the out-of-scope questions once
    python -m evals.adaptive tune                       # validation (+ tuning challenge) -> threshold
    python -m evals.adaptive final                      # test + held-out challenge at that threshold
"""
import csv
import json
import sys
from statistics import mean, median

import numpy as np

from evals.retrieval_benchmark import DATA, K, RESULTS, duplicate_groups, queries, score, strategy_ms

OUT = RESULTS / "adaptive"
TOP_EVIDENCE = 5  # passages passed to the generator, as in the app


def logs(split, part=None):
    meta = {q["query_id"]: q for q in queries(split)}
    with (RESULTS / split / "rankings.jsonl").open(encoding="utf-8") as stream:
        entries = [json.loads(line) for line in stream]
    entries = [e | dict(meta=meta[e["query_id"]]) for e in entries]
    return [e for e in entries if part is None or e["meta"].get("split") == part]


def router_v2_routes():
    with (DATA / "predictions_v2.csv").open(encoding="utf-8") as stream:
        return {r["query_id"]: r["prediction"] for r in csv.DictReader(stream)}


def routes_for(entries, recorded):
    """Router v2's route per query: the recorded snapshot, or the route logged at run time."""
    return {e["query_id"]: recorded.get(e["query_id"], e["routed"]) for e in entries}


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
    return dict(answered=bool(evidence), escalated=len(attempted) == 2, evidence=evidence,
                shown=[sid for _, (sid, _) in ranked], ms=ms)


def evaluate(entries, routes, threshold, escalate=True):
    """Answerable questions: answer and support rates, nDCG of shown passages, latency."""
    groups = duplicate_groups()
    out = []
    for e in entries:
        r = replay(e, routes[e["query_id"]], threshold, escalate)
        gold = groups[e["meta"]["source_id"]]
        r["ndcg"] = score(r["shown"][:K], gold)["ndcg"]
        r["supported"] = r["answered"] and any(s in gold for s in r["evidence"])
        out.append(r)
    ms = sorted(r["ms"] for r in out)
    answered = [r for r in out if r["answered"]]
    return dict(threshold=threshold, escalate=escalate, questions=len(out),
                answer_rate=round(mean(r["answered"] for r in out), 3),
                escalation_rate=round(mean(r["escalated"] for r in out), 3),
                supported_answer_rate=round(mean(r["supported"] for r in out), 3),
                unsupported_among_answered=round(mean(not r["supported"] for r in answered), 3) if answered else None,
                ndcg=round(mean(r["ndcg"] for r in out), 4),
                median_ms=round(median(ms), 1), p95_ms=round(ms[int(np.ceil(0.95 * len(ms))) - 1], 1))


def against_fixed_hybrid(entries, routes, threshold):
    """Router v2 and fixed Hybrid in the same loop (threshold, one escalation), so that latency
    includes every second search. Router v2 is charged its median single-threaded routing time."""
    from evals.retrieval_benchmark import cluster_bootstrap

    routing = json.loads((RESULTS / "ablations" / "summary.json").read_text(encoding="utf-8"))["test"]["routing_overhead"]["routing_ms_median"]
    groups, rows = duplicate_groups(), []
    for e in entries:
        gold, row = groups[e["meta"]["source_id"]], dict(scenario_id=e["meta"]["scenario_id"])
        for name, first in (("v2", routes[e["query_id"]]), ("hybrid", "Hybrid")):
            r = replay(e, first, threshold)
            row[f"{name}_ndcg"], row[f"{name}_ms"] = score(r["shown"][:K], gold)["ndcg"], r["ms"] + (routing if name == "v2" else 0)
        rows.append(row)
    v2_ms, hybrid_ms = (float(median(r[f"{n}_ms"] for r in rows)) for n in ("v2", "hybrid"))
    return dict(fixed_hybrid=evaluate(entries, {e["query_id"]: "Hybrid" for e in entries}, threshold),
                router_v2_median_ms_with_routing=round(v2_ms, 1), fixed_hybrid_median_ms=round(hybrid_ms, 1),
                latency_reduction=round(1 - v2_ms / hybrid_ms, 3),
                ndcg_delta=round(mean(r["v2_ndcg"] - r["hybrid_ndcg"] for r in rows), 4),
                ndcg_delta_ci95_scenario_bootstrap=cluster_bootstrap(rows, lambda r: r["v2_ndcg"] - r["hybrid_ndcg"]))


def evaluate_out_of_scope(entries, routes, threshold, escalate=True):
    """Out-of-scope questions: every answer is a false answer, every abstention is correct."""
    out = [replay(e, routes[e["query_id"]], threshold, escalate) for e in entries]
    by_category = {}
    for e, r in zip(entries, out):
        by_category.setdefault(e["meta"]["category"], []).append(not r["answered"])
    return dict(threshold=threshold, escalate=escalate, questions=len(out),
                abstention_rate=round(mean(not r["answered"] for r in out), 3),
                false_answer_rate=round(mean(r["answered"] for r in out), 3),
                abstention_by_category={k: round(mean(v), 3) for k, v in by_category.items()},
                median_ms=round(median(r["ms"] for r in out), 1))


def top_score(entry, route):
    ranked = entry["strategies"][route]["ranked"]
    return ranked[0][2] if ranked else 0.0


def roc(scores, positives):
    """ROC points and AUC (Mann-Whitney) for 'top score predicts usable evidence'."""
    scores, positives = np.asarray(scores), np.asarray(positives, dtype=bool)
    pos, neg = scores[positives], scores[~positives]
    auc = float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])) if len(pos) and len(neg) else None
    points = []
    for t in sorted(set(np.round(scores, 4)) | {0.0, 1.01}):
        tpr, fpr = float(np.mean(pos >= t)), float(np.mean(neg >= t))
        points.append(dict(threshold=float(t), tpr=round(tpr, 4), fpr=round(fpr, 4), j=round(tpr - fpr, 4)))
    return auc, points


def sufficiency_examples(answerable, out_of_scope, routes):
    groups = duplicate_groups()
    rows = []
    for e in answerable:
        ranked = e["strategies"][routes[e["query_id"]]]["ranked"]
        gold = groups[e["meta"]["source_id"]]
        rows.append((top_score(e, routes[e["query_id"]]), any(sid in gold for _, sid, _ in ranked[:TOP_EVIDENCE]), "answerable"))
    rows += [(top_score(e, routes[e["query_id"]]), False, "out-of-scope") for e in out_of_scope]
    return rows


def challenge_logged():
    return (RESULTS / "challenge" / "rankings.jsonl").exists()


def tune():
    recorded = router_v2_routes()
    answerable = logs("validation")
    oos = logs("challenge", part="tuning") if challenge_logged() else []
    routes = routes_for(answerable + oos, recorded)
    examples = sufficiency_examples(answerable, oos, routes)
    auc, points = roc([s for s, _, _ in examples], [p for _, p, _ in examples])
    best = max(points, key=lambda p: (p["j"], -p["threshold"]))
    threshold = round(best["threshold"], 4)
    sweep = [evaluate(answerable, routes, t) for t in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
    result = dict(split="validation", router="router v2", out_of_scope_tuning_questions=len(oos),
                  sufficiency_auc=round(auc, 4), youden_threshold=threshold, youden_point=best,
                  positives=sum(p for _, p, _ in examples), negatives=sum(not p for _, p, _ in examples),
                  at_threshold=dict(answerable=evaluate(answerable, routes, threshold),
                                    out_of_scope=evaluate_out_of_scope(oos, routes, threshold) if oos else None),
                  threshold_sweep=sweep)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation_tuning.json").write_text(json.dumps(result | dict(roc=points), indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def final():
    tuned = json.loads((OUT / "validation_tuning.json").read_text(encoding="utf-8"))
    if not tuned.get("out_of_scope_tuning_questions"):
        sys.exit("Tune with the out-of-scope tuning questions first (run challenge, then tune).")
    threshold = tuned["youden_threshold"]
    recorded = router_v2_routes()
    answerable, oos = logs("test"), logs("challenge", part="heldout")
    routes = routes_for(answerable + oos, recorded)
    result = dict(threshold=threshold, chosen_on="validation + out-of-scope tuning questions (Youden's J)",
                  escalation_ablation=dict(
                      with_escalation=dict(answerable=evaluate(answerable, routes, threshold, True),
                                           out_of_scope=evaluate_out_of_scope(oos, routes, threshold, True)),
                      without_escalation=dict(answerable=evaluate(answerable, routes, threshold, False),
                                              out_of_scope=evaluate_out_of_scope(oos, routes, threshold, False))),
                  milestone2_threshold_0_5=dict(answerable=evaluate(answerable, routes, 0.5),
                                                out_of_scope=evaluate_out_of_scope(oos, routes, 0.5)),
                  complete_loop_vs_fixed_hybrid={split: against_fixed_hybrid(entries, recorded, threshold)
                                                 for split, entries in (("validation", logs("validation")), ("test", answerable))})
    result["complete_loop_vs_fixed_hybrid"]["out_of_scope"] = evaluate_out_of_scope(
        oos, {e["query_id"]: "Hybrid" for e in oos}, threshold)
    (OUT / "test_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    commands = {"tune": tune, "final": final}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit("Usage: python -m evals.adaptive tune | final")
    commands[sys.argv[1]]()
