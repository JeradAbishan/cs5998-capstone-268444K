"""End-to-end answers on a test sample: router v2 vs the strongest fixed strategy, with Gemini.

Both systems run the same pipeline as the app (``app.services.questions.ask``: route, rerank,
evidence threshold, one retry, abstain, cited extracts if the generator fails); only the first
route differs (router v2 vs always Hybrid). Records answer, abstention and fallback rates, whether
a cited passage is the gold evidence, retrieval and generation latency, and Gemini token usage.

It also writes a blinded citation-audit sheet: each claim with the passage text it cites, keyed
by a random answer ID so the reviewer cannot tell which system produced it.

    set BENCH_DATABASE_URL=postgresql://legal:legal_local@127.0.0.1:5433/legal_bench
    python -m evals.answers run          # ~10 min, 80 Gemini calls (free tier)
"""
import csv
import json
import os
import random
import re
import sys
import time
from statistics import mean, median
from unittest.mock import patch

from evals.retrieval_benchmark import DATA, RESULTS, SEED, duplicate_groups, queries

OUT = RESULTS / "answers"
SAMPLE_PER_LABEL = 10
PAUSE_S = 4.5  # stay under the free-tier request rate
SYSTEMS = ("LexAdaptive (router v2)", "Fixed Hybrid baseline")


def sample():
    """10 test questions per rubric label, drawn with a fixed seed."""
    rng = random.Random(SEED)
    rows = queries("test")
    picked = []
    for label in ("BM25", "Dense", "Hybrid", "Hierarchical"):
        picked += rng.sample([r for r in rows if r["label"] == label], SAMPLE_PER_LABEL)
    return picked


def claims(answer):
    """Split a generated answer into (claim text, cited passage IDs)."""
    out = []
    for block in answer.split("\n\n"):
        ids = [int(x) for x in re.findall(r"\[(\d+)\]", block)]
        text = re.sub(r"(\s*\[\d+\])+\s*$", "", block).strip()
        if text and ids:
            out.append((text, ids))
    return out


def run():
    from langchain_core.callbacks import get_usage_metadata_callback
    from app.rag.vectorstore.postgres import Store
    from app.services import questions
    threshold = float(os.getenv("EVIDENCE_THRESHOLD", "0.87"))
    store = Store(os.environ["BENCH_DATABASE_URL"])
    groups = duplicate_groups()
    rng = random.Random(SEED + 1)
    rows, audit, key = [], [], []
    for n, q in enumerate(sample(), 1):
        for system in SYSTEMS:
            fixed = patch.object(questions, "decide", return_value=("Hybrid", {}, "fixed")) \
                if system == SYSTEMS[1] else patch.object(questions, "decide", wraps=questions.decide)
            with fixed, get_usage_metadata_callback() as usage:
                started = time.perf_counter()
                result = questions.ask(q["question"], store, threshold)
                total_ms = 1000 * (time.perf_counter() - started)
            tokens = {k: sum(u.get(k, 0) for u in usage.usage_metadata.values()) for k in ("input_tokens", "output_tokens")}
            gold = groups[q["source_id"]]
            by_id = {s["id"]: s for s in result["sources"]}
            answered = not result["abstained"]
            parsed = claims(result["answer"]) if answered and not result.get("fallback") else []
            cited = {i for _, ids in parsed for i in ids}
            answer_id = f"A{rng.randrange(16**6):06x}"
            rows.append(dict(
                query_id=q["query_id"], label=q["label"], system=system, answer_id=answer_id,
                route=result["route"], attempted="+".join(result["attempted"]), answered=answered,
                abstained=result["abstained"], fallback=bool(result.get("fallback")), claims=len(parsed),
                gold_in_evidence=any(s["source_id"] in gold for s in result["sources"]),
                gold_cited=any(by_id[i]["source_id"] in gold for i in cited if i in by_id),
                retrieval_ms=result["retrieval_ms"], total_ms=round(total_ms),
                generation_ms=round(total_ms - result["retrieval_ms"]) if answered else 0, **tokens))
            key.append(dict(answer_id=answer_id, query_id=q["query_id"], system=system))
            for text, ids in parsed:
                audit.append(dict(answer_id=answer_id, question=q["question"], claim=text,
                                  cited_ids=" ".join(map(str, ids)),
                                  cited_text="\n---\n".join(f"[{i}] {by_id[i]['body']}" for i in ids if i in by_id),
                                  verdict="", note=""))
            print(f"{n:2}/40 {system[:12]:12} {result['route']:12} answered={answered} fallback={bool(result.get('fallback'))} "
                  f"claims={len(parsed)} {round(total_ms)} ms", flush=True)
            time.sleep(PAUSE_S)

    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "answers_test.csv", rows)
    write(OUT / "audit_key.csv", key)
    rng.shuffle(audit)
    for i, row in enumerate(audit, 1):
        row["audit_no"] = i
    review = DATA / "review" / "citation_audit.csv"
    write(review, [{"audit_no": r["audit_no"], **{k: v for k, v in r.items() if k != "audit_no"}} for r in audit],
          encoding="utf-8-sig")
    summary = {}
    for system in SYSTEMS:
        rs = [r for r in rows if r["system"] == system]
        ok = [r for r in rs if r["answered"] and not r["fallback"]]
        summary[system] = dict(
            questions=len(rs), answer_rate=round(mean(r["answered"] for r in rs), 3),
            abstention_rate=round(mean(r["abstained"] for r in rs), 3), fallback_rate=round(mean(r["fallback"] for r in rs), 3),
            gold_cited_among_generated=round(mean(r["gold_cited"] for r in ok), 3) if ok else None,
            claims_per_answer=round(mean(r["claims"] for r in ok), 2) if ok else None,
            median_total_ms=round(median(r["total_ms"] for r in rs)),
            median_generation_ms=round(median(r["generation_ms"] for r in ok)) if ok else None,
            mean_input_tokens=round(mean(r["input_tokens"] for r in ok)) if ok else None,
            mean_output_tokens=round(mean(r["output_tokens"] for r in ok)) if ok else None)
    summary["note"] = ("Gemini free tier: no charge for these calls. Token counts allow costing on a paid tier; "
                       f"threshold {threshold}; sample of {len(rows) // 2} test questions, {SAMPLE_PER_LABEL} per rubric label.")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Citation audit sheet: {review} ({len(audit)} claims)")


def write(path, rows, encoding="utf-8"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding=encoding) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    if sys.argv[1:] != ["run"]:
        sys.exit("Usage: python -m evals.answers run")
    run()
