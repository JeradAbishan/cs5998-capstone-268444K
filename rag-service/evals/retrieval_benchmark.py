"""Retrieval benchmark: four fixed strategies vs the learned router vs a per-query oracle.

Gold evidence for each query is its source record (``source_id`` = L<line>.<slot> in
data/data.json). The benchmark corpus lives in its own database so it never mixes with
documents uploaded through the app.

    docker exec newfolder-postgres-1 createdb -U legal legal_bench
    set BENCH_DATABASE_URL=postgresql://legal:legal_local@127.0.0.1:5433/legal_bench
    python -m evals.retrieval_benchmark index      # once, ~15 min on CPU
    python -m evals.retrieval_benchmark run        # writes evals/results/
"""
import csv
import json
import math
import os
import random
import statistics as st
import sys
import time
from collections import Counter

from app.core.config import SERVICE_ROOT
from app.db.connection import initialize
from app.rag.embeddings import encoder
from app.rag.retrieval.reranker import rerank
from app.rag.retrieval.router import router
from app.rag.vectorstore.postgres import Store
from app.schemas.models import Document

ROUTES = ["BM25", "Dense", "Hybrid", "Hierarchical"]
DATA = SERVICE_ROOT.parent / "data"
RESULTS = SERVICE_ROOT / "evals" / "results"
SEED = 42


def store():
    dsn = os.getenv("BENCH_DATABASE_URL")
    if not dsn:
        sys.exit("Set BENCH_DATABASE_URL to a separate pgvector database (see module docstring).")
    return Store(dsn)


def records():
    """Yield (source_id, record) for data.json, applying the notebook's two text repairs.

    Source IDs use the release format L<4-digit line>.<slot>, e.g. L0733.1, so they
    match the source_id column of the split files.
    """
    decoder = json.JSONDecoder()
    for line_no, text in enumerate((DATA / "data.json").read_text(encoding="utf-8-sig").splitlines(), 1):
        if line_no == 3741:
            text = text.replace('"given as hereinbefore provided"', r'\"given as hereinbefore provided\"')
        text = text.removesuffix("Thinking")
        slot = 0
        while text.strip():
            record, end = decoder.raw_decode(text.lstrip())
            text = text.lstrip()[end:]
            slot += 1
            yield f"L{line_no:04d}.{slot}", record


def index():
    db = store()
    initialize(db.dsn)
    started = time.time()
    for n, (source_id, r) in enumerate(records(), 1):
        doc = Document(title=r["instruction"][:300] or "Untitled",
                       sections=[{"heading": "Answer", "text": r["output"] or r["instruction"]}])
        db.replace(source_id, doc, encoder.embed)
        if n % 500 == 0:
            print(f"{n} indexed ({time.time() - started:.0f}s)", flush=True)
    print(f"Indexed {n} records in {time.time() - started:.0f}s")


def score(ranked, gold):
    ids = [r["source_id"] for r in ranked][:10]
    rank = next((i for i, s in enumerate(ids, 1) if s == gold), None)
    return dict(recall=float(rank is not None), mrr=1 / rank if rank else 0.0,
                ndcg=1 / math.log2(rank + 1) if rank else 0.0)


def run(split="test"):
    db, model = store(), router()
    queries = list(csv.DictReader((DATA / f"{split}.csv").open(encoding="utf-8")))
    encoder.embed(["warm-up"])
    rerank("warm-up", [dict(id=0, title="", section="", body="warm-up")])
    rows = []
    for q in queries:
        t = time.perf_counter(); vec = encoder.embed([q["question"]])[0]; embed_ms = 1000 * (time.perf_counter() - t)
        t = time.perf_counter(); routed = str(model.predict([q["question"]])[0]); route_ms = 1000 * (time.perf_counter() - t)
        row = dict(query_id=q["query_id"], label=q["label"], routed=routed, route_ms=round(route_ms, 2))
        for s in ROUTES:
            t = time.perf_counter()
            ranked = rerank(q["question"], db.search(s, q["question"], lambda: vec))
            ms = 1000 * (time.perf_counter() - t) + (0 if s == "BM25" else embed_ms)
            row.update({f"{s}_{k}": v for k, v in score(ranked, q["source_id"]).items()}, **{f"{s}_ms": round(ms, 1)})
        row["oracle"] = max(ROUTES, key=lambda s: (row[f"{s}_ndcg"], -row[f"{s}_ms"]))
        rows.append(row)

    def system(name, choose, extra_ms=lambda r: 0):
        picks = [(r, choose(r)) for r in rows]
        ms = sorted(r[f"{s}_ms"] + extra_ms(r) for r, s in picks)
        return dict(system=name, **{k: round(st.mean(r[f"{s}_{k}"] for r, s in picks), 3) for k in ("recall", "mrr", "ndcg")},
                    median_ms=round(st.median(ms)), p95_ms=round(ms[math.ceil(0.95 * len(ms)) - 1]))

    table = [system(s, lambda r, s=s: s) for s in ROUTES]
    best = max(table, key=lambda t: t["ndcg"])["system"]   # strongest fixed baseline
    table += [system("Router (learned)", lambda r: r["routed"], lambda r: r["route_ms"]),
              system("Provisional label", lambda r: r["label"]),
              system("Oracle (best per query)", lambda r: r["oracle"])]

    # Paired bootstrap 95% CI for router minus best fixed baseline (nDCG@10).
    rng = random.Random(SEED)
    diffs = [r[f"{r['routed']}_ndcg"] - r[f"{best}_ndcg"] for r in rows]
    boots = sorted(st.mean(rng.choices(diffs, k=len(diffs))) for _ in range(10_000))
    router_row, best_row = table[4], next(t for t in table if t["system"] == best)
    summary = dict(
        split=split, queries=len(rows), best_fixed=best,
        ndcg_delta_router_vs_best=round(st.mean(diffs), 3),
        ndcg_delta_ci95=[round(boots[249], 3), round(boots[9749], 3)],
        median_latency_reduction=round(1 - router_row["median_ms"] / best_row["median_ms"], 3),
        all_strategies_miss=round(st.mean(all(r[f"{s}_recall"] == 0 for s in ROUTES) for r in rows), 3),
        oracle_winner_counts=dict(Counter(r["oracle"] for r in rows)),
        provisional_label_matches_oracle=round(st.mean(r["label"] == r["oracle"] for r in rows), 3),
        target="median latency -15% with nDCG@10 loss <= 0.02 vs best fixed baseline",
    )

    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / f"per_query_{split}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with (RESULTS / f"summary_{split}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader(); writer.writerows(table)
    (RESULTS / f"summary_{split}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{split}: {len(rows)} queries, reranked top-16, gold = source passage")
    print(f"{'System':26}{'Recall@10':>10}{'MRR@10':>8}{'nDCG@10':>9}{'med ms':>8}{'p95 ms':>8}")
    for t in table:
        print(f"{t['system']:26}{t['recall']:10.3f}{t['mrr']:8.3f}{t['ndcg']:9.3f}{t['median_ms']:8}{t['p95_ms']:8}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "run"
    if command == "index":
        index()
    elif command == "run":
        run(sys.argv[2] if len(sys.argv) > 2 else "test")
    else:
        sys.exit("Usage: python -m evals.retrieval_benchmark [index|run [split]]")
