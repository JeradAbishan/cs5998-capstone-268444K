"""Retrieval benchmark: four fixed strategies vs routing policies vs a per-query oracle.

Gold evidence for each query is its source record (``source_id`` = L<4-digit line>.<slot> in
data/data.json). Records whose normalised answer text is identical to the gold record's answer
are also relevant (duplicate-aware gold); strict single-record scores are reported alongside.
The benchmark corpus lives in its own database so it never mixes with documents uploaded
through the app.

``run`` logs, for every query and strategy, the retrieved order before and after reranking
and the latency of each stage (embed, search, rerank) to ``evals/results/<split>/rankings.jsonl``.
Every later analysis (summaries, measured routing labels, threshold tuning, escalation and
reranker ablations) is computed from these logs without querying the database again.

    docker exec newfolder-postgres-1 createdb -U legal legal_bench
    set BENCH_DATABASE_URL=postgresql://legal:legal_local@127.0.0.1:5433/legal_bench
    python -m evals.retrieval_benchmark index              # once, ~15 min on CPU
    python -m evals.retrieval_benchmark run validation     # resumable
    python -m evals.retrieval_benchmark summarize validation
    python -m evals.retrieval_benchmark run test
    python -m evals.retrieval_benchmark summarize test     # best fixed baseline chosen on validation
"""
import csv
import json
import math
import os
import random
import re
import statistics as st
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from functools import cache

from app.core.config import SERVICE_ROOT

ROUTES = ["BM25", "Dense", "Hybrid", "Hierarchical"]
DATA = SERVICE_ROOT.parent / "data"
# BENCH_VARIANT=section indexes one passage per section instead of 100-word windows (chunking
# ablation); its database and results are kept separate from the main benchmark.
VARIANT = os.getenv("BENCH_VARIANT", "")
RESULTS = SERVICE_ROOT / "evals" / "results" / (f"variant_{VARIANT}" if VARIANT else "")
SEED = 42
K = 10            # evaluation depth: Recall@10, MRR@10, nDCG@10
CANDIDATES = 16   # candidate budget per strategy before reranking (as in the app)


def store():
    from app.rag.vectorstore.postgres import Store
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


def normalized(text):
    """The preprocessing notebook's audit key: case-folded, Unicode-decomposed alphanumerics."""
    return " ".join(re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKD", text).casefold()))


@cache
def duplicate_groups():
    """Map each source ID to every source ID whose indexed answer text is identical."""
    by_text = defaultdict(set)
    ids = {}
    for source_id, r in records():
        key = normalized(r["output"] or r["instruction"])
        ids[source_id] = key
        by_text[key].add(source_id)
    return {sid: frozenset(by_text[key]) if key else frozenset({sid}) for sid, key in ids.items()}


def queries(split):
    with (DATA / f"{split}.csv").open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def index():
    from app.db.connection import initialize
    from app.rag.embeddings import encoder
    from app.schemas.models import Document
    db = store()
    initialize(db.dsn)
    if VARIANT == "section":
        from app.rag.vectorstore import postgres
        postgres.passages = lambda text: iter([" ".join(text.split())])  # whole section as one passage
    elif VARIANT:
        sys.exit(f"Unknown BENCH_VARIANT: {VARIANT}")
    started = time.time()
    for n, (source_id, r) in enumerate(records(), 1):
        doc = Document(title=r["instruction"][:300] or "Untitled",
                       sections=[{"heading": "Answer", "text": r["output"] or r["instruction"]}])
        db.replace(source_id, doc, encoder.embed)
        if n % 500 == 0:
            print(f"{n} indexed ({time.time() - started:.0f}s)", flush=True)
    print(f"Indexed {n} records in {time.time() - started:.0f}s")


def run(split):
    """Log rankings and stage latencies for every query and strategy. Resumes an interrupted run."""
    from app.rag.embeddings import encoder
    from app.rag.retrieval.reranker import rerank
    from app.rag.retrieval.router import router
    db, model = store(), router()
    out = RESULTS / split / "rankings.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["query_id"] for line in out.open(encoding="utf-8")} if out.exists() else set()
    todo = [q for q in queries(split) if q["query_id"] not in done]
    print(f"{split}: {len(done)} already logged, {len(todo)} to run", flush=True)
    encoder.embed(["warm-up"])
    rerank("warm-up", [dict(id=0, title="", section="", body="warm-up")])
    rng = random.Random(f"{SEED}:{split}")
    started = time.time()
    with out.open("a", encoding="utf-8") as log:
        for n, q in enumerate(todo, 1):
            t = time.perf_counter(); vec = encoder.embed([q["question"]])[0]; embed_ms = 1000 * (time.perf_counter() - t)
            t = time.perf_counter(); routed = str(model.predict([q["question"]])[0]); route_ms = 1000 * (time.perf_counter() - t)
            entry = dict(query_id=q["query_id"], embed_ms=round(embed_ms, 2), routed=routed,
                         route_ms=round(route_ms, 2), strategies={})
            order = ROUTES[:]
            rng.shuffle(order)  # vary execution order so database caching favours no strategy
            for s in order:
                t = time.perf_counter(); rows = db.search(s, q["question"], lambda: vec, limit=CANDIDATES); search_ms = 1000 * (time.perf_counter() - t)
                t = time.perf_counter(); ranked = rerank(q["question"], rows); rerank_ms = 1000 * (time.perf_counter() - t)
                entry["strategies"][s] = dict(
                    search_ms=round(search_ms, 2), rerank_ms=round(rerank_ms, 2),
                    raw=[[r["id"], r["source_id"]] for r in rows],
                    ranked=[[r["id"], r["source_id"], round(r["score"], 6)] for r in ranked])
            log.write(json.dumps(entry) + "\n")
            log.flush()
            if n % 50 == 0:
                print(f"{n}/{len(todo)} ({time.time() - started:.0f}s)", flush=True)
    print(f"{split}: logged {len(done) + len(todo)} queries")


def score(source_ids, relevant):
    """Binary relevance; duplicate copies of one answer count as a single relevant item."""
    rank = next((i for i, s in enumerate(source_ids[:K], 1) if s in relevant), None)
    return dict(recall=float(rank is not None), mrr=1 / rank if rank else 0.0,
                ndcg=1 / math.log2(rank + 1) if rank else 0.0)


def strategy_ms(entry, s, reranked=True):
    """Retrieval latency charged to a strategy: query embedding (not needed by BM25) + search (+ rerank)."""
    x = entry["strategies"][s]
    return (0 if s == "BM25" else entry["embed_ms"]) + x["search_ms"] + (x["rerank_ms"] if reranked else 0)


def load(split):
    """Per-query table built from the ranking log: metrics, latencies and top reranker scores."""
    path = RESULTS / split / "rankings.jsonl"
    if not path.exists():
        sys.exit(f"No ranking log for {split}; run: python -m evals.retrieval_benchmark run {split}")
    meta = {q["query_id"]: q for q in queries(split)}
    groups = duplicate_groups()
    rows = []
    for line in path.open(encoding="utf-8"):
        e = json.loads(line)
        q = meta[e["query_id"]]
        gold = q["source_id"]
        row = dict(query_id=e["query_id"], scenario_id=q["scenario_id"], topic=q["topic"], label=q["label"],
                   routed=e["routed"], route_ms=e["route_ms"], embed_ms=e["embed_ms"])
        for s in ROUTES:
            x = e["strategies"][s]
            ranked_ids = [r[1] for r in x["ranked"]]
            raw_ids = [r[1] for r in x["raw"]]
            row.update({f"{s}_{k}": v for k, v in score(ranked_ids, groups[gold]).items()})
            row[f"{s}_strict_ndcg"] = score(ranked_ids, {gold})["ndcg"]
            row[f"{s}_norerank_ndcg"] = score(raw_ids, groups[gold])["ndcg"]
            row[f"{s}_ms"] = round(strategy_ms(e, s), 1)
            row[f"{s}_norerank_ms"] = round(strategy_ms(e, s, reranked=False), 1)
            row[f"{s}_top_score"] = x["ranked"][0][2] if x["ranked"] else 0.0
        row["oracle"] = max(ROUTES, key=lambda s: (row[f"{s}_ndcg"], -row[f"{s}_ms"]))
        rows.append(row)
    if len(rows) != len(meta):
        print(f"warning: {split} log has {len(rows)} of {len(meta)} queries", file=sys.stderr)
    return rows


def evaluate(rows, name, choose, extra_ms=lambda r: 0, suffix=""):
    """Mean metrics and latency percentiles for a policy that picks one strategy per query."""
    picks = [(r, choose(r)) for r in rows]
    ms = sorted(r[f"{s}{suffix}_ms"] + extra_ms(r) for r, s in picks)
    metrics = {k: round(st.mean(r[f"{s}_{k}"] for r, s in picks), 3) for k in ("recall", "mrr")} if not suffix else {}
    return dict(system=name, **metrics,
                ndcg=round(st.mean(r[f"{s}{suffix}_ndcg"] for r, s in picks), 3),
                strict_ndcg=round(st.mean(r[f"{s}_strict_ndcg"] for r, s in picks), 3) if not suffix else None,
                median_ms=round(st.median(ms)), p95_ms=round(ms[math.ceil(0.95 * len(ms)) - 1]))


def cluster_bootstrap(rows, diff, seed=SEED, draws=10_000):
    """95% CI for a mean paired difference, resampling whole scenarios (4 related questions each)."""
    by_scenario = defaultdict(list)
    for r in rows:
        by_scenario[r["scenario_id"]].append(diff(r))
    clusters = list(by_scenario.values())
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        sample = [v for c in rng.choices(clusters, k=len(clusters)) for v in c]
        means.append(st.mean(sample))
    means.sort()
    return [round(means[int(0.025 * draws)], 3), round(means[int(0.975 * draws) - 1], 3)]


def best_fixed():
    """The strongest fixed strategy by validation nDCG@10 (never chosen on test)."""
    rows = load("validation")
    return max(ROUTES, key=lambda s: st.mean(r[f"{s}_ndcg"] for r in rows))


def summarize(split):
    rows = load(split)
    best = best_fixed()
    table = [evaluate(rows, s, lambda r, s=s: s) for s in ROUTES]
    table += [evaluate(rows, "Router v1 (provisional labels)", lambda r: r["routed"], lambda r: r["route_ms"]),
              evaluate(rows, "Rubric label (no model)", lambda r: r["label"]),
              evaluate(rows, "Oracle (best per query)", lambda r: r["oracle"])]
    table += [evaluate(rows, f"{s} without reranker", lambda r, s=s: s, suffix="_norerank") for s in ROUTES]
    router_row = table[4]
    best_row = next(t for t in table if t["system"] == best)
    summary = dict(
        split=split, queries=len(rows), best_fixed_on_validation=best,
        router_v1_ndcg_delta=round(router_row["ndcg"] - best_row["ndcg"], 3),
        router_v1_ndcg_delta_ci95_scenario_bootstrap=cluster_bootstrap(
            rows, lambda r: r[f"{r['routed']}_ndcg"] - r[f"{best}_ndcg"]),
        router_v1_median_latency_reduction=round(1 - router_row["median_ms"] / best_row["median_ms"], 3),
        all_strategies_miss=round(st.mean(all(r[f"{s}_recall"] == 0 for s in ROUTES) for r in rows), 3),
        oracle_winner_counts=dict(Counter(r["oracle"] for r in rows)),
        rubric_label_matches_oracle=round(st.mean(r["label"] == r["oracle"] for r in rows), 3),
        target="median latency -15% with nDCG@10 loss <= 0.02 vs the best fixed baseline chosen on validation",
    )
    folder = RESULTS / split
    with (folder / "per_query.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader(); writer.writerows(table)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{split}: {len(rows)} queries, top-{CANDIDATES} candidates reranked, duplicate-aware gold")
    print(f"{'System':32}{'R@10':>7}{'MRR':>7}{'nDCG':>7}{'strict':>8}{'med ms':>8}{'p95 ms':>8}")
    for t in table:
        cells = [f"{t[k]:7.3f}" if t.get(k) is not None else f"{'':7}" for k in ("recall", "mrr", "ndcg")]
        strict = f"{t['strict_ndcg']:8.3f}" if t["strict_ndcg"] is not None else f"{'':8}"
        print(f"{t['system']:32}{''.join(cells)}{strict}{t['median_ms']:8}{t['p95_ms']:8}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    commands = {"index": index, "run": run, "summarize": summarize}
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command not in commands:
        sys.exit("Usage: python -m evals.retrieval_benchmark index | run <split> | summarize <split>")
    commands[command](*sys.argv[2:3]) if command != "index" else index()
