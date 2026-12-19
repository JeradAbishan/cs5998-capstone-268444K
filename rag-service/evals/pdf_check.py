"""Real-document sanity check: 15 questions over the two PDFs uploaded through the app.

The benchmark corpus is short Q&A records; this check asks whether the frozen system still behaves
sensibly on real, long legal documents (58 OCR'd/extracted pages, 328 passages in the app database).
There is no gold label here, so relevance is labelled on a pooled, blinded sheet:

    run    - for every question, run all four strategies (search 16 + rerank) against the app
             database, log rankings and latencies, and write the judgment sheet: the union of each
             strategy's top 5 passages, shuffled so the judge cannot tell which system found them.
    retime - re-measure latencies on an idle machine; rankings must match the log exactly.
    score  - score every strategy, router v2 and the full adaptive loop (threshold 0.87 with
             escalation) with the relevance labels (Y relevant, P partly, N not).

The sheet quotes the PDFs, so it is git-ignored. Claude labelled every passage on it as an LLM judge
(docs/labeling_guidelines.md); the labels, without the text, are in data/review/ai_labels/pdf.csv,
and evals/review.py checks them against the student's blinded sample. `score` also reports a proxy
that needs no labels: whether a top-5 passage comes from the page the question was drafted from.

    python -m evals.pdf_check run
    python -m evals.pdf_check retime
    python -m evals.pdf_check score
"""
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from statistics import mean, median

from evals.adaptive import replay
from evals.retrieval_benchmark import ROUTES, SEED

SERVICE = Path(__file__).resolve().parents[1]
DATA = SERVICE.parent / "data"
QUESTIONS = DATA / "pdf_check_questions.csv"
# The sheet quotes the uploaded PDFs (possibly copyrighted), so it stays local and git-ignored;
# the committed labels file carries only ids and verdicts.
SHEET = DATA / "review" / "private" / "pdf_check_judgments.csv"
LABELS = DATA / "review" / "ai_labels" / "pdf.csv"
RESULTS = SERVICE / "evals" / "results" / "pdf_check"
LOG = RESULTS / "rankings.jsonl"
CANDIDATES, POOL_DEPTH, K = 16, 5, 5
THRESHOLD = 0.87
GAIN = {"Y": 1.0, "P": 0.5, "N": 0.0}


def questions():
    with QUESTIONS.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run():
    from app.core.config import database_url
    from app.rag.embeddings import encoder
    from app.rag.retrieval.reranker import rerank
    from app.rag.retrieval.router import decide
    from app.rag.vectorstore.postgres import Store

    if SHEET.exists():
        sys.exit(f"{SHEET} exists; it may hold judgments. Move it away to re-run.")
    db = Store(database_url())
    encoder.embed(["warm-up"])
    rerank("warm-up", [dict(id=0, title="", section="", body="warm-up")])
    decide("warm-up")
    rng = random.Random(f"{SEED}:pdf_check")
    RESULTS.mkdir(parents=True, exist_ok=True)
    passages, entries = {}, []
    for q in questions():
        t = time.perf_counter(); vec = encoder.embed([q["question"]])[0]; embed_ms = 1000 * (time.perf_counter() - t)
        t = time.perf_counter(); routed, expected, _ = decide(q["question"]); route_ms = 1000 * (time.perf_counter() - t)
        entry = dict(query_id=q["query_id"], embed_ms=round(embed_ms, 2), routed=routed,
                     route_ms=round(route_ms, 2), expected_ndcg={k: round(v, 4) for k, v in expected.items()},
                     strategies={})
        order = ROUTES[:]
        rng.shuffle(order)  # vary execution order so database caching favours no strategy
        for s in order:
            t = time.perf_counter(); rows = db.search(s, q["question"], lambda: vec, limit=CANDIDATES); search_ms = 1000 * (time.perf_counter() - t)
            t = time.perf_counter(); ranked = rerank(q["question"], rows); rerank_ms = 1000 * (time.perf_counter() - t)
            for r in ranked:
                passages[r["id"]] = r
            # [id, id, score]: the passage is the unit of relevance here (adaptive.replay reads [pid, sid, score]).
            entry["strategies"][s] = dict(search_ms=round(search_ms, 2), rerank_ms=round(rerank_ms, 2),
                                          ranked=[[r["id"], r["id"], round(r["score"], 6)] for r in ranked])
        entries.append(entry)
        print(f"{q['query_id']}: routed {routed}", flush=True)
    with LOG.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(e) + "\n" for e in entries)

    rows, n = [], 0
    meta = {q["query_id"]: q for q in questions()}
    for e in entries:
        pool = sorted({pid for s in ROUTES for pid, _, _ in e["strategies"][s]["ranked"][:POOL_DEPTH]})
        rng.shuffle(pool)  # blind: no hint of which strategy or rank produced a passage
        for pid in pool:
            n += 1
            p = passages[pid]
            rows.append(dict(judge_no=n, query_id=e["query_id"], question=meta[e["query_id"]]["question"],
                             passage_id=pid, document=p["title"], page=p["section"],
                             passage_text=" ".join(p["body"].split()), relevant="", note=""))
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    with SHEET.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Logged {len(entries)} questions; judgment sheet has {len(rows)} passages: {SHEET}")


def retime():
    """Re-measure latencies on an idle machine without touching the judgment sheet.

    Rankings must come out identical to the logged ones (retrieval is deterministic); only the
    timing fields are replaced.
    """
    from app.core.config import database_url
    from app.rag.embeddings import encoder
    from app.rag.retrieval.reranker import rerank
    from app.rag.retrieval.router import decide
    from app.rag.vectorstore.postgres import Store

    db = Store(database_url())
    encoder.embed(["warm-up"])
    rerank("warm-up", [dict(id=0, title="", section="", body="warm-up")])
    decide("warm-up")
    meta = {q["query_id"]: q for q in questions()}
    entries = [json.loads(line) for line in LOG.open(encoding="utf-8")]
    # Routing is timed in its own pass, as in the benchmark (evals/routing.py) and as in the app,
    # where it is the first step of a request. Timed straight after an embedding call it ran at
    # 57-80 ms instead of 31-35 ms on the development laptop, probably because PyTorch's worker
    # threads were still busy.
    for e in entries:
        question = meta[e["query_id"]]["question"]
        t = time.perf_counter(); routed = decide(question)[0]; e["route_ms"] = round(1000 * (time.perf_counter() - t), 2)
        assert routed == e["routed"], e["query_id"]
    rng = random.Random(f"{SEED}:pdf_check:retime")
    for e in entries:
        question = meta[e["query_id"]]["question"]
        t = time.perf_counter(); vec = encoder.embed([question])[0]; e["embed_ms"] = round(1000 * (time.perf_counter() - t), 2)
        order = ROUTES[:]
        rng.shuffle(order)
        for s in order:
            t = time.perf_counter(); rows = db.search(s, question, lambda: vec, limit=CANDIDATES); search_ms = 1000 * (time.perf_counter() - t)
            t = time.perf_counter(); ranked = rerank(question, rows); rerank_ms = 1000 * (time.perf_counter() - t)
            logged = [pid for pid, _, _ in e["strategies"][s]["ranked"]]
            assert [r["id"] for r in ranked] == logged, (e["query_id"], s)
            e["strategies"][s].update(search_ms=round(search_ms, 2), rerank_ms=round(rerank_ms, 2))
    with LOG.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(e) + "\n" for e in entries)
    print(f"Re-timed {len(entries)} questions; rankings identical to the log.")


def ndcg(gains, ideal):
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:K]))
    best = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(ideal, reverse=True)[:K]))
    return dcg / best if best else 0.0


def page_of(section):
    return section.replace("Page", "").strip()


def score():
    from app.core.config import database_url
    import psycopg

    entries = [json.loads(line) for line in LOG.open(encoding="utf-8")]
    meta = {q["query_id"]: q for q in questions()}
    with psycopg.connect(database_url()) as db:
        where = dict(db.execute("SELECT p.id, s.title || '|' || s.section FROM legal_passages p "
                                "JOIN legal_sections s ON p.section_id = s.id").fetchall())
    judged = {}
    if LABELS.exists():
        with LABELS.open(encoding="utf-8-sig") as f:
            labels = list(csv.DictReader(f))
        if SHEET.exists():  # the labels must line up with the sheet they were made on
            with SHEET.open(encoding="utf-8-sig") as f:
                sheet = {r["judge_no"]: (r["query_id"], r["passage_id"]) for r in csv.DictReader(f)}
            if {r["judge_no"]: (r["query_id"], r["passage_id"]) for r in labels} != sheet:
                sys.exit(f"{LABELS} does not match the judgment sheet {SHEET}")
        for r in labels:
            v = r["verdict"].strip().upper()
            if v not in GAIN:
                sys.exit(f"judge_no {r['judge_no']}: use Y, P or N (got {r['verdict']!r})")
            judged[(r["query_id"], int(r["passage_id"]))] = GAIN[v]
    complete = all((e["query_id"], pid) in judged for e in entries for s in ROUTES
                   for pid, _, _ in e["strategies"][s]["ranked"][:POOL_DEPTH])

    def drafted_page_hit(e, pids):
        q = meta[e["query_id"]]
        pages = {f"{q['drafted_from_document']}|Page {p}" for p in q["drafted_from_pages"].split(";")}
        return float(any(where[pid] in pages for pid in pids[:K]))

    def metrics(e, pids):
        out = dict(page_hit=drafted_page_hit(e, pids))
        if complete:
            gains = [judged.get((e["query_id"], pid), 0.0) for pid in pids]
            ideal = [g for (qid, _), g in judged.items() if qid == e["query_id"]]
            out.update(p_at_5=mean(g > 0 for g in gains[:K]) if gains else 0.0,
                       top1_relevant=float(bool(gains) and gains[0] > 0), ndcg_at_5=ndcg(gains, ideal))
        return out

    def ms(e, s):
        x = e["strategies"][s]
        return (0 if s == "BM25" else e["embed_ms"]) + x["search_ms"] + x["rerank_ms"]

    systems = {s: [(metrics(e, [p for p, _, _ in e["strategies"][s]["ranked"]]), ms(e, s)) for e in entries]
               for s in ROUTES}
    systems["Router v2"] = [(metrics(e, [p for p, _, _ in e["strategies"][e["routed"]]["ranked"]]),
                             ms(e, e["routed"]) + e["route_ms"]) for e in entries]
    summary = {}
    for name, rows in systems.items():
        keys = rows[0][0].keys()
        summary[name] = {k: round(mean(m[k] for m, _ in rows), 3) for k in keys}
        summary[name]["median_ms"] = round(median(t for _, t in rows), 1)

    adaptive = []
    for e in entries:
        r = replay(e, e["routed"], THRESHOLD)
        gain = lambda pid: judged.get((e["query_id"], pid), 0)
        adaptive.append(dict(answered=r["answered"], escalated=r["escalated"],
                             supported=complete and any(gain(pid) > 0 for pid in r["evidence"]),
                             fully_supported=complete and any(gain(pid) == 1.0 for pid in r["evidence"]),
                             relevant_in_top5=complete and any(gain(pid) == 1.0 for pid in r["shown"][:K]),
                             ms=r["ms"] + e["route_ms"]))
    answered = [a for a in adaptive if a["answered"]]
    loop = dict(threshold=THRESHOLD, answer_rate=round(mean(a["answered"] for a in adaptive), 3),
                escalation_rate=round(mean(a["escalated"] for a in adaptive), 3),
                median_ms=round(median(a["ms"] for a in adaptive), 1))
    if complete and answered:
        loop["answered_with_relevant_evidence"] = round(mean(a["supported"] for a in answered), 3)  # Y or P
        loop["answered_with_fully_relevant_evidence"] = round(mean(a["fully_supported"] for a in answered), 3)  # Y
    if complete:
        loop["abstained_with_relevant_passage_in_top5"] = sum(a["relevant_in_top5"] for a in adaptive if not a["answered"])
    routes = {s: sum(e["routed"] == s for e in entries) for s in ROUTES}

    out = dict(questions=len(entries), judgments_complete=complete, judged_passages=len(judged),
               route_counts=routes, systems=summary, adaptive_loop=loop,
               note=("page_hit: a top-5 passage comes from the page the question was drafted from (proxy). "
                     "p_at_5 / top1_relevant / ndcg_at_5 use the pooled relevance labels (Y=1, P=0.5): "
                     "Claude as LLM judge, checked against the student's blinded sample (results/review)."))
    (RESULTS / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    {"run": run, "retime": retime, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "score"]()
