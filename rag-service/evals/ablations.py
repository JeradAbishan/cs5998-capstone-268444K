"""One-factor-at-a-time ablations for the final report, computed from saved ranking logs.

* Reranker: the same candidates scored in search order vs after cross-encoder reranking.
* Chunking: 100-word windows with 20-word overlap (main corpus) vs one passage per section
  (``BENCH_VARIANT=section`` corpus; every benchmark record is a single section).
* Routing overhead: router v2's per-question routing time with single-threaded inference, and
  the resulting end-to-end retrieval latency (decisions are identical to the frozen test run).

Router v2 rows use its recorded decisions (data/predictions_v2.csv), which depend on the
question only. The escalation ablation lives in ``evals.adaptive``.

    python -m evals.ablations        # -> evals/results/ablations/summary.json
"""
import csv
import json
from statistics import mean, median

import numpy as np

from evals import retrieval_benchmark as rb

OUT = rb.RESULTS / "ablations"


def router_v2_routes():
    with (rb.DATA / "predictions_v2.csv").open(encoding="utf-8") as stream:
        return {r["query_id"]: r["prediction"] for r in csv.DictReader(stream)}


def stats(rows, choose, suffix=""):
    ms = sorted(r[f"{choose(r)}{suffix}_ms"] for r in rows)
    return dict(ndcg=round(mean(r[f"{choose(r)}{suffix}_ndcg"] for r in rows), 4),
                recall=round(mean(r[f"{choose(r)}_recall"] for r in rows), 4) if not suffix else None,
                median_ms=round(median(ms), 1), p95_ms=round(ms[int(np.ceil(0.95 * len(ms))) - 1], 1))


def load_variant(variant, split):
    main = rb.RESULTS
    try:
        rb.RESULTS = main / f"variant_{variant}"
        return rb.load(split)
    finally:
        rb.RESULTS = main


def routing_overhead(split, v2):
    import joblib
    from app.core.config import ROUTER_V2_PATH
    from evals.routing import routing_ms, split_data
    rows, X = split_data(split)
    route_ms = routing_ms(joblib.load(ROUTER_V2_PATH), X)
    total = sorted(r[f"{v2[r['query_id']]}_ms"] + m for r, m in zip(rows, route_ms))
    hybrid = median(r["Hybrid_ms"] for r in rows)
    return dict(routing_ms_median=round(median(route_ms), 1), router_v2_median_ms=round(median(total), 1),
                router_v2_p95_ms=round(total[int(np.ceil(0.95 * len(total))) - 1], 1),
                hybrid_median_ms=round(hybrid, 1), latency_reduction_vs_hybrid=round(1 - median(total) / hybrid, 4))


def main():
    v2 = router_v2_routes()
    systems = {s: (lambda r, s=s: s) for s in rb.ROUTES} | {"Router v2": lambda r: v2[r["query_id"]]}
    summary = {}
    for split in ("validation", "test"):
        windows, sections = rb.load(split), load_variant("section", split)
        summary[split] = dict(
            reranker={name: dict(with_reranker=stats(windows, f), without_reranker=stats(windows, f, "_norerank"))
                      for name, f in systems.items()},
            chunking={name: dict(windows_100w=stats(windows, f), one_passage_per_section=stats(sections, f))
                      for name, f in systems.items()},
            routing_overhead=routing_overhead(split, v2))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for split, parts in summary.items():
        print(f"\n{split}{'':8}{'nDCG rerank/none':>20}{'ms rerank/none':>18}{'nDCG win/sect':>17}{'ms win/sect':>15}")
        for name in systems:
            a, b = parts["reranker"][name]["with_reranker"], parts["reranker"][name]["without_reranker"]
            c, d = parts["chunking"][name]["windows_100w"], parts["chunking"][name]["one_passage_per_section"]
            print(f"{name:14}{a['ndcg']:11.3f}/{b['ndcg']:.3f}{a['median_ms']:10.0f}/{b['median_ms']:<6.0f}"
                  f"{c['ndcg']:10.3f}/{d['ndcg']:.3f}{c['median_ms']:9.0f}/{d['median_ms']:.0f}")
        print("routing overhead:", parts["routing_overhead"])


if __name__ == "__main__":
    main()
