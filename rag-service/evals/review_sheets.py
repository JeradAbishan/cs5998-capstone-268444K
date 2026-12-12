"""Write the manual review sheet for gold evidence on the validation and test splits.

The project definition commits to manually verifying all validation and test evidence labels.
Each row pairs a benchmark question with the source record treated as its gold evidence. The
reviewer fills ``verdict`` and, where useful, ``note``:

    Y  the gold answer contains what is needed to answer the question
    P  it answers part of the question, or only with an extra assumption
    N  it does not answer the question (wrong or missing evidence)

    python -m evals.review_sheets          # -> data/review/gold_evidence_review.csv (UTF-8 with BOM for Excel)
"""
import csv

from evals.retrieval_benchmark import DATA, queries, records


def main():
    source = dict(records())
    out = DATA / "review" / "gold_evidence_review.csv"
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite a sheet that may hold review verdicts.")
    with out.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["review_no", "split", "query_id", "question", "gold_source_id",
                         "gold_source_question", "gold_answer", "verdict", "note"])
        n = 0
        for split in ("validation", "test"):
            for q in queries(split):
                r = source[q["source_id"]]
                n += 1
                writer.writerow([n, split, q["query_id"], q["question"], q["source_id"],
                                 r["instruction"].strip(), (r["output"] or "").strip(), "", ""])
    print(f"Wrote {n} rows to {out}")


if __name__ == "__main__":
    main()
