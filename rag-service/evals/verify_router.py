"""Check that the saved routers reproduce their recorded predictions on all 1,000 questions.

    python -m evals.verify_router           # verify router v1 and router v2
    python -m evals.verify_router record    # write the router v2 snapshot (after evals.routing final)
"""
import csv
import sys

from app.core.config import ROUTER_V1_PATH, ROUTER_V2_PATH, SERVICE_ROOT
from app.rag.retrieval.router import router

DATA = SERVICE_ROOT.parent / "data"
SNAPSHOTS = {"v1": (ROUTER_V1_PATH, DATA / "predictions.csv"), "v2": (ROUTER_V2_PATH, DATA / "predictions_v2.csv")}


def recorded_predictions(version="v1"):
    with SNAPSHOTS[version][1].open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def verify(version="v1"):
    path, _ = SNAPSHOTS[version]
    rows = recorded_predictions(version)
    predictions = router(path).predict([row["question"] for row in rows])
    if list(map(str, predictions)) != [row["prediction"] for row in rows]:
        raise ValueError(f"Saved router {version} output differs from its recorded predictions.")
    return len(rows)


def record():
    """Snapshot router v2 decisions for the same 1,000 questions as the v1 snapshot."""
    rows = recorded_predictions("v1")
    predictions = router(ROUTER_V2_PATH).predict([row["question"] for row in rows])
    with SNAPSHOTS["v2"][1].open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["query_id", "split", "question", "prediction"], lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(dict(query_id=r["query_id"], split=r["split"], question=r["question"], prediction=str(p))
                         for r, p in zip(rows, predictions))
    return len(rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["record"]:
        print(f"Recorded {record()} router v2 predictions.")
    else:
        for version in SNAPSHOTS:
            print(f"Verified {verify(version)} recorded router {version} predictions.")
