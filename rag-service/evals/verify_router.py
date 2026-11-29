"""Compare the deployed router against the supplied prediction snapshot."""
import csv

from app.core.config import SERVICE_ROOT
from app.rag.retrieval.router import router


def recorded_predictions():
    snapshot = SERVICE_ROOT.parent / "data" / "predictions.csv"
    with snapshot.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def verify():
    rows = recorded_predictions()
    predictions = router().predict([row["question"] for row in rows])
    if predictions.tolist() != [row["prediction"] for row in rows]:
        raise ValueError("Saved router output differs from the recorded predictions.")
    return len(rows)


if __name__ == "__main__":
    print(f"Verified {verify()} recorded router predictions.")
