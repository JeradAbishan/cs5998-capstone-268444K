from functools import cache
from typing import Literal, get_args

import joblib

from app.core.config import MODEL_PATH
from app.schemas.models import Route

ScoreKind = Literal["probability", "expected_ndcg"]


@cache
def router(path=MODEL_PATH):
    model = joblib.load(path)
    if set(model.classes_) != set(get_args(Route)):
        raise ValueError("The saved router classes do not match the retrieval strategies.")
    return model


def decide(question: str) -> tuple[Route, dict[Route, float], ScoreKind]:
    """The deployed router's choice with its per-strategy scores.

    Router v2 scores are expected nDCG@10 and the route trades them against latency; router v1
    scores are class probabilities and the route is the most probable class.
    """
    model = router()
    if hasattr(model, "expected_ndcg"):
        expected = model.expected_ndcg([question])
        return str(model.decide(expected)[0]), dict(zip(model.classes_, map(float, expected[0]))), "expected_ndcg"
    probabilities = dict(zip(model.classes_, map(float, model.predict_proba([question])[0])))
    return max(probabilities, key=probabilities.get), probabilities, "probability"


def predict(question: str) -> Route:
    return decide(question)[0]
