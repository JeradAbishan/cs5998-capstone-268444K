from functools import cache
from typing import get_args

import joblib

from app.core.config import MODEL_PATH
from app.schemas.models import Route


@cache
def router():
    model = joblib.load(MODEL_PATH)
    if set(model.classes_) != set(get_args(Route)):
        raise ValueError("The saved router classes do not match the retrieval strategies.")
    return model


def predict(question: str) -> Route:
    return str(router().predict([question])[0])


def probabilities(question: str) -> dict[Route, float]:
    model = router()
    return dict(zip(model.classes_, map(float, model.predict_proba([question])[0]), strict=True))
