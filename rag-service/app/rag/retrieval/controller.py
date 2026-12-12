"""Router v2: a classifier trained on measured routing labels, with a confidence gate.

The classifier's choice is used only when its probability reaches ``tau``; otherwise the
strongest fixed strategy (chosen on validation data) runs. Gating trades some latency saving
for protection against confident-looking mistakes on unfamiliar questions.
"""
import numpy as np
from sklearn.utils.class_weight import compute_sample_weight

ROUTES = ("BM25", "Dense", "Hybrid", "Hierarchical")


class Controller:
    """Wraps a scikit-learn pipeline so probabilities always come back in ``ROUTES`` order.

    Labels are encoded to 0..k-1 over the classes present in training, which XGBoost needs
    when a strategy never wins in the training data.
    """

    def __init__(self, pipeline, balanced_sample_weight=False):
        self.pipeline = pipeline
        self.balanced_sample_weight = balanced_sample_weight

    def fit(self, questions, labels):
        self.present_ = [r for r in ROUTES if r in set(labels)]
        encoded = np.array([self.present_.index(label) for label in labels])
        if len(self.present_) > 1:
            weights = {}
            if self.balanced_sample_weight:
                weights = {f"{self.pipeline.steps[-1][0]}__sample_weight": compute_sample_weight("balanced", encoded)}
            self.pipeline.fit(list(questions), encoded, **weights)
        return self

    def predict_proba(self, questions):
        out = np.zeros((len(questions), len(ROUTES)))
        columns = [ROUTES.index(r) for r in self.present_]
        out[:, columns] = self.pipeline.predict_proba(list(questions)) if len(columns) > 1 else 1.0
        return out


class UtilityRouter:
    """Cost-sensitive router: predicts each strategy's nDCG@10 and trades it against latency.

    ``regressor`` maps questions to an (n, 4) matrix of expected nDCG@10 in ``ROUTES`` order.
    The chosen strategy maximises expected nDCG - lam * typical_ms / scale, where typical_ms is
    each strategy's median training latency. Ties in expected relevance therefore resolve to the
    faster strategy without artificial labels, and lam sets the relevance-latency trade-off.
    """

    classes_ = np.array(ROUTES)

    def __init__(self, regressor, typical_ms, scale, lam, metadata=None):
        self.regressor = regressor
        self.typical_ms = typical_ms
        self.scale = scale
        self.lam = lam
        self.metadata = metadata or {}

    def expected_ndcg(self, questions):
        return np.clip(self.regressor.predict(list(questions)), 0.0, 1.0)

    def decide(self, expected, lam=None):
        lam = self.lam if lam is None else lam
        cost = np.array([self.typical_ms[r] for r in ROUTES]) / self.scale
        return [ROUTES[i] for i in np.argmax(expected - lam * cost, axis=1)]

    def predict(self, questions):
        return np.array(self.decide(self.expected_ndcg(questions)))

    def choose(self, question):
        return self.predict([question])[0], False


class GatedRouter:
    """The deployed router: ``predict_proba`` for transparency, ``choose`` for the gated decision."""

    classes_ = np.array(ROUTES)

    def __init__(self, controller, tau, fallback, metadata=None):
        self.controller = controller
        self.tau = tau
        self.fallback = fallback
        self.metadata = metadata or {}

    def predict_proba(self, questions):
        return self.controller.predict_proba(questions)

    def predict(self, questions):
        return np.array([self.choose(q)[0] for q in questions])

    def choose(self, question):
        """Return (route, gated): the classifier's route, or the fallback when it is unsure."""
        p = self.predict_proba([question])[0]
        best = int(np.argmax(p))
        return (ROUTES[best], False) if p[best] >= self.tau else (self.fallback, True)
