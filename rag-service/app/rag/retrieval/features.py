"""Pre-retrieval query features for the retrieval-strategy router.

Query performance prediction (QPP) estimates how a query will fare before any retriever runs,
from collection statistics: inverse document frequency measures how specific the query terms
are, and the out-of-vocabulary rate measures how much of the query the collection knows.
Explicit legal-reference cues (sections, statutes, years) signal exact-lookup questions.
These features cost about a millisecond and never run a retrieval strategy, as the project
definition requires for routing.
"""
import math
import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from app.rag.ingestion.chunking import terms

QUESTION_WORDS = ("what", "how", "which", "can", "where", "is", "does", "should", "who", "when", "if", "under")
STOPWORDS = frozenset(
    "a an and are as at be but by can could did do does during for from had has have how i if in into is it its "
    "me my of on or our should the their them then there these they this to under was we what when where which who "
    "whose why will with would you your sri lanka lankan".split())
SECTION = re.compile(r"\b(?:sections?|s\.)\s*\d+", re.I)
STATUTE = re.compile(r"\b(?:statutes?|act|ordinance|code|regulations?|law no)\b", re.I)
YEAR = re.compile(r"\b(?:1[6-9]|20)\d{2}\b")
CASE = re.compile(r"\b[A-Z][a-z]+ v\.? [A-Z]")


class QueryFeatures(BaseEstimator, TransformerMixin):
    """Length, legal-reference cues, question word and IDF specificity of a question.

    ``document_frequency`` maps a term to the number of indexed passages containing it and
    ``documents`` is the passage count; both are frozen from the benchmark corpus.
    """

    def __init__(self, document_frequency=None, documents=0):
        self.document_frequency = document_frequency
        self.documents = documents

    def fit(self, X, y=None):
        return self

    def _idf(self, term):
        df = (self.document_frequency or {}).get(term, 0)
        return math.log(1 + (self.documents - df + 0.5) / (df + 0.5))  # BM25 IDF, as in the SQL ranker

    def transform(self, X):
        rows = []
        for question in X:
            tokens = terms(question)
            content = [t for t in tokens if t not in STOPWORDS] or tokens
            known = [t for t in content if (self.document_frequency or {}).get(t, 0) > 0]
            idf = [self._idf(t) for t in known] or [0.0]
            first = tokens[0] if tokens else ""
            rows.append([
                len(tokens), len(content), len(question),
                bool(SECTION.search(question)), bool(STATUTE.search(question)),
                bool(YEAR.search(question)), bool(CASE.search(question)),
                sum(c.isdigit() for c in question),
                float(np.mean(idf)), max(idf), min(idf),
                1 - len(known) / max(1, len(content)),
                *[first == w for w in QUESTION_WORDS],
            ])
        return np.asarray(rows, dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(["tokens", "content_tokens", "characters", "section_ref", "statute_ref", "year",
                         "case_name", "digits", "mean_idf", "max_idf", "min_idf", "oov_rate",
                         *[f"starts_{w}" for w in QUESTION_WORDS]])


class QueryEmbedding(BaseEstimator, TransformerMixin):
    """The question's MiniLM sentence embedding: the same vector dense retrieval uses."""

    _cache = {}

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        from app.rag.embeddings import encoder
        missing = [q for q in dict.fromkeys(X) if q not in self._cache]
        if len(self._cache) + len(missing) > 5000:  # bound memory in the long-running API
            self._cache.clear()
        if missing:
            self._cache.update(zip(missing, encoder.embed(missing)))
        return np.vstack([self._cache[q] for q in X])
