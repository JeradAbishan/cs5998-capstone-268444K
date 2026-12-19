"""configs/final.json is the human-readable record of the frozen system; keep it honest."""
import json
import re
import unittest
from pathlib import Path

import joblib

from app.rag.embeddings import encoder
from app.rag.ingestion.chunking import passages
from app.rag.retrieval import reranker

SERVICE = Path(__file__).resolve().parents[2]
ROOT = SERVICE.parent
CONFIG = json.loads((ROOT / "configs" / "final.json").read_text(encoding="utf-8"))
SELECTED = json.loads((SERVICE / "evals" / "results" / "routing" / "selected.json").read_text(encoding="utf-8"))


class FinalConfigTests(unittest.TestCase):
    def test_models_match_the_pinned_code(self):
        self.assertEqual(CONFIG["corpus"]["embedding_model"], encoder.MODEL_NAME)
        self.assertEqual(CONFIG["corpus"]["embedding_revision"], encoder.MODEL_REVISION)
        self.assertEqual(CONFIG["retrieval"]["reranker_model"], reranker.MODEL_NAME)
        self.assertEqual(CONFIG["retrieval"]["reranker_revision"], reranker.MODEL_REVISION)

    def test_chunking_matches_the_code(self):
        chunks = list(passages(" ".join(f"w{i}" for i in range(300))))
        self.assertEqual(len(chunks[0].split()), CONFIG["corpus"]["passage_words"])
        self.assertEqual(chunks[1].split()[0], f"w{CONFIG['corpus']['passage_stride_words']}")

    def test_router_matches_the_saved_selection_and_model(self):
        router = CONFIG["router"]
        self.assertEqual(router["decision_lambda"], SELECTED["decision_lam"])
        self.assertEqual(router["latency_scale_ms"], SELECTED["latency_scale_ms"])
        self.assertEqual(router["fallback_strategy"], SELECTED["fallback"])
        saved = joblib.load(ROOT / router["file"])
        self.assertEqual(saved.lam, router["decision_lambda"])
        self.assertEqual(saved.scale, router["latency_scale_ms"])
        forest = saved.regressor.named_steps["model"]
        self.assertEqual(forest.min_samples_leaf, SELECTED["model"]["params"]["min_samples_leaf"])
        self.assertEqual(forest.random_state, router["seed"])
        self.assertEqual(forest.n_jobs, router["inference_threads"])

    def test_app_default_threshold_matches(self):
        main = (SERVICE / "app" / "main.py").read_text(encoding="utf-8")
        default = re.search(r'getenv\("EVIDENCE_THRESHOLD", "([0-9.]+)"\)', main).group(1)
        self.assertEqual(float(default), CONFIG["adaptive_loop"]["evidence_threshold"])


if __name__ == "__main__":
    unittest.main()
