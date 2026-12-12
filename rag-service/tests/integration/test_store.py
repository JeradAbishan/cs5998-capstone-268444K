import os
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from fastapi.testclient import TestClient

from app.db.connection import connect, initialize
from app.main import app
from app.rag.embeddings import encoder
from app.rag.generation import gemini
from app.rag.vectorstore.postgres import Store
from app.schemas.models import Document
from app.services import questions


@unittest.skipUnless(os.getenv("TEST_DATABASE_URL"), "requires a disposable pgvector database")
class RetrievalTests(unittest.TestCase):
    def test_index_search_replace_and_ask(self):
        store = Store(os.environ["TEST_DATABASE_URL"])
        initialize(store.dsn)
        source = "test-" + uuid4().hex
        document = Document(title="Fictional archive", sections=[
            {"heading": "Access", "text": "The fictional archive opens on Tuesday."},
            {"heading": "Storage", "text": "Boxes are kept indoors."},
        ])
        def encode(texts):
            vectors = np.zeros((len(texts), 384))
            for i, text in enumerate(texts):
                vectors[i, 0 if "Tuesday" in text else 1] = 1
            return vectors

        def rank(question, rows):
            return [dict(row, score=0.99) for row in rows]

        def draft(payload):
            import json
            key = json.loads(payload["payload"])["passages"][0]["id"]
            return gemini.Draft(claims=[gemini.Claim(text="The archive opens on Tuesday.", evidence_ids=[key])])

        try:
            with patch.dict(os.environ, DATABASE_URL=store.dsn), patch.object(encoder, "embed", encode), \
                 patch.object(questions, "rerank", rank), patch.object(gemini, "answer_chain") as chain, \
                 TestClient(app) as client:
                chain.return_value.invoke.side_effect = draft
                path = f"/documents/{source}"
                self.assertEqual(client.put(path, json=document.model_dump()).json()["passages"], 2)
                catalog = client.get("/documents").json()
                self.assertIn(dict(source_id=source, title=document.title, sections=2, passages=2), catalog)
                for route in ("BM25", "Dense", "Hybrid", "Hierarchical"):
                    rows = store.search(route, "Tuesday", lambda: encode(["Tuesday"])[0])
                    self.assertEqual(rows[0]["section"], "Access")
                result = client.post("/ask", json={"question": "Does the archive open on Tuesday?"}).json()
                self.assertFalse(result["abstained"])
                self.assertEqual(result["score_kind"], "expected_ndcg")
                self.assertEqual(set(result["strategy_scores"]), {"BM25", "Dense", "Hybrid", "Hierarchical"})
                self.assertTrue(all(0 <= v <= 1 for v in result["strategy_scores"].values()))
                self.assertGreater(result["retrieved_count"], 0)
                self.assertGreaterEqual(result["retrieval_ms"], 0)
                self.assertIn(f"[{result['sources'][0]['id']}]", result["answer"])
                document.sections.pop(0)
                self.assertEqual(client.put(path, json=document.model_dump()).json()["passages"], 1)
                self.assertFalse(store.search("BM25", "Tuesday", None))
        finally:
            with connect(store.dsn) as db:
                db.execute("DELETE FROM legal_sections WHERE source_id = %s", (source,))
