import unittest
from unittest.mock import Mock, patch

from app.rag.generation import gemini
from app.services.questions import ask


class QuestionTests(unittest.TestCase):
    def test_unknown_citation_is_rejected(self):
        passage = dict(id=1, title="Example", section="A", body="Example text")
        draft = gemini.Draft(claims=[gemini.Claim(text="Statement", evidence_ids=[2])])
        with patch.object(gemini, "answer_chain") as chain:
            chain.return_value.invoke.return_value = draft
            self.assertIsNone(gemini.generate("question", [passage]))

    def test_llm_failure_returns_cited_extracts(self):
        store = Mock()
        store.search.return_value = [dict(id=7, title="Act", section="Page 1", body="Relevant text")]
        with patch("app.services.questions.rerank", side_effect=lambda q, rows: [dict(r, score=0.9) for r in rows]), \
             patch("app.services.questions.generate", side_effect=RuntimeError("503 UNAVAILABLE")), \
             patch("app.services.questions.encoder.embed", return_value=[[0.0]]), \
             self.assertLogs("app.services.questions", level="ERROR") as logs:
            result = ask("Which rules apply?", store, 0.5)
        self.assertIn("extractive fallback", logs.output[0])
        self.assertTrue(result["fallback"])
        self.assertFalse(result["abstained"])
        self.assertIn("[7]", result["answer"])
        self.assertEqual([s["id"] for s in result["sources"]], [7])

    def test_retry_then_abstain(self):
        store = Mock()
        store.search.return_value = []
        result = ask("Which rules apply?", store, 0.5)
        self.assertTrue(result["abstained"])
        self.assertEqual(len(set(result["attempted"])), 2)
        self.assertEqual(store.search.call_count, 2)
