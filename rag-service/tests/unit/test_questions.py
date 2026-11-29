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

    def test_retry_then_abstain(self):
        store = Mock()
        store.search.return_value = []
        result = ask("Which rules apply?", store, 0.5)
        self.assertTrue(result["abstained"])
        self.assertEqual(len(set(result["attempted"])), 2)
        self.assertEqual(store.search.call_count, 2)
