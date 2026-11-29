import unittest

from fastapi.testclient import TestClient

from app.main import app
from evals.verify_router import recorded_predictions, verify


class ApiTests(unittest.TestCase):
    def test_saved_predictions_and_route_endpoint(self):
        rows = recorded_predictions()
        self.assertGreater(verify(), 0)
        with TestClient(app) as client:
            for route in {row["prediction"] for row in rows}:
                row = next(r for r in rows if r["prediction"] == route)
                self.assertEqual(client.post("/route", json={"question": row["question"]}).json(),
                                 {"route": route})
            self.assertEqual(client.post("/ask", json={"question": " "}).status_code, 422)
