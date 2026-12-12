import csv
import unittest

from evals.retrieval_benchmark import DATA, records


class BenchmarkIdTests(unittest.TestCase):
    def test_every_gold_source_id_is_in_the_benchmark_corpus(self):
        corpus = {source_id for source_id, _ in records()}
        self.assertEqual(len(corpus), 4798)
        for split in ("train", "validation", "test"):
            with (DATA / f"{split}.csv").open(encoding="utf-8") as stream:
                missing = [r["source_id"] for r in csv.DictReader(stream) if r["source_id"] not in corpus]
            self.assertFalse(missing, f"{split}: {len(missing)} gold IDs absent, e.g. {missing[:3]}")
