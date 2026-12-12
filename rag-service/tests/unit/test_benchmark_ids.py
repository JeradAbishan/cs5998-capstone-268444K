import csv
import math
import unittest

from evals.retrieval_benchmark import DATA, cluster_bootstrap, duplicate_groups, records, score


class BenchmarkIdTests(unittest.TestCase):
    def test_every_gold_source_id_is_in_the_benchmark_corpus(self):
        corpus = {source_id for source_id, _ in records()}
        self.assertEqual(len(corpus), 4798)
        for split in ("train", "validation", "test"):
            with (DATA / f"{split}.csv").open(encoding="utf-8") as stream:
                missing = [r["source_id"] for r in csv.DictReader(stream) if r["source_id"] not in corpus]
            self.assertFalse(missing, f"{split}: {len(missing)} gold IDs absent, e.g. {missing[:3]}")

    def test_duplicate_groups_contain_each_source_and_are_symmetric(self):
        groups = duplicate_groups()
        self.assertEqual(len(groups), 4798)
        for source_id, group in groups.items():
            self.assertIn(source_id, group)
            self.assertTrue(all(groups[other] == group for other in group))


class ScoringTests(unittest.TestCase):
    def test_first_relevant_copy_sets_the_rank(self):
        result = score(["a", "dup", "gold", "dup"], {"gold", "dup"})
        self.assertEqual(result, dict(recall=1.0, mrr=0.5, ndcg=1 / math.log2(3)))

    def test_hits_below_rank_ten_do_not_count(self):
        self.assertEqual(score([f"x{i}" for i in range(10)] + ["gold"], {"gold"}),
                         dict(recall=0.0, mrr=0.0, ndcg=0.0))

    def test_scenario_bootstrap_is_deterministic(self):
        rows = [dict(scenario_id=f"S{i // 4}", d=(i % 5) / 10) for i in range(40)]
        first = cluster_bootstrap(rows, lambda r: r["d"], draws=500)
        self.assertEqual(first, cluster_bootstrap(rows, lambda r: r["d"], draws=500))
        self.assertLessEqual(first[0], first[1])
