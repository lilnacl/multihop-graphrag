import csv
import unittest

from budget import RESULTS, choose


class BudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with RESULTS.open(encoding="utf-8") as file:
            cls.rows = list(csv.DictReader(file))

    def test_examples(self):
        for options, method, k in [
            ({}, "Transfer compact", "5"),
            ({"metric": "fact"}, "Full filtered 3", "2"),
            ({"no_bge": True}, "Lite stop", "5"),
        ]:
            result = choose(self.rows, 300, **options)
            self.assertEqual((result["method"], result["k"]), (method, k))
            self.assertLessEqual(float(result["prompt"]), 300)

    def test_no_result(self):
        self.assertIsNone(choose(self.rows, 50))

    def test_abstention(self):
        self.assertEqual(choose(self.rows, 600)["method"], "Transfer")
        self.assertEqual(
            choose(self.rows, 600, require_stop=True)["method"], "Transfer compact"
        )

    def test_ties_and_limit(self):
        rows = [
            {"recall": 1, "prompt": p, "encoder": e}
            for p, e in [(20, 0), (10, 4), (10, 0)]
        ]
        self.assertIs(choose(rows, 20), rows[2])
        self.assertIs(choose(rows, 10), rows[2])
