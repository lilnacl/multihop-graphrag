"""Small deterministic tests plus integration checks when local models exist."""

import csv
import json
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from assets import DATA, OUT, load
from context import render, tokens
from evaluate import METHODS, metrics, pareto, prune
from graph import Walk, build
from learn import folds
from retrieval import BM25, rrf


class UnitTests(unittest.TestCase):
    def test_metrics_and_duplicates(self):
        self.assertEqual(metrics([8, 2, 2], {2, 4}), (0.5, 1, 0.5, 0))
        self.assertEqual(metrics([4, 2], {2, 4}), (1, 1, 1, 1))
        self.assertEqual(metrics([], {2, 4}), (0, 0, 0, 0))
        with self.assertRaises(ValueError):
            metrics([1], set())

    def test_dominance_with_ties(self):
        points = [
            {"prompt": x, "recall": y}
            for x, y in [(10, 0.3), (12, 0.3), (10, 0.4), (12, 0.5)]
        ]
        self.assertEqual(pareto(points, "recall"), points[2:])

    def test_pruning(self):
        self.assertEqual(prune("Full auto", [0, 1, 2], [-1, -2, -3]), [0, 1])
        self.assertEqual(prune("Full auto", [0, 1], [-4, -5]), [0])
        self.assertEqual(prune("Full auto", [], []), [])
        self.assertEqual(render("Question", []), "")

    def test_lexical_and_rrf(self):
        bm = BM25(["green grass", "green apple", "red apple"])
        self.assertEqual(bm.score("red apple").argmax(), 2)
        self.assertFalse(bm.score("zxcvb").any())
        self.assertEqual(rrf(np.array([2, 3, 1]), np.array([1, 3, 2])).argmax(), 1)

    def test_two_hop_bridge(self):
        docs = [
            {
                "title": title,
                "source": "Test News",
                "body": "",
                "published_at": "2023-10-12",
                "author": None,
                "category": "sport",
                "url": str(i),
            }
            for i, title in enumerate(["Orion wins", "Orion returns", "Vega runs"])
        ]
        walk = Walk(build(docs), 3)
        score = walk.propagate(np.array([1.0, 0.0, 0.0]))
        self.assertGreater(score[1], score[2])
        self.assertTrue(np.allclose(np.diag(walk.bridge), 0))
        self.assertEqual(walk.match("October 12, 2023")["Date"].sum(), 3)

    def test_archived_scores_and_groups(self):
        traces = [
            json.loads(line)
            for line in (OUT / "rankings.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(traces), 2556)
        grouped = {}
        scores = []
        for r in traces:
            gold = tuple(r["gold"])
            if gold:
                self.assertEqual(grouped.setdefault(gold, r["fold"]), r["fold"])
                ids = [] if r["p_null"] >= 0.6 else r["Full"][:5]
                scores.append(metrics(ids, set(gold)))
        self.assertEqual(len(scores), 2255)
        with (OUT / "metrics.csv").open() as fp:
            row = next(
                r
                for r in csv.DictReader(fp)
                if r["method"] == "Full stop" and r["k"] == "5"
            )
        np.testing.assert_allclose(
            np.mean(scores, axis=0),
            [float(row[k]) for k in ["recall", "hit", "mrr", "all"]],
        )


@unittest.skipUnless(
    (DATA / "fold4.bin").exists(), "Run make reproduce to enable live queries"
)
class LiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from demo import Demo

        cls.demo = Demo()
        cls.rows = [
            json.loads(line)
            for line in (OUT / "rankings.jsonl").read_text().splitlines()
        ]

    def test_group_ids(self):
        np.testing.assert_array_equal(folds(load("MultiHopRAG.json")), self.demo.folds)

    def test_abstention(self):
        text = self.demo.qs[125]["query"]
        result = self.demo.run(text)
        self.assertTrue(result["stop"])
        self.assertEqual(
            (result["tokens"], result["encoder"], result["docs"]), (0, 0, [])
        )

    def test_live_and_batch_match(self):
        with threadpool_limits(limits=2):
            for i in [69, 29, 154, 19, 0, 1, 3]:
                for method, (ranker, _, gate, dense) in METHODS.items():
                    r = self.rows[i]
                    result = self.demo.run(self.demo.qs[i]["query"], method, 5)
                    limit = min(5, r["limits"].get(method, 5))
                    expected = [] if gate and r["p_null"] >= 0.6 else r[ranker][:limit]
                    self.assertEqual(
                        [d["id"] for d in result["docs"]], expected, (method, i)
                    )
                    self.assertEqual(result["tokens"], tokens(result["prompt"]))
                    if not dense:
                        self.assertEqual(result["encoder"], 0)

    def test_unseen_text(self):
        r = self.demo.run("Which store offered a new headset?", "BM25", 2)
        self.assertEqual(len(r["docs"]), 2)
        self.assertNotIn("gold", r)


class AdditionalChecks(unittest.TestCase):
    def test_reference_evidence_scoring(self):
        from evidence import official

        self.assertEqual(
            official(["A b", "A b", "C"], ["Ab", "C"]), (1, 1, 1, (1 + 1 / 3) / 2)
        )
        self.assertEqual(official(["a b"], ["Ab"]), (0, 0, 0, 0))
        self.assertEqual(official(["x"] * 4 + ["A\nb"], ["Ab"]), (0, 1, 0.2, 0.2))
        self.assertEqual(official(["x"] * 10 + ["Ab"], ["Ab"]), (0, 0, 0, 0))
        with self.assertRaises(ValueError):
            official([], [])

    def test_purged_training(self):
        from audit import split

        rows = [
            json.loads(line)
            for line in (OUT / "rankings.jsonl").read_text().splitlines()
        ]
        checked = []
        for j in range(5):
            train, test, held = split(rows, j)
            self.assertTrue(set(train).isdisjoint(test))
            self.assertTrue(all(not held.intersection(rows[i]["gold"]) for i in train))
            checked.extend(test)
        self.assertEqual(sorted(checked), [r["id"] for r in rows if r["gold"]])

    def test_adaptive_tradeoff(self):
        from context import quota

        self.assertEqual([quota(x) for x in [-2, -1.5, 0, 1]], [1, 2, 3, 3])
        with (OUT / "metrics.csv").open() as fp:
            results = {(r["method"], r["k"]): r for r in csv.DictReader(fp)}
        for k in ["5", "10"]:
            adaptive = results["Full adaptive", k]
            original = results["Full 3", k]
            self.assertEqual(adaptive["recall"], original["recall"])
            self.assertLess(float(adaptive["prompt"]), float(original["prompt"]))

    def test_focus_ablation(self):
        rows = [
            json.loads(line)
            for line in (OUT / "rankings.jsonl").read_text().splitlines()
        ]
        expected = {r["id"] for r in rows if r["gold"]}
        groups = {}
        with (OUT / "focus_ranks.csv").open() as fp:
            for r in csv.DictReader(fp):
                key = r["strict"], r["model"]
                i = int(r["id"])
                ids = list(map(int, r["docs"].split()))
                self.assertEqual(len(set(ids)), 10)
                if key == ("False", "Focus"):
                    self.assertEqual(ids, rows[i]["Focus"])
                scores = groups.setdefault(key, {})
                self.assertNotIn(i, scores)
                scores[i] = metrics(ids[:5], set(rows[i]["gold"]))
        self.assertEqual(len(groups), 4)
        with (OUT / "focus.csv").open() as fp:
            for r in csv.DictReader(fp):
                scores = groups.pop((r["strict"], r["model"]))
                self.assertEqual(set(scores), expected)
                np.testing.assert_allclose(
                    np.mean(list(scores.values()), axis=0),
                    [float(r[k]) for k in ("recall5", "hit5", "mrr5", "all5")],
                )
        self.assertFalse(groups)

    def test_transfer_quality_and_budget(self):
        with (OUT / "metrics.csv").open() as fp:
            results = {r["method"]: r for r in csv.DictReader(fp) if r["k"] == "5"}
        baseline = results["Focus stop"]
        compact = results["Transfer compact"]
        self.assertGreaterEqual(float(compact["recall"]), 0.95)
        for key in ["prompt", "encoder"]:
            self.assertLessEqual(float(compact[key]), float(baseline[key]))
        for key in ["recall", "hit", "all", "mrr", "fact", "encoder", "tp", "fp"]:
            self.assertEqual(compact[key], results["Transfer stop"][key])
        with (OUT / "rankings.jsonl").open() as fp:
            rows = [json.loads(line) for line in fp]
        values = [
            metrics([] if r["p_null"] >= 0.6 else r["Transfer"][:5], set(r["gold"]))
            for r in rows
            if r["gold"]
        ]
        np.testing.assert_allclose(
            np.mean(values, axis=0),
            [float(compact[k]) for k in ("recall", "hit", "mrr", "all")],
        )
