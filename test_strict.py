import csv
import json
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from assets import DATA, OUT, load
from evaluate import metrics
from strict import THRESHOLD, search


class StrictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (OUT / "strict_ranks.csv").open() as fp:
            cls.rows = list(csv.DictReader(fp))

    def test_strict_replay(self):
        rows = [
            json.loads(line)
            for line in (OUT / "rankings.jsonl").read_text().splitlines()
        ]
        with (OUT / "strict.csv").open() as fp:
            results = {
                (r["method"], r["gate"]): r
                for r in csv.DictReader(fp)
                if r["group"] == "all"
            }
        for gate in [False, True]:
            for method in ["Focus", "Extended", "Topics"]:
                target = results[method, str(gate)]
                quality = []
                cost = []
                for r, t in zip(rows, self.rows, strict=True):
                    self.assertEqual(
                        (r["id"], r["fold"]), (int(t["id"]), int(t["fold"]))
                    )
                    if not gate and not r["gold"]:
                        continue
                    stop = gate and float(t["p_null"]) >= THRESHOLD
                    top = list(map(int, t[method].split()))
                    self.assertEqual(len(set(top)), 5)
                    self.assertTrue(all(0 <= d < 609 for d in top))
                    if r["gold"]:
                        quality.append(metrics([] if stop else top, set(r["gold"])))
                    cost.append(
                        (0, 0)
                        if stop
                        else (int(t[method + "_tokens"]), int(t["encoder"]))
                    )
                np.testing.assert_allclose(
                    np.mean(quality, axis=0),
                    [float(target[k]) for k in ["recall5", "hit5", "mrr5", "all5"]],
                )
                np.testing.assert_allclose(
                    np.mean(cost, axis=0),
                    [float(target[k]) for k in ["prompt", "encoder"]],
                )
            base, new = results["Focus", str(gate)], results["Topics", str(gate)]
            self.assertGreater(float(new["recall5"]), float(base["recall5"]))
            for k in ["prompt", "encoder"]:
                self.assertLessEqual(float(new[k]), float(base[k]))

    @unittest.skipUnless((DATA / "strict4.bin").exists(), "Run make strict")
    def test_live(self):
        qs = load("MultiHopRAG.json")
        with threadpool_limits(limits=2):
            for i in [29, 69, 154, 125]:
                r = self.rows[i]
                result = search(qs[i]["query"], int(r["fold"]))
                stop = float(r["p_null"]) >= THRESHOLD
                self.assertEqual(
                    result["ids"], [] if stop else list(map(int, r["Topics"].split()))
                )
                self.assertEqual(
                    result["tokens"], 0 if stop else int(r["Topics_tokens"])
                )
                self.assertEqual(result["encoder"], 0 if stop else int(r["encoder"]))
