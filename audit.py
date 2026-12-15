"""Sensitivity check: hold out every labelled article of each test fold."""

import json

import joblib
import numpy as np
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from assets import DATA, OUT
from evaluate import metrics, save
from learn import COLUMNS


def split(rows, fold):
    held = {d for r in rows if r["fold"] == fold for d in r["gold"]}
    test = [r["id"] for r in rows if r["fold"] == fold and r["gold"]]
    train = [
        r["id"] for r in rows if r["fold"] != fold and not held.intersection(r["gold"])
    ]
    return train, test, held


def audit():
    rows = [
        json.loads(line) for line in (OUT / "rankings.jsonl").read_text().splitlines()
    ]
    X = np.load(DATA / "features.npz")["X"]
    y = np.zeros(X.shape[:2], dtype=bool)
    for r in rows:
        y[r["id"], r["gold"]] = True
    result = []
    predictions = []
    for j in range(5):
        train, test, held = split(rows, j)
        docs = sorted(set(range(y.shape[1])) - held)
        assert not y[train][:, sorted(held)].any()
        print(
            "fold",
            j,
            "train",
            len(train),
            "test",
            len(test),
            "held",
            len(held),
            flush=True,
        )
        models = joblib.load(DATA / f"fold{j}.bin")
        for name, cols in COLUMNS.items():
            clf = clone(models[name])
            clf.fit(
                X[np.ix_(train, docs, cols)].reshape(-1, len(cols)),
                y[np.ix_(train, docs)].ravel(),
            )
            scores = clf.decision_function(
                X[test][:, :, cols].reshape(-1, len(cols))
            ).reshape(len(test), -1)
            for i, ids in zip(
                test, np.argsort(-scores, axis=1, kind="stable")[:, :10], strict=True
            ):
                predictions.append(
                    {"id": i, "fold": j, "model": name, "docs": " ".join(map(str, ids))}
                )
                gold = set(rows[i]["gold"])
                result.append((name, j, len(train), len(held), *metrics(ids[:5], gold)))
    save("audit_ranks.csv", predictions)
    output = []
    for name in COLUMNS:
        for j in [0, 1, 2, 3, 4, "all"]:
            values = [a for a in result if a[0] == name and (j == "all" or j == a[1])]
            avg = np.mean([a[4:] for a in values], axis=0)
            output.append(
                dict(
                    method=name,
                    fold=j,
                    n=len(values),
                    train=values[0][2] if j != "all" else "",
                    held_docs=values[0][3] if j != "all" else "",
                    **dict(zip(["recall5", "hit5", "mrr5", "all5"], avg, strict=True)),
                )
            )
            if j == "all":
                print(name, avg)
    save("audit.csv", output)
    # Bootstrap the within-question contrast, preserving identical URL sets.
    keys = [str(rows[p["id"]]["gold"]) for p in predictions if p["model"] == "Full"]
    groups = np.unique(keys, return_inverse=True)[1]
    n = int(groups.max() + 1)
    draws = np.random.default_rng(42).integers(n, size=(3000, n))
    sizes = np.bincount(groups)[draws].sum(axis=1)
    scores = {
        name: np.array([a[4] for a in result if a[0] == name]) for name in COLUMNS
    }
    contrasts = []
    for baseline in ["Text", "Meta", "Lite"]:
        diff = scores["Full"] - scores[baseline]
        dist = np.bincount(groups, weights=diff)[draws].sum(axis=1) / sizes
        low, high = np.quantile(dist, [0.025, 0.975])
        contrasts.append(
            {
                "left": "Full",
                "right": baseline,
                "delta": diff.mean(),
                "low": low,
                "high": high,
            }
        )
    save("audit_bootstrap.csv", contrasts)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        audit()
