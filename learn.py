"""Out-of-fold rerankers. Groups are identical evidence URL sets."""

import csv

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from assets import DATA, OUT, load
from gate import Gate

# Column order follows Index.search. Lite never uses the dense encoder.
COLUMNS = {
    "Text": list(range(18)),
    "Meta": list(range(27)),
    "Lite": [*range(15), *range(18, 26), *range(27, 32), 33],
    "Full": list(range(34)),
}
THRESHOLD = 0.60


def folds(qs):
    labels = [q["question_type"] for q in qs]
    keys = [
        tuple(sorted({e["url"] for e in q["evidence_list"]})) or ("empty", str(i))
        for i, q in enumerate(qs)
    ]
    groups = [str(k) for k in keys]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    f = np.zeros(len(qs), int)
    for j, (_, test) in enumerate(splitter.split(groups, labels, groups)):
        f[test] = j
    return f


def train():
    qs = load("MultiHopRAG.json")
    docid = {d["url"]: i for i, d in enumerate(load("corpus.json"))}
    data = np.load(DATA / "features.npz")
    X, g = data["X"], data["gate"]
    text = np.array([q["query"] for q in qs])
    y = np.zeros(X.shape[:2], dtype=bool)
    for i, q in enumerate(qs):
        for e in q["evidence_list"]:
            y[i, docid[e["url"]]] = True
    null = ~y.any(axis=1)
    f = folds(qs)
    with (OUT / "folds.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "fold", "type", "unique_docs"])
        writer.writerows(
            (i, f[i], q["question_type"], sum(y[i])) for i, q in enumerate(qs)
        )
    out = {name: np.zeros(y.shape, dtype=np.float32) for name in COLUMNS}
    prob = np.zeros(len(qs))
    for j in range(5):
        tr, te = f != j, f == j
        gate = Gate().fit(text[tr], g[tr], null[tr])
        prob[te] = gate.predict(text[te], g[te])
        bundle = {"gate": gate}
        print("fold", j, te.sum(), null[te].sum(), flush=True)
        for name, cols in COLUMNS.items():
            # Keep every article in both training and evaluation.
            mask = tr
            model = HistGradientBoostingClassifier(
                max_iter=95,
                learning_rate=0.075,
                max_leaf_nodes=15,
                min_samples_leaf=35,
                l2_regularization=4,
                random_state=42,
                early_stopping=False,
            )
            model.fit(X[mask].reshape(-1, X.shape[-1])[:, cols], y[mask].ravel())
            out[name][te] = model.decision_function(
                X[te].reshape(-1, X.shape[-1])[:, cols]
            ).reshape(-1, X.shape[1])
            bundle[name] = model
        joblib.dump(bundle, DATA / f"fold{j}.bin")
    np.savez(DATA / "pred.npz", **out, prob=prob, fold=f)
    print("gate", sum(null & (prob >= THRESHOLD)), sum(~null & (prob >= THRESHOLD)))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        train()
