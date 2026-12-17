"""Transfer relevance from training questions using a lexical and dense kernel."""

import joblib
import numpy as np
from scipy.linalg import solve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from assets import DATA, load
from audit import split
from evaluate import metrics, save


class Transfer:
    def fit(self, text, vectors, labels):
        self.tf = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=2)
        self.words = self.tf.fit_transform(text)
        self.vectors = normalize(vectors.astype(float))
        kernel = self.kernel(text, vectors)
        self.weights = solve(
            kernel + 0.12 * np.eye(len(text)), labels.astype(float), assume_a="pos"
        )
        return self

    def kernel(self, text, vectors):
        words = (self.tf.transform(text) @ self.words.T).toarray()
        dense = normalize(vectors.astype(float)) @ self.vectors.T
        return words + 0.7 * dense**3

    def predict(self, text, vectors, base):
        support = self.kernel(text, vectors) @ self.weights
        return (base + 12 * support).astype("float32")


def train():
    docs = load("corpus.json")
    qs = load("MultiHopRAG.json")
    urls = {d["url"]: i for i, d in enumerate(docs)}
    text = np.array([q["query"] for q in qs])
    vectors = np.load(DATA / "queries.npz")["vectors"]
    folds = np.load(DATA / "pred.npz")["fold"]
    labels = np.zeros((len(qs), len(docs)), bool)
    rows = []
    for i, q in enumerate(qs):
        gold = sorted({urls[e["url"]] for e in q["evidence_list"]})
        labels[i, gold] = True
        rows.append({"id": i, "fold": folds[i], "gold": gold})
    stats = []
    strict_ranks = []
    for strict in (False, True):
        base = np.load(DATA / ("focus_strict.npy" if strict else "focus.npy"))
        scores = np.zeros_like(base)
        for j in range(5):
            if strict:
                fit, test, held = split(rows, j)
                assert not labels[fit][:, list(held)].any()
            else:
                fit = np.flatnonzero(folds != j)
                test = np.flatnonzero(folds == j)
            fit = [i for i in fit if rows[i]["gold"]]
            assert set(text[fit]).isdisjoint(text[test])
            model = Transfer().fit(text[fit], vectors[fit], labels[fit])
            scores[test] = model.predict(text[test], vectors[test], base[test])
            if not strict:
                joblib.dump(model, DATA / f"transfer{j}.bin")
            positive = [i for i in test if rows[i]["gold"]]
            for name, matrix in [("Focus", base), ("Transfer", scores)]:
                ids = np.argsort(-matrix[positive], axis=1, kind="stable")[:, :10]
                values = []
                for i, top in zip(positive, ids, strict=True):
                    values.append(metrics(top[:5], set(rows[i]["gold"])))
                    if strict and name == "Transfer":
                        strict_ranks.append(
                            {"id": i, "fold": j, "docs": " ".join(map(str, top))}
                        )
                stats.append(
                    {
                        "strict": strict,
                        "model": name,
                        "fold": j,
                        "train": len(fit),
                        "n": len(positive),
                        "recall5": np.mean(values, axis=0)[0],
                    }
                )
        if not strict:
            np.save(DATA / "transfer.npy", scores)
        valid = labels.any(1)
        ids = np.argsort(-scores[valid], axis=1, kind="stable")[:, :5]
        print(
            strict,
            np.mean(
                np.take_along_axis(labels[valid], ids, axis=1).sum(1)
                / labels[valid].sum(1)
            ),
        )
    save("transfer.csv", stats)
    save("transfer_strict.csv", strict_ranks)


if __name__ == "__main__":
    # Keep the qualified class name stable in serialized fold models.
    from transfer import train as build_models

    with threadpool_limits(limits=3):
        build_models()
