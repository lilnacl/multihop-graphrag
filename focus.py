"""Query-local term weights and cross-document support for multi-hop ranking."""

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from assets import DATA, load
from audit import split
from evaluate import metrics, save
from retrieval import rank, scale, terms


class Focus:
    def __init__(self, index):
        words = normalize(index.lex.mat.T.tocsr())
        dense = normalize(np.add.reduceat(index.vectors, index.starts[:-1], axis=0))
        self.links = [
            index.walk.bridge.copy(),
            (words @ words.T).toarray(),
            dense @ dense.T,
        ]
        for m in self.links:
            np.fill_diagonal(m, 0)
        self.sources = np.unique(
            [d["source"] for d in index.docs], return_inverse=True
        )[1]

    def features(self, index, q, X):
        local, dense, pub, date = X[:, [12, 15, 18, 19]].T
        seed = local + 0.32 * pub + 0.28 * date + 0.25 * scale(dense - dense.min())
        order = np.argsort(-seed, kind="stable")
        top = order[:20]
        ids = [
            index.lex.cv.vocabulary_[w]
            for w in terms(q)
            if w in index.lex.cv.vocabulary_
        ]
        hits = index.lex.mat[ids].toarray() if ids else np.zeros((1, index.n))
        present = hits > 0
        # Reweight terms shared by all top results, emphasizing minority aspects.
        residual = hits / (1 + present[:, top].sum(axis=1, keepdims=True)) ** 0.75
        weak = hits * (1 - 0.82 * present[:, order[:1]])
        features = []
        for signal in [
            residual.sum(axis=0),
            weak.sum(axis=0),
            hits.max(axis=0),
            present.sum(axis=0).astype(float),
        ]:
            features.extend([signal, scale(signal), 1 / rank(signal)])
        # Strongest local match over overlapping windows of content words.
        for size in (3, 6):
            w = min(size, len(hits))
            cs = np.vstack((np.zeros(index.n), hits.cumsum(axis=0)))
            windows = cs[w:] - cs[:-w]
            features.extend(
                [
                    windows.max(axis=0),
                    (
                        windows / np.maximum(windows.max(axis=1, keepdims=True), 0.001)
                    ).max(axis=0),
                ]
            )
        for signal in [local, dense, seed, residual.sum(axis=0)]:
            r = np.zeros(index.n)
            seen = np.zeros(self.sources.max() + 1)
            for i in np.argsort(-signal, kind="stable"):
                seen[self.sources[i]] += 1
                r[i] = seen[self.sources[i]]
            features.append(1 / r)
        for link in self.links:
            sim = link[:, top]
            features.extend(
                [
                    sim[:, 0],
                    sim[:, :3].max(axis=1),
                    sim[:, :5].sum(axis=1),
                    sim.sum(axis=1),
                ]
            )
        features.extend([seed, 1 / rank(seed)])
        return np.column_stack([X, *features]).astype("float32")


def run():
    qs = load("MultiHopRAG.json")
    urls = {d["url"]: i for i, d in enumerate(load("corpus.json"))}
    folds = np.load(DATA / "pred.npz")["fold"]
    rows = [
        {
            "id": i,
            "fold": folds[i],
            "gold": sorted({urls[e["url"]] for e in q["evidence_list"]}),
        }
        for i, q in enumerate(qs)
    ]
    summary = []
    traces = []
    index = joblib.load(DATA / "index.bin")
    focus = Focus(index)
    base = np.load(DATA / "features.npz")["X"]
    X = np.stack([focus.features(index, q["query"], base[i]) for i, q in enumerate(qs)])
    print(X.shape, flush=True)
    y = np.zeros(X.shape[:2], dtype=bool)
    for r in rows:
        y[r["id"], r["gold"]] = True
    rng = np.random.default_rng(42)
    # Choose candidates independently of labels.
    keep = (X[:, :, -1] >= 1 / 65) | (rng.random(y.shape) < 0.055)
    for strict in (False, True):
        for name, width in [("Focus", 68), ("Control", 34)]:
            out = np.zeros(y.shape, dtype="float32")
            for j in range(5):
                if strict:
                    train, test, held = split(rows, j)
                else:
                    test = [r["id"] for r in rows if r["fold"] == j]
                    train = [r["id"] for r in rows if r["fold"] != j]
                    held = set()
                mask = np.zeros(y.shape, dtype=bool)
                mask[train] = keep[train]
                mask[:, list(held)] = False
                model = HistGradientBoostingClassifier(
                    max_iter=135,
                    learning_rate=0.07,
                    max_leaf_nodes=19,
                    min_samples_leaf=35,
                    l2_regularization=4,
                    random_state=42,
                    early_stopping=False,
                )
                model.fit(X[mask][:, :width], y[mask])
                out[test] = model.decision_function(
                    X[test, :, :width].reshape(-1, width)
                ).reshape(len(test), -1)
                if not strict and name == "Focus":
                    joblib.dump(model, DATA / f"focus{j}.bin")
                print(strict, j, flush=True)
            if name == "Focus":
                np.save(DATA / ("focus_strict.npy" if strict else "focus.npy"), out)
            values = []
            for i, ids in enumerate(np.argsort(-out, axis=1, kind="stable")[:, :10]):
                if not rows[i]["gold"]:
                    continue
                values.append(metrics(ids[:5], set(rows[i]["gold"])))
                traces.append(
                    {
                        "strict": strict,
                        "model": name,
                        "id": i,
                        "docs": " ".join(map(str, ids)),
                    }
                )
            recall, hit, mrr, all_hits = np.mean(values, axis=0)
            summary.append(
                {
                    "strict": strict,
                    "model": name,
                    "recall5": recall,
                    "hit5": hit,
                    "mrr5": mrr,
                    "all5": all_hits,
                }
            )
            print(summary[-1], flush=True)
    save("focus.csv", summary)
    save("focus_ranks.csv", traces)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
