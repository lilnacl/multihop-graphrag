"""Build indexes, then compute label-independent features for cross-validation."""

import joblib
import numpy as np

from assets import DATA, load
from retrieval import Index


def prepare():
    index = Index()
    print(index.walk.graph, flush=True)
    joblib.dump(index, DATA / "index.bin")
    qs = load("MultiHopRAG.json")
    vectors = np.load(DATA / "queries.npz")["vectors"]
    matrices, gate, scores = [], [], []
    chunks = np.lib.format.open_memmap(
        DATA / "chunks.npy", "w+", dtype="float32", shape=(len(qs), len(index.vectors))
    )
    # Only the three best sentences per article are needed by compression.
    best = []
    for i, (row, v) in enumerate(zip(qs, vectors, strict=True)):
        X, g, s, ss, chunk = index.search(row["query"], v)
        matrices.append(X)
        gate.append(g)
        scores.append(s)
        chunks[i] = chunk
        best.append(best_sentences(index, ss))
        if i % 400 == 0:
            print("features", i, flush=True)
    np.savez(
        DATA / "features.npz",
        X=np.array(matrices),
        gate=gate,
        best=best,
        **{key: [s[key] for s in scores] for key in scores[0]},
    )


def best_sentences(index, ss):
    ids = np.full((index.n, 3), -1, dtype=np.int32)
    for i, (a, b) in enumerate(zip(index.offset, index.offset[1:])):
        order = np.argsort(-ss[a:b], kind="stable")[:3]
        ids[i, : len(order)] = order
    return ids


if __name__ == "__main__":
    prepare()
