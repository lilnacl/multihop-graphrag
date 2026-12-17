"""Rebuild both strict rankers and the abstention classifier on purged folds."""

import json

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from assets import DATA, OUT, load
from audit import split
from context import passage, render, tokens
from evaluate import metrics, save
from focus import Focus
from gate import Gate
from topics import Topics

THRESHOLD = 0.8


def train():
    index = joblib.load(DATA / "index.bin")
    qs = load("MultiHopRAG.json")
    rows = [
        json.loads(line) for line in (OUT / "rankings.jsonl").read_text().splitlines()
    ]
    text = np.array([q["query"] for q in qs])
    data = np.load(DATA / "features.npz")
    X, g = data["X"], data["gate"]
    y = np.zeros(X.shape[:2], dtype=bool)
    for r in rows:
        y[r["id"], r["gold"]] = True
    focus = Focus(index)
    topics = Topics(index).prepare(index)
    full = np.empty((*y.shape, 151), dtype="float32")
    for i, q in enumerate(text):
        full[i] = np.column_stack(
            [focus.features(index, q, X[i]), topics.extra(index, q, X[i])]
        )
        if i % 500 == 0:
            print("features", i, flush=True)
    keep = full[:, :, 67] >= 1 / 65
    sampled = keep | (np.random.default_rng(42).random(y.shape) < 0.055)
    pred = np.zeros((3, *y.shape), np.float32)
    prob = np.zeros(len(qs))
    for j in range(5):
        train_ids, _, held = split(rows, j)
        test = [r["id"] for r in rows if r["fold"] == j]
        assert not y[train_ids][:, list(held)].any()
        gate = Gate().fit(text[train_ids], g[train_ids], ~y[train_ids].any(1))
        prob[test] = gate.predict(text[test], g[test])
        models = [
            clone(joblib.load(DATA / f"focus{j}.bin")),
            HistGradientBoostingClassifier(
                max_iter=125,
                max_leaf_nodes=15,
                min_samples_leaf=30,
                l2_regularization=4,
                early_stopping=False,
                random_state=42,
            ),
        ]
        for k, (model, candidates, width) in enumerate(
            zip(models, [sampled, keep], [68, 151], strict=True)
        ):
            mask = np.zeros_like(y)
            mask[train_ids] = candidates[train_ids]
            mask[:, list(held)] = False
            model.fit(full[mask][:, :width], y[mask])
            pred[k, test] = model.decision_function(
                full[test, :, :width].reshape(-1, width)
            ).reshape(len(test), -1)
        for i in test:
            pred[2, i] = topics.rerank(pred[0, i], pred[1, i], X[i])
        joblib.dump((gate, *models), DATA / f"strict{j}.bin")
        print("fold", j, flush=True)
    valid = y.any(1)
    np.testing.assert_allclose(
        pred[0, valid], np.load(DATA / "focus_strict.npy")[valid]
    )
    np.savez(DATA / "strict_scores.npz", pred=pred, prob=prob)


def evaluate():
    from functools import lru_cache

    index = joblib.load(DATA / "index.bin")
    qs = load("MultiHopRAG.json")
    rows = [
        json.loads(line) for line in (OUT / "rankings.jsonl").read_text().splitlines()
    ]
    best = np.load(DATA / "features.npz")["best"]
    enc = np.load(DATA / "queries.npz")["tokens"]
    archive = np.load(DATA / "strict_scores.npz")
    prob = archive["prob"]
    top = np.argsort(-archive["pred"], axis=2, kind="stable")[:, :, :5]
    models = ["Focus", "Extended", "Topics"]
    traces = []

    @lru_cache(maxsize=256)
    def line(i, d):
        return passage(index, d, "compact", best[i], None, None, None)

    for i, r in enumerate(rows):
        item = {
            "id": i,
            "fold": r["fold"],
            "p_null": float(prob[i]),
            "encoder": int(enc[i]),
        }
        for name, ids in zip(models, top[:, i], strict=True):
            item[name] = " ".join(map(str, ids))
            item[name + "_tokens"] = tokens(
                render(qs[i]["query"], [line(i, d) for d in ids])
            )
        traces.append(item)
    save("strict_ranks.csv", traces)
    stats = []
    for gate in [False, True]:
        stop = (prob >= THRESHOLD) & gate
        for group in ["all", "comparison_query", "inference_query", "temporal_query"]:
            selected = [
                i
                for i, q in enumerate(qs)
                if (group == "all" or q["question_type"] == group)
                and (gate or rows[i]["gold"])
            ]
            for j, name in enumerate(models):
                values = [
                    metrics([] if stop[i] else top[j, i], set(rows[i]["gold"]))
                    for i in selected
                    if rows[i]["gold"]
                ]
                recall, hit, mrr, complete = np.mean(values, axis=0)
                stats.append(
                    {
                        "method": name,
                        "gate": gate,
                        "group": group,
                        "n": len(selected),
                        "positive": len(values),
                        "recall5": recall,
                        "hit5": hit,
                        "mrr5": mrr,
                        "all5": complete,
                        "prompt": np.mean(
                            [
                                0 if stop[i] else traces[i][name + "_tokens"]
                                for i in selected
                            ]
                        ),
                        "encoder": np.mean(
                            [0 if stop[i] else enc[i] for i in selected]
                        ),
                        "tp": sum(
                            bool(stop[i]) and not rows[i]["gold"] for i in selected
                        ),
                        "fp": sum(
                            bool(stop[i]) and bool(rows[i]["gold"]) for i in selected
                        ),
                    }
                )
    save("strict.csv", stats)


def search(text, fold, gate_enabled=True):
    from dense import Encoder
    from prepare import best_sentences

    index = joblib.load(DATA / "index.bin")
    gate, baseline, extended = joblib.load(DATA / f"strict{fold}.bin")
    _, features, _, _, _ = index.search(text, None)
    probability = float(gate.predict([text], features[None, :])[0])
    if gate_enabled and probability >= THRESHOLD:
        return {
            "ids": [],
            "prompt": "",
            "tokens": 0,
            "encoder": 0,
            "p_null": probability,
        }
    vector, count = Encoder().query(text)
    x, _, _, ss, _ = index.search(text, vector)
    topics = Topics(index).prepare(index)
    base = Focus(index).features(index, text, x)
    full = np.column_stack([base, topics.extra(index, text, x)])
    scores = topics.rerank(
        baseline.decision_function(base).astype("float32"),
        extended.decision_function(full).astype("float32"),
        x,
    )
    ids = np.argsort(-scores.astype("float32"), kind="stable")[:5].tolist()
    best = best_sentences(index, ss)
    prompt = render(
        text, [passage(index, d, "compact", best, None, None, None) for d in ids]
    )
    return {
        "ids": ids,
        "prompt": prompt,
        "tokens": tokens(prompt),
        "encoder": count,
        "p_null": probability,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate-only", action="store_true")
    mode.add_argument("--id", type=int, choices=range(2556), metavar="N")
    mode.add_argument("--query")
    parser.add_argument("--no-stop", action="store_true")
    args = parser.parse_args()
    if args.id is not None or args.query is not None:
        questions = load("MultiHopRAG.json")
        text = questions[args.id]["query"] if args.id is not None else args.query
        ids = {q["query"]: i for i, q in enumerate(questions)}
        fold = int(np.load(DATA / "pred.npz")["fold"][ids[text]]) if text in ids else 0
        print(
            json.dumps(
                search(text, fold, not args.no_stop), ensure_ascii=False, indent=2
            )
        )
    else:
        if not args.evaluate_only:
            train()
        evaluate()


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
