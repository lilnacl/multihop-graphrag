"""Reproduce the comparison, including null queries and compression diagnostics."""

import csv
import json
from collections import Counter
from functools import lru_cache

import joblib
import numpy as np

from assets import DATA, OUT, load
from context import passage, render, select, tokens
from evidence import official
from learn import THRESHOLD

# ranker, context, abstention, dense encoder
METHODS = {
    "Transfer": ("Transfer", "1", False, True),
    "Transfer stop": ("Transfer", "1", True, True),
    "Transfer compact": ("Transfer", "compact", True, True),
    "Focus": ("Focus", "1", False, True),
    "Focus stop": ("Focus", "1", True, True),
    "BGE chunk": ("BGE", "chunk", False, True),
    "BGE": ("BGE", "1", False, True),
    "BM25": ("BM25", "1", False, False),
    "RRF": ("RRF", "1", False, True),
    "Graph": ("Graph", "1", False, False),
    "Hybrid": ("Hybrid", "1", False, True),
    "Text": ("Text", "1", False, True),
    "Meta": ("Meta", "1", False, True),
    "Lite": ("Lite", "1", False, False),
    "Full": ("Full", "1", False, True),
    "Lite stop": ("Lite", "1", True, False),
    "Full stop": ("Full", "1", True, True),
    "Full adaptive": ("Full", "adaptive", True, True),
    "Full filtered": ("Full", "filtered", True, True),
    "Full filtered 3": ("Full", "filtered3", True, True),
    "Full 3": ("Full", "3", True, True),
    "Full chunk": ("Full", "chunk", True, True),
}
CUTS = {
    "Focus auto": -2.0,
    "Lite auto": -2.0,
    "Full auto": -2.0,
    "Full tight": -1.0,
    "Full wide": -3.0,
}
for key in CUTS:
    METHODS[key] = (key.split()[0], "1", True, not key.startswith("Lite"))


def prune(name, ids, score):
    if name not in CUTS or not ids:
        return ids
    return ids[: max(1, sum(score[d] >= CUTS[name] for d in ids))]


KS = [1, 2, 3, 5, 10]


def metrics(ids, gold):
    if not gold:
        raise ValueError("null queries have no retrieval denominator")
    hits = gold.intersection(ids)
    rr = next((1 / r for r, d in enumerate(ids, 1) if d in gold), 0.0)
    return len(hits) / len(gold), float(bool(hits)), rr, float(hits == gold)


def normalized(s):
    return " ".join(s.casefold().split())


def pareto(rows, metric):
    return [
        r
        for r in rows
        if not any(
            (o[metric] >= r[metric] and o["prompt"] <= r["prompt"])
            and (o[metric] > r[metric] or o["prompt"] < r["prompt"])
            for o in rows
        )
    ]


def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, lineterminator="\n", fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(matrix, mask):
    subset = matrix[mask]
    pos = subset[:, 0] >= 0
    tp = sum(~pos & (subset[:, 5] == 0))
    fp = sum(pos & (subset[:, 5] == 0))
    return dict(
        n=len(subset),
        positive=int(sum(pos)),
        **{
            name: float(subset[pos, j].mean()) if sum(pos) else None
            for j, name in enumerate(["recall", "hit", "mrr", "all", "fact"])
        },
        prompt=float(subset[:, 5].mean()),
        encoder=float(subset[:, 6].mean()),
        tp=int(tp),
        fp=int(fp),
        null_f1=float(2 * tp / max(1, tp + fp + sum(~pos)))
        if sum(pos) and sum(~pos)
        else None,
    )


def evaluate():
    index = joblib.load(DATA / "index.bin")
    qs = load("MultiHopRAG.json")
    urls = {d["url"]: i for i, d in enumerate(index.docs)}
    feat = np.load(DATA / "features.npz")
    pred = np.load(DATA / "pred.npz")
    best = feat["best"]
    chunk = np.load(DATA / "chunks.npy", mmap_mode="r")
    enc = np.load(DATA / "queries.npz")["tokens"]
    top = {}
    for s in dict.fromkeys(m[0] for m in METHODS.values()):
        if s in {"Focus", "Transfer"}:
            scores = np.load(DATA / f"{s.lower()}.npy")
        else:
            scores = pred[s] if s in pred else feat[s]
        top[s] = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    prob = pred["prob"]
    logits = {s: pred[s] for s in ["Full", "Lite"]}
    logits["Focus"] = np.load(DATA / "focus.npy")
    rows = {(m, k): np.zeros((len(qs), 7)) for m in METHODS for k in KS}
    traces = []
    evidence = {m: [] for m in METHODS}
    for i, x in enumerate(qs):
        if i % 500 == 0:
            print("evaluation", i, flush=True)
        facts = [(urls[e["url"]], normalized(e["fact"])) for e in x["evidence_list"]]
        gold = {d for d, _ in facts}

        raw_facts = [e["fact"] for e in x["evidence_list"]]
        chosen = select(index, top["Full"][i], index.sent.score(x["query"]), best[i])

        @lru_cache(None)
        def line(doc, mode, i=i, chosen=chosen):
            return passage(
                index, doc, mode, best[i], chunk[i], chosen, logits["Full"][i, doc]
            )

        @lru_cache(None)
        def cost(ids, mode, x=x, line=line):
            return tokens(render(x["query"], [line(d, mode) for d in ids]))

        for name, (ranker, mode, gate, dense) in METHODS.items():
            stop = bool(gate and prob[i] >= THRESHOLD)
            ids = [] if stop else top[ranker][i].tolist()
            if name in CUTS:
                ids = prune(name, ids, logits[ranker][i])
            if gold:
                evidence[name].append(official([line(d, mode) for d in ids], raw_facts))
            coverage = [
                sum(
                    doc == d and fact in normalized(line(d, mode))
                    for doc, fact in facts
                )
                for d in ids
            ]
            for k in KS:
                picked = ids[:k]
                quality = (
                    (*metrics(picked, gold), sum(coverage[:k]) / len(facts))
                    if gold
                    else (-1,) * 5
                )
                rows[name, k][i] = [
                    *quality,
                    cost(tuple(picked), mode),
                    enc[i] if dense and not stop else 0,
                ]
        traces.append(
            dict(
                id=i,
                fold=int(pred["fold"][i]),
                p_null=round(float(prob[i]), 6),
                gold=sorted(gold),
                limits={
                    m: len(
                        prune(m, top[m.split()[0]][i].tolist(), logits[m.split()[0]][i])
                    )
                    for m in CUTS
                },
                **{s: t[i].tolist() for s, t in top.items()},
            )
        )
    with (OUT / "rankings.jsonl").open("w") as stream:
        for t in traces:
            print(json.dumps(t, separators=(",", ":")), file=stream)
    types = np.array([x["question_type"] for x in qs])
    summary = [
        dict(method=m, k=k, **summarize(a, np.ones(len(qs), bool)))
        for (m, k), a in rows.items()
    ]
    save("metrics.csv", summary)
    save(
        "evidence.csv",
        [
            dict(
                method=m,
                n=len(v),
                **dict(
                    zip(
                        ["hits4", "hits10", "mrr10", "map10"],
                        np.mean(v, axis=0),
                        strict=True,
                    )
                ),
            )
            for m, v in evidence.items()
        ],
    )
    save(
        "by_type.csv",
        [
            dict(method=m, k=k, type=t, **summarize(a, types == t))
            for (m, k), a in rows.items()
            if k == 5
            for t in sorted(set(types))
        ],
    )
    for key in ["recall", "fact"]:
        save(
            f"pareto_{key}.csv", sorted(pareto(summary, key), key=lambda r: r["prompt"])
        )
    # Clustered paired bootstrap by evidence set (same draws for each method).
    valid = types != "null_query"
    keys = [str(t["gold"]) for t in traces if t["gold"]]
    groups = np.unique(keys, return_inverse=True)[1]
    n = int(groups.max() + 1)
    draws = np.random.default_rng(42).integers(n, size=(3000, n))
    sizes = np.bincount(groups)[draws].sum(axis=1)
    contrasts = []
    for left, right in [
        ("Transfer compact", "Focus stop"),
        ("Focus", "Full"),
        ("Focus stop", "Full stop"),
        ("Hybrid", "RRF"),
        ("Full", "Meta"),
        ("Meta", "Text"),
        ("Full", "Text"),
        ("Full", "Lite"),
        ("Full stop", "BGE"),
        ("Lite stop", "BM25"),
    ]:
        diff = (rows[left, 5] - rows[right, 5])[valid, 0]
        dist = np.bincount(groups, weights=diff)[draws].sum(axis=1) / sizes
        lo, hi = np.quantile(dist, [0.025, 0.975])
        contrasts.append(
            {"left": left, "right": right, "delta": diff.mean(), "low": lo, "high": hi}
        )
    save("bootstrap.csv", contrasts)
    graph = index.walk.graph
    stats = {
        "nodes": len(graph),
        "edges": graph.size(),
        "kinds": Counter(v["kind"] for _, v in graph.nodes(data=True)),
        "relations": Counter(v["rel"] for _, _, v in graph.edges(data=True)),
        "windows": len(index.vectors),
        "encoder_tokens": index.encoder_tokens,
        "body_tokens": sum(tokens(d["body"]) for d in index.docs),
        "raw_facts": sum(len(x["evidence_list"]) for x in qs),
        "distinct": sum(len(t["gold"]) for t in traces),
        "groups": n,
    }
    (OUT / "index.json").write_text(json.dumps(stats, indent=2))
    for r in summary:
        if r["k"] == 5:
            print(
                r["method"],
                *(
                    round(r[k], 4)
                    for k in [
                        "recall",
                        "hit",
                        "mrr",
                        "all",
                        "fact",
                        "prompt",
                        "encoder",
                        "null_f1",
                    ]
                ),
            )


if __name__ == "__main__":
    evaluate()
