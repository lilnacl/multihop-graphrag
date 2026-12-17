"""Interactive offline retrieval. Only query text is passed to the rankers."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from assets import DATA, load
from context import FILTERED, passage, render, select, tokens
from dense import Encoder
from evaluate import METHODS, metrics, normalized, prune
from focus import Focus
from graph import norm, phrases
from learn import COLUMNS, THRESHOLD
from prepare import best_sentences

EXAMPLES = {"comparison": 69, "temporal": 29, "inference": 154, "null": 125, "miss": 19}


class Demo:
    def __init__(self):
        self.index = joblib.load(DATA / "index.bin")
        self.models = [joblib.load(DATA / f"fold{j}.bin") for j in range(5)]
        self.focus = Focus(self.index)
        for j, model in enumerate(self.models):
            model["Transfer"] = joblib.load(DATA / f"transfer{j}.bin")
            model["Focus"] = joblib.load(DATA / f"focus{j}.bin")
        self.encoder = None
        self.qs = load("MultiHopRAG.json")
        self.lookup = {row["query"]: i for i, row in enumerate(self.qs)}
        self.folds = np.load(DATA / "pred.npz")["fold"]
        self.urls = {d["url"]: i for i, d in enumerate(self.index.docs)}

    def find(self, text, fold, method, k):
        ranker, mode, gate, dense = METHODS[method]
        model = self.models[fold]
        index = self.index
        X, g, s, ss, chunk = index.search(text, None)
        p = float(model["gate"].predict([text], g[None, :])[0]) if gate else None
        stopped = gate and p >= THRESHOLD
        enc = 0
        docs = []
        if not stopped:
            if dense:
                if self.encoder is None:
                    self.encoder = Encoder()
                vector, enc = self.encoder.query(text)
                X, _, s, ss, chunk = index.search(text, vector)
            if ranker in {"Focus", "Transfer"}:
                score = (
                    model["Focus"]
                    .decision_function(self.focus.features(index, text, X))
                    .astype("float32")
                )
                if ranker == "Transfer":
                    score = model[ranker].predict(
                        [text], vector[None, :], score[None, :]
                    )[0]
            elif ranker in COLUMNS:
                score = model[ranker].decision_function(X[:, COLUMNS[ranker]])
            else:
                score = s[ranker]
            ids = prune(method, np.argsort(-score, kind="stable")[:k].tolist(), score)
            best = best_sentences(index, ss)
            chosen = select(index, ids, ss, best) if mode in FILTERED else None
            for i in ids:
                d = index.docs[i]
                docs.append(
                    {
                        "id": i,
                        "title": d["title"],
                        "source": d["source"],
                        "date": d["published_at"][:10],
                        "url": d["url"],
                        "score": round(float(score[i]), 4),
                        "line": passage(index, i, mode, best, chunk, chosen, score[i]),
                    }
                )
        prompt = render(text, [d["line"] for d in docs])
        return {
            "text": text,
            "fold": fold,
            "method": method,
            "stop": bool(stopped),
            "p_null": p,
            "encoder": enc,
            "tokens": tokens(prompt),
            "prompt": prompt,
            "docs": docs,
            "links": self.connections(text, [d["id"] for d in docs]),
        }

    def connections(self, text, ids):
        graph = self.index.walk.graph
        words = phrases(text)
        rows = []
        for key in sorted({v for d in ids for v in graph[d]}):
            node = graph.nodes[key]
            if node["kind"] not in ["Entity", "Publisher", "Date"]:
                continue
            sources = [d for d in ids if key in graph[d]]
            degree = graph.in_degree(key)
            weight = (
                3 * (len(sources) > 1)
                + int(norm(node["label"]) in words) * 2
                + 1 / degree
            )
            rows.append(
                {
                    "label": node["label"],
                    "rel": graph[sources[0]][key]["rel"],
                    "ids": sources,
                    "weight": weight,
                }
            )
        rows.sort(key=lambda x: -x["weight"])
        return [
            r
            for rel, n in [("PUBLISHED_BY", 3), ("MENTIONS", 6), ("PUBLISHED_ON", 3)]
            for r in [x for x in rows if x["rel"] == rel][:n]
        ]

    def run(self, text, method="Transfer compact", k=5):
        i = self.lookup.get(text)
        fold = int(self.folds[i]) if i is not None else 0
        result = self.find(text, fold, method, k)
        if i is not None:
            row = self.qs[i]
            gold = {self.urls[e["url"]] for e in row["evidence_list"]}
            ids = [d["id"] for d in result["docs"]]
            lines = {d["id"]: normalized(d["line"]) for d in result["docs"]}
            covered = sum(
                normalized(e["fact"]) in lines.get(self.urls[e["url"]], "")
                for e in row["evidence_list"]
            )
            result.update(
                covered=covered,
                total=len(row["evidence_list"]),
                id=i,
                gold=sorted(gold),
                reference=row["answer"],
                recall=metrics(ids, gold)[0] if gold else None,
            )
        return result


def serve(demo, port):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, mime="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.reply(Path("demo.html").read_bytes(), "text/html")
            elif self.path == "/examples":
                self.reply(
                    json.dumps(
                        {
                            "examples": {
                                t: demo.qs[i]["query"] for t, i in EXAMPLES.items()
                            },
                            "methods": list(METHODS),
                        }
                    ).encode()
                )
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/search":
                return self.send_error(404)
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length < 16000:
                return self.send_error(400)
            try:
                req = json.loads(self.rfile.read(length))
                text = req["text"].strip()
                if (
                    not text
                    or len(text) > 3000
                    or req["method"] not in METHODS
                    or req["k"] not in [1, 2, 3, 5, 10]
                ):
                    raise ValueError()
                self.reply(
                    json.dumps(demo.run(text, req["method"], int(req["k"]))).encode()
                )
            except (ValueError, KeyError, AttributeError, TypeError):
                self.send_error(400)

    print(f"http://127.0.0.1:{port}", flush=True)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--query")
    parser.add_argument("--id", type=int, choices=range(2556), metavar="0..2555")
    parser.add_argument("--method", choices=METHODS, default="Transfer compact")
    parser.add_argument("-k", type=int, choices=[1, 2, 3, 5, 10], default=5)
    args = parser.parse_args()
    demo = Demo()
    if args.serve:
        return serve(demo, args.port)
    ids = [args.id] if args.id is not None else list(EXAMPLES.values())[:4]
    texts = [args.query] if args.query else [demo.qs[i]["query"] for i in ids]
    for q in texts:
        r = demo.run(q, args.method, args.k)
        print(
            "\n",
            q,
            "\n",
            r["method"],
            "| fold",
            r["fold"],
            "| P(null)",
            r["p_null"],
            "| prompt",
            r["tokens"],
            "| encoder",
            r["encoder"],
        )
        if r["stop"]:
            print("Недостаточно данных. Контекст не отправлен.")
        for d in r["docs"]:
            print(d["line"])
        for link in r["links"]:
            if len(link["ids"]) > 1:
                print(link["ids"], link["rel"], link["label"])
        if "gold" in r:
            print(
                "Разметка после поиска",
                r["gold"],
                "Recall",
                r["recall"],
                "Факты",
                f"{r['covered']}/{r['total']}" if r["total"] else "—",
                "Эталон",
                r["reference"],
            )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
