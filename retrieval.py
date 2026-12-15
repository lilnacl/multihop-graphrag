"""Sparse, dense and graph features. No access to question labels."""

import re
from functools import lru_cache

import networkx as nx
import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from assets import DATA, load
from graph import Walk, build

stem = lru_cache(120000)(PorterStemmer().stem)


def terms(text):
    return [
        stem(t)
        for t in re.findall("[a-z0-9]+", text.lower())
        if len(t) > 1 and t not in ENGLISH_STOP_WORDS
    ]


def scale(x):
    return x / max(1e-8, x.max())


def rank(x):
    return np.argsort(np.argsort(-x, kind="stable")) + 1


def rrf(*scores):
    return sum(1 / (60 + rank(x)) for x in scores)


def sentences(body):
    return [
        s.strip()
        for s in re.split(r'(?<=[.!?])\s+(?=[“"‘A-Z0-9])|\n+', body)
        if s.strip()
    ]


class BM25:
    def __init__(self, texts, ngram=(1, 1), b=0.65):
        self.cv = CountVectorizer(
            tokenizer=terms, token_pattern=None, lowercase=False, ngram_range=ngram
        )
        m = self.cv.fit_transform(texts).astype(float).tocsr()
        m.sort_indices()
        length = m.sum(axis=1).A1
        df = np.bincount(m.indices, minlength=m.shape[1])
        self.idf = np.log1p((len(texts) - df + 0.5) / (df + 0.5))
        weight = np.repeat(
            1.3 * (1 - b + b * length / length.mean()), np.diff(m.indptr)
        )
        m.data = self.idf[m.indices] * 2.3 * m.data / (m.data + weight)
        self.mat = m.T.tocsr()

    def score(self, q):
        ids = self.cv.transform([q]).indices
        rows = self.mat[ids]
        return np.bincount(
            rows.indices, weights=rows.data, minlength=self.mat.shape[1]
        ).astype(float)


class Index:
    def __init__(self):
        self.docs = load("corpus.json")
        self.n = len(self.docs)
        graph = build(self.docs)
        nx.write_graphml(graph, DATA / "graph.graphml.gz")
        self.walk = Walk(graph, self.n)
        self.texts = [
            " ".join([d["source"], d["published_at"][:10], d["title"], d["body"]])
            for d in self.docs
        ]
        self.lex = BM25(self.texts)
        self.pair = BM25(self.texts, (2, 2))
        self.title = BM25([d["title"] for d in self.docs])
        self.parts = [sentences(d["body"]) for d in self.docs]
        self.offset = np.cumsum([0] + list(map(len, self.parts)))
        self.sent = BM25([s for p in self.parts for s in p], (1, 2), b=0.35)
        v = np.load(DATA / "vectors.npz")
        self.vectors, self.spans = v["vectors"], v["spans"]
        self.starts = np.r_[0, np.flatnonzero(np.diff(v["docs"])) + 1, len(v["docs"])]
        self.encoder_tokens = int(v["tokens"])

    def search(self, q, vector):
        chunk = (
            self.vectors @ vector
            if vector is not None
            else np.zeros(len(self.vectors), dtype=np.float32)
        )
        dense = np.maximum.reduceat(chunk, self.starts[:-1])
        raw = self.lex.score(q)
        pairs = self.pair.score(q)
        titles = self.title.score(q)
        ss = self.sent.score(q)
        best = np.maximum.reduceat(ss, self.offset[:-1])
        local = (
            0.38 * scale(raw)
            + 0.17 * scale(pairs)
            + 0.35 * scale(best)
            + 0.10 * scale(titles)
        )
        meta = self.walk.match(q)
        pub, day, author, ent, topic = [
            meta[k] for k in ["Publisher", "Date", "Author", "Entity", "Topic"]
        ]
        direct = (
            0.5 * scale(ent)
            + 0.4 * scale(pub)
            + 0.35 * scale(day)
            + 0.45 * scale(author)
            + 0.02 * topic
        )
        graph = (
            direct + 0.25 * scale(self.walk.propagate(direct))
            if direct.max()
            else direct
        )
        seeds = local + 0.20 * scale(pub) + 0.17 * scale(day)
        bridge = self.walk.propagate(seeds)
        hybrid = (
            seeds
            + 0.09 * scale(ent)
            + 0.13 * scale(bridge)
            + 0.24 * scale(dense - dense.min())
        )
        sparse = [raw, pairs, titles, best, local]

        def features(scores):
            return [z for s in scores for z in (s, scale(s), 1 / rank(s))]

        base = features(sparse)
        neural = features([dense])
        metadata = [
            pub,
            day,
            author,
            topic,
            np.full(self.n, np.count_nonzero(pub)),
            np.full(self.n, day.sum()),
        ]
        # Rank within a publisher helps different sources compete on equal terms.
        scoped = []
        for signal in [local, best, dense]:
            scoped.append(signal - self.source_max(signal))
        edges = [
            ent,
            scale(ent),
            bridge,
            scale(bridge),
            self.walk.propagate(local),
            self.walk.propagate(scale(dense - dense.min())),
            graph,
        ]
        X = np.array(base + neural + metadata + scoped + edges, dtype=np.float32).T
        words = terms(q)
        known = sum(t in self.lex.cv.vocabulary_ for t in words)
        gate = [
            len(words),
            1 - known / max(1, len(words)),
            np.count_nonzero(pub),
            day.sum(),
            author.sum(),
            len(set(words)),
        ]
        for signal in [raw, pairs, best, ent]:
            top = np.sort(signal)[-3:]
            gate.extend(
                [
                    top[-1],
                    top[0],
                    top[-1] / max(1, len(words)),
                    top[0] / max(1, len(words)),
                ]
            )
        return (
            X,
            np.array(gate),
            {
                "BM25": raw,
                "BGE": dense,
                "RRF": rrf(raw, dense),
                "Graph": graph,
                "Hybrid": hybrid,
            },
            ss,
            chunk,
        )

    def source_max(self, signal):
        if not hasattr(self, "groups"):
            self.groups = np.unique(
                [d["source"] for d in self.docs], return_inverse=True
            )[1]
        top = np.zeros(self.n)
        np.maximum.at(top, self.groups, signal)
        return top[self.groups]
