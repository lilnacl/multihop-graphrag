"""Corpus-derived topic support and lexical coverage within related articles."""

import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from retrieval import rank, scale, terms


def caps(t):
    return [
        w.lower()
        for w in re.findall(r"\b[A-Z][\w-]+", t)
        if w.lower() not in ENGLISH_STOP_WORDS
    ]


remove = set(
    terms(
        "article report discussed according news reported reports mention suggest coverage both source published statement information claims following known company individual entity organization described portrayal different consistent"
    )
)


class Topics:
    def __init__(self, index):
        cv = CountVectorizer(
            tokenizer=caps,
            lowercase=False,
            token_pattern=None,
            min_df=2,
            max_df=0.4,
            binary=True,
        )
        self.names = cv.fit_transform([d["body"] for d in index.docs]).astype("float32")
        self.idf = np.log(index.n / np.asarray(self.names.sum(0)).ravel().astype(float))
        self.src = [(d, terms(d)) for d in sorted({d["source"] for d in index.docs})]
        self.docids = np.repeat(np.arange(index.n), np.diff(index.offset))

    def support(self, scores):
        leaders = np.argsort(-scores)[:8]
        mass = self.names[leaders].toarray().mean(0)
        weight = mass**2 * self.idf**0.75
        ix = np.argsort(-weight)[:6]
        return (self.names[:, ix].toarray() @ np.diag(weight[ix])).max(1) / max(
            weight[ix[0]], 0.01
        )

    def extra(self, index, q, X):
        names = self.names
        idf = self.idf
        src = self.src
        docids = self.docids
        sid = index.sent.cv.vocabulary_
        pub = X[:, 18]
        date = X[:, 19]
        seed = X[:, 12] + 0.25 * pub + 0.35 * date
        leaders = np.argsort(-seed)[:12]
        out = []

        def add(v):
            out.extend(
                [v, scale(v), 1 / rank(v), 1 / rank(v * (1 + pub * 4 + date * 4))]
            )

        drop = remove.union(*(v for d, v in src if d.lower() in q.lower()))
        words = [w for w in terms(q) if w not in drop]
        hits = index.lex.mat[
            [
                index.lex.cv.vocabulary_[w]
                for w in words
                if w in index.lex.cv.vocabulary_
            ]
        ].toarray()
        if len(hits) == 0:
            hits = np.zeros((1, index.n))
        B = (hits > 0).astype(float)
        # dominant names
        cnt = names[leaders].T @ np.exp(-np.arange(12) * 0.15)
        c = cnt * idf**0.75
        ids = np.argsort(-c)[:8]
        h = names[:, ids].toarray()
        group = h @ c[ids]
        add(group)
        out.extend(h[:, :3].T)
        # query term rarity among related articles
        for prior in [group, group * (1 + pub * 4), np.exp(7 * (seed - seed.max()))]:
            pr = prior / max(prior.sum(), 0.001)
            weight = 1 / (0.06 + B @ pr)
            add(weight @ B)
            add(weight @ hits)
            add((weight @ B) * group)
        # Within sentence frequency
        ids = [sid[w] for w in words if w in sid]
        if not ids:
            return np.column_stack(out + [np.zeros(index.n)] * 40).astype("float32")
        mat = index.sent.mat[ids].tocsc()
        idx = np.flatnonzero(np.diff(mat.indptr))
        m = mat[:, idx].toarray()
        d = docids[idx]

        def reduce(v):
            b = np.zeros(index.n)
            np.maximum.at(b, d, v)
            return b

        hit = (m > 0).astype(float)
        for z in [m, hit]:
            add(reduce(z.sum(0)))
            n = min(5, len(z))
            cs = np.vstack((np.zeros(len(idx)), z.cumsum(0)))
            rng = cs[n:] - cs[:-n]
            add(reduce(rng.max(0)))
            add(reduce((rng / np.maximum(0.01, rng.max(1, keepdims=True))).max(0)))
            add(reduce(z.sum(0)) * group)
            add(reduce(z.sum(0)) * np.sqrt(1 + group))
        return np.column_stack(out).astype("float32")

    def prepare(self, index):
        from sklearn.preprocessing import normalize

        lengths = np.diff(index.starts)
        centroid = normalize(np.add.reduceat(index.vectors, index.starts[:-1], axis=0))
        similarity = (index.vectors * np.repeat(centroid, lengths, axis=0)).sum(1)
        dispersion = 1 - np.add.reduceat(similarity, index.starts[:-1]) / lengths

        def standard(v):
            return (v - v.mean()) / max(v.std(), 1e-8)

        # Counter the length advantage of max-pooling over article windows.
        self.prior = 0.9 * standard(dispersion) - 0.55 * standard(np.log(lengths))
        sources = np.unique([d["source"] for d in index.docs], return_inverse=True)[1]
        self.groups = [np.flatnonzero(sources == s) for s in np.unique(sources)]
        return self

    def rerank(self, baseline, extended, x):
        pub = x[:, 18]
        scores = 0.4 * baseline + 0.6 * extended + 2 * pub
        support = self.support(scores)
        scores = scores + self.prior + 2 * support
        for ids in self.groups:
            scores[ids] += 2 * pub[ids] / rank(x[ids, 15])
        for ids in self.groups:
            scores[ids] += 2 * pub[ids] * support[ids] / rank(scores[ids])
        return scores
