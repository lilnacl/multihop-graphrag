"""Corpus-only knowledge graph and weighted two-hop traversal."""

import re
from collections import Counter
from datetime import date

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize

SKIP = ENGLISH_STOP_WORDS | set(
    "Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July August September October November December Read Advertisement Sign Subscribe Related Photo Share Getty Images Source News View Click Follow More Watch Updated Published".lower().split()
)
PROPER = re.compile(r"\b(?:[A-Z][\w-]+|[a-z]+[A-Z][\w-]+)(?: +[A-Z][\w-]+){0,3}\b")


def mentions(text):
    for match in PROPER.finditer(text):
        parts = match.group().split()
        while parts and parts[0].lower() in SKIP:
            parts.pop(0)
        if not parts:
            continue
        name = " ".join(parts)
        if len(name) > 2 or name.isupper():
            yield name


def norm(s):
    return " ".join(re.findall("[a-z0-9]+", s.lower()))


def phrases(s):
    words = norm(s).split()
    return {
        " ".join(words[i : i + l])
        for l in range(1, 7)
        for i in range(len(words) - l + 1)
    }


def aliases(kind, label):
    yield norm(label)
    if kind == "Publisher":
        short = re.split(r"[:|]| - ", label)[0]
        yield norm(short).removeprefix("the ")
        if short == "CBSSports.com":
            yield "cbs sports"
    elif kind == "Date":
        d = date.fromisoformat(label)
        yield norm(f"{d:%B} {d.day}, {d.year}")
        yield norm(f"{d.day} {d:%B} {d.year}")
        yield norm(f"{d:%B} {d.day}")


def build(docs):
    graph = nx.DiGraph()
    for i, d in enumerate(docs):
        graph.add_node(i, kind="Article", label=d["title"], url=d["url"])

        def link(kind, label, rel, count=1, i=i):
            key = kind + "|" + norm(label)
            if key not in graph:
                graph.add_node(key, kind=kind, label=label)
            graph.add_edge(i, key, rel=rel, count=count)

        link("Publisher", d["source"], "PUBLISHED_BY")
        link("Date", d["published_at"][:10], "PUBLISHED_ON")
        link("Topic", d["category"], "IN_CATEGORY")
        if d["author"]:
            link("Author", d["author"], "WRITTEN_BY")
        counts = Counter(mentions(d["body"]))
        for label in mentions(d["title"]):
            counts[label] += 2
        grouped = Counter()
        for label, n in counts.items():
            grouped[norm(label)] += n
        for label in counts:
            n = grouped[norm(label)]
            if n >= 2 and norm(label):
                link("Entity", label, "MENTIONS", n)
    return graph


class Walk:
    def __init__(self, graph, n):
        self.graph = graph
        self.n = n
        self.nodes = [x for x in graph if isinstance(x, str)]
        self.keys = {}
        for j, key in enumerate(self.nodes):
            attr = graph.nodes[key]
            for alias in aliases(attr["kind"], attr["label"]):
                if alias:
                    self.keys.setdefault(alias, []).append(j)
        edges = nx.to_scipy_sparse_array(
            graph,
            nodelist=list(range(n)) + self.nodes,
            weight="count",
            dtype=float,
            format="csr",
        )[:n, n:]
        self.incidence = edges.tocsc()
        self.idf = np.log((n + 1) / (np.diff(self.incidence.indptr) + 0.5))
        edges.data = np.log1p(edges.data)
        mask = np.array([k.startswith("Entity|") for k in self.nodes])
        weighted = normalize(edges.multiply(mask * self.idf))
        self.bridge = (weighted @ weighted.T).toarray()
        np.fill_diagonal(self.bridge, 0)

    def match(self, query):
        hits = sorted(
            {j for phrase in phrases(query) for j in self.keys.get(phrase, [])}
        )
        result = {
            kind: np.zeros(self.n)
            for kind in ["Publisher", "Date", "Author", "Entity", "Topic"]
        }
        for j in hits:
            kind = self.graph.nodes[self.nodes[j]]["kind"]
            col = self.incidence[:, [j]]
            result[kind][col.indices] += (
                self.idf[j] * np.log1p(col.data) if kind == "Entity" else 1
            )
        return result

    def propagate(self, seed):
        # Use the eight highest-scoring articles as starting nodes.
        top = np.argsort(-seed, kind="stable")[:8]
        return self.bridge[:, top] @ np.exp(6 * (seed[top] - seed[top[0]]))
