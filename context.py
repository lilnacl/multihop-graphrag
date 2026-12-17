"""Count the exact serialized input; output generation is out of scope."""

import os
from functools import lru_cache

import numpy as np
import tiktoken

from assets import DATA


@lru_cache
def tokenizer():
    os.environ["TIKTOKEN_CACHE_DIR"] = str(DATA.resolve())
    return tiktoken.get_encoding("cl100k_base")


def tokens(text):
    return len(tokenizer().encode_ordinary(text))


def render(q, lines):
    if not lines:
        return ""
    return (
        "Answer using only these sources. Cite document IDs or say insufficient information.\nQuestion: "
        + q
        + "\n"
        + "\n".join(lines)
    )


def excerpt(index, doc, mode, best, chunk):
    d = index.docs[doc]
    if mode == "chunk":
        a, b = index.starts[doc : doc + 2]
        start, end = index.spans[a + int(np.argmax(chunk[a:b]))]
        body = d["body"][start:end]
    else:
        ids = best[doc][: int(mode)]
        parts = [index.parts[doc][j] for j in sorted(ids) if j >= 0]
        body = " … ".join(dict.fromkeys(parts))
        cap = 96 * int(mode)
        enc = tokenizer().encode_ordinary(body)
        if len(enc) > cap:
            body = tokenizer().decode(enc[:cap], errors="ignore") + "…"
    return f"[{doc}] {d['source']} | {d['published_at'][:10]} | {body}"


@lru_cache(maxsize=100000)
def quality(s):
    # Short headings and long, poorly segmented paragraphs rarely stand alone.
    n = tokens(s)
    return min(1.0, n / 18, 68 / max(n, 1)) * (
        1.0 if s.rstrip('”’"').endswith((".", "?", "!")) else 0.72
    )


def select(index, ids, ss, best):
    chosen = best.copy()
    for d in ids:
        a, b = index.offset[d : d + 2]
        weights = [quality(s) for s in index.parts[d]]
        order = np.argsort(-(ss[a:b] * weights), kind="stable")[:3]
        chosen[d, : len(order)] = order
    return chosen


def quota(score):
    return 3 if score >= 0 else 2 if score >= -1.5 else 1


FILTERED = {"filtered", "filtered3", "adaptive"}


def passage(index, doc, mode, best, chunk, chosen, score):
    if mode == "compact":
        # Drop header separators only. Keep the document ID, date and text.
        return excerpt(index, doc, "1", best, chunk).replace(" | ", " ", 2)
    if mode in FILTERED:
        count = quota(score) if mode == "adaptive" else 3 if mode == "filtered3" else 1
        return excerpt(index, doc, str(count), chosen, chunk)
    return excerpt(index, doc, mode, best, chunk)
