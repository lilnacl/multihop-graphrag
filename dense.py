"""BGE-small local CPU encoder. Article score = highest chunk cosine."""

import re

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from assets import DATA, load


class Encoder:
    def __init__(self):
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = 4
        self.model = ort.InferenceSession(
            str(DATA / "bge.onnx"), cfg, providers=["CPUExecutionProvider"]
        )
        self.tok = Tokenizer.from_file(str(DATA / "tokenizer.json")).compile()

    def encode(self, rows):
        ids = np.zeros((len(rows), max(map(len, rows))), dtype=np.int64)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = row
        vectors = self.model.run(
            None,
            {
                "input_ids": ids,
                "token_type_ids": np.zeros_like(ids),
                "attention_mask": (ids != 0).astype(np.int64),
            },
        )[0][:, 0, :].copy()
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def query(self, text):
        ids = self.tok.encode(
            "Represent this sentence for searching relevant passages: " + text
        ).ids
        ids = ids[:511] + [102] if len(ids) > 512 else ids
        return self.encode([ids])[0], len(ids)


def index():
    enc = Encoder()
    rows, docs, spans = [], [], []
    for i, d in enumerate(load("corpus.json")):
        header = enc.tok.encode(
            d["source"] + " " + d["published_at"][:10] + " " + d["title"]
        ).ids[:64]
        words = list(re.finditer(r"\S+", d["body"]))
        for start in range(0, len(words), 110):
            left = words[start].start()
            right = words[min(start + 129, len(words) - 1)].end()
            ids = enc.tok.encode(d["body"][left:right], add_special_tokens=False).ids
            rows.append(header + ids[:447] + [102])
            spans.append((left, right))
            docs.append(i)
            if start + 130 >= len(words):
                break
    print(len(rows), "windows", sum(map(len, rows)), "tokens", flush=True)
    blocks = []
    for j in range(0, len(rows), 16):
        blocks.append(enc.encode(rows[j : j + 16]))
        if j % 1024 == 0:
            print("chunk", j, flush=True)
    np.savez(
        DATA / "vectors.npz",
        vectors=np.vstack(blocks),
        docs=docs,
        spans=spans,
        tokens=sum(map(len, rows)),
    )
    queries = [enc.query(x["query"]) for x in load("MultiHopRAG.json")]
    np.savez(
        DATA / "queries.npz",
        vectors=np.stack([x[0] for x in queries]),
        tokens=[x[1] for x in queries],
    )


if __name__ == "__main__":
    index()
