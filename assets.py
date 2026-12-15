"""Pinned inputs for the benchmark. Run once before indexing."""

import hashlib
import json
import subprocess
from pathlib import Path

DATA = Path("data")
OUT = Path("results")
DS = "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82/"
MODEL = "https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/ea104dacec62c0de699686887e3f920caeb4f3e3/"
FILES = {
    "corpus.json": (
        DS + "corpus.json",
        "20b61b5ab84de84a927420c5d265b7ec8d859ae49980699958a787ade9e4d28f",
    ),
    "MultiHopRAG.json": (
        DS + "MultiHopRAG.json",
        "03cfb4926461f868684903aadc8024447bdda5bb3f6804741424cce338515bff",
    ),
    "bge.onnx": (
        MODEL + "onnx/model_quantized.onnx",
        "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4",
    ),
    "tokenizer.json": (
        MODEL + "tokenizer.json",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
}


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def fetch():
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    for name, (url, digest) in FILES.items():
        dest = DATA / name
        if not dest.exists():
            temp = dest.with_suffix(".part")
            subprocess.run(
                ["curl", "-fsSL", "--retry", "3", url, "-o", str(temp)], check=True
            )
            if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
                raise ValueError(name)
            temp.replace(dest)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise ValueError(name)
        print(name, "OK")
    from context import tokenizer

    print(tokenizer().name, "OK")


if __name__ == "__main__":
    fetch()
