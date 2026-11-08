"""Shared paths, seed, device, and the SciFact loader. Everyone imports from here."""
import json
import random
from pathlib import Path

import numpy as np

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RUNS = ROOT / "runs"        # saved rankings: {query_id: [[doc_id, score], ...]}
RESULTS = ROOT / "results"  # csv tables
CACHE = ROOT / "cache"      # embeddings and indexes (not committed)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def get_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _load_qrels(path: Path) -> dict:
    qrels = {}
    with open(path, encoding="utf-8") as f:
        next(f)  # header: query-id  corpus-id  score
        for line in f:
            qid, did, score = line.rstrip("\n").split("\t")
            qrels.setdefault(qid, {})[did] = int(score)
    return qrels


def load_scifact():
    """Returns (corpus, queries, qrels).
    corpus:  {doc_id: {"title": str, "text": str}}
    queries: {query_id: str}   (all 1109 claims; use qrels["test"] to pick the 300 test ones)
    qrels:   {"train": {...}, "test": {...}}  each {query_id: {doc_id: relevance}}
    """
    base = DATA / "scifact"
    corpus = {}
    with open(base / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            corpus[d["_id"]] = {"title": d.get("title", ""), "text": d.get("text", "")}
    queries = {}
    with open(base / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            queries[d["_id"]] = d["text"]
    qrels = {s: _load_qrels(base / "qrels" / f"{s}.tsv") for s in ("train", "test")}
    return corpus, queries, qrels
