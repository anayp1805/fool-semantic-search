"""BM25 + dense score fusion and reciprocal rank fusion.

Weighted fusion uses per-query min-max scores over the full corpus.
RRF uses the top 100 documents from each component and constant 60.
"""
import json

import numpy as np

from .common import RESULTS
from .systems import BM25System, DenseSystem

CONFIG_PATH = RESULTS / "hybrid_config.json"


def normalize_scores(scores):
    """Map each query's scores to [0, 1]; constant rows contribute zero."""
    scores = np.asarray(scores, dtype=np.float64)
    minimum = scores.min(axis=1, keepdims=True)
    span = scores.max(axis=1, keepdims=True) - minimum
    return np.divide(scores - minimum, span, out=np.zeros_like(scores), where=span > 0)


def ranked_run(qids, doc_ids, scores, k=100):
    """Convert aligned score rows to the team's run format, breaking ties by doc ID."""
    count = min(max(k, 0), len(doc_ids))
    run = {}
    for qid, row in zip(qids, scores):
        top = np.argsort(-row, kind="stable")[:count]
        run[qid] = [(doc_ids[i], float(row[i])) for i in top]
    return run


def fuse_weighted(qids, doc_ids, lexical, dense, alpha, k=100):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    scores = alpha * normalize_scores(lexical) + (1 - alpha) * normalize_scores(dense)
    return ranked_run(qids, doc_ids, scores, k)


def fuse_rrf(qids, doc_ids, lexical, dense, k=100):
    run = {}
    depth = min(100, len(doc_ids))
    contributions = 1.0 / (60 + np.arange(1, depth + 1))
    for i, qid in enumerate(qids):
        scores = np.zeros(len(doc_ids), dtype=np.float64)
        for row in (lexical[i], dense[i]):
            top = np.argsort(-row, kind="stable")[:depth]
            scores[top] += contributions
        candidates = np.flatnonzero(scores > 0)
        order = np.argsort(-scores[candidates], kind="stable")[:max(k, 0)]
        run[qid] = [(doc_ids[j], float(scores[j])) for j in candidates[order]]
    return run


class HybridSystem:
    def __init__(self, corpus, mode="weighted", alpha=None,
                 dense_key="bge-base", bm25_backend="bm25s"):
        if mode not in ("weighted", "rrf"):
            raise ValueError(f"Unknown fusion mode: {mode}")
        if alpha is None:
            if not CONFIG_PATH.exists():
                raise FileNotFoundError(
                    "Run python scripts/run_hybrid.py first to tune and save the hybrid settings."
                )
            config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            alpha = config["alpha"]
            dense_key = config["dense_system"]
            bm25_backend = config["bm25_backend"]
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = alpha
        self.mode = mode
        self.doc_ids = sorted(corpus)
        self.lexical = BM25System(corpus, backend=bm25_backend)
        self.dense = DenseSystem(dense_key, corpus)
        self.backend = f"{self.lexical.backend}+{dense_key}"

    def component_scores(self, queries):
        """Obtain every document score, aligned to sorted document IDs."""
        qids = list(queries)
        lexical = np.zeros((len(qids), len(self.doc_ids)), dtype=np.float64)
        positions = {doc_id: i for i, doc_id in enumerate(self.doc_ids)}
        for start in range(0, len(qids), 32):
            batch_ids = qids[start:start + 32]
            batch = {qid: queries[qid] for qid in batch_ids}
            run = self.lexical.search(batch, k=len(self.doc_ids))
            for offset, qid in enumerate(batch_ids):
                for doc_id, score in run[qid]:
                    lexical[start + offset, positions[doc_id]] = score
        dense_qids, dense = self.dense.score_matrix(queries)
        if dense_qids != qids or self.dense.doc_ids != self.doc_ids:
            raise ValueError("Component query or document order does not match")
        return qids, lexical, dense

    def search(self, queries, k=100):
        if not queries or not self.doc_ids or k <= 0:
            return {qid: [] for qid in queries}
        qids, lexical, dense = self.component_scores(queries)
        if self.mode == "rrf":
            return fuse_rrf(qids, self.doc_ids, lexical, dense, k)
        return fuse_weighted(qids, self.doc_ids, lexical, dense, self.alpha, k)
