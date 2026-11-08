"""Metrics used by the whole team. Plain dicts in, numbers out.

run:   {query_id: [(doc_id, score), ...]}   best first
qrels: {query_id: {doc_id: relevance_int}}
"""
import math

import numpy as np


def _ids(run, qid):
    return [d for d, _ in run.get(qid, [])]


def ndcg_at_k(ranked, rel, k=10):
    dcg = sum(rel[d] / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if rel.get(d, 0) > 0)
    ideal = sorted((r for r in rel.values() if r > 0), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked, rel, k=100):
    relevant = {d for d, r in rel.items() if r > 0}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def mrr_at_k(ranked, rel, k=10):
    for i, d in enumerate(ranked[:k]):
        if rel.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def per_query_scores(run, qrels):
    """{metric: {query_id: score}} for every query that has at least one relevant doc."""
    out = {"ndcg@10": {}, "recall@100": {}, "mrr@10": {}}
    for qid, rel in qrels.items():
        if not any(r > 0 for r in rel.values()):
            continue
        ranked = _ids(run, qid)
        out["ndcg@10"][qid] = ndcg_at_k(ranked, rel, 10)
        out["recall@100"][qid] = recall_at_k(ranked, rel, 100)
        out["mrr@10"][qid] = mrr_at_k(ranked, rel, 10)
    return out


def evaluate(run, qrels):
    pq = per_query_scores(run, qrels)
    return {m: (sum(v.values()) / len(v) if v else 0.0) for m, v in pq.items()}


def topk_overlap(run_a, run_b, k=10):
    """Average share of the top-k documents two runs have in common (1.0 = identical sets)."""
    qids = set(run_a) & set(run_b)
    if not qids:
        return 0.0
    vals = [len(set(_ids(run_a, q)[:k]) & set(_ids(run_b, q)[:k])) / k for q in qids]
    return sum(vals) / len(vals)


def bootstrap_ci(values, n=10000, alpha=0.05, seed=42):
    """Mean and (1-alpha) confidence interval of a list of per-query scores."""
    rng = np.random.default_rng(seed)
    v = np.asarray(list(values), dtype=float)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def paired_bootstrap(a, b, n=10000, alpha=0.05, seed=42):
    """a, b: {query_id: score}. Mean difference (a - b), its CI, and a two-sided p-value."""
    qids = sorted(set(a) & set(b))
    d = np.array([a[q] - b[q] for q in qids], dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(d.mean()), float(lo), float(hi), float(min(p, 1.0))
