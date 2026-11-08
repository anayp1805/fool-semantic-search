import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluate import evaluate, mrr_at_k, ndcg_at_k, recall_at_k, topk_overlap  # noqa: E402


def test_perfect_ranking():
    assert ndcg_at_k(["a", "b"], {"a": 1, "b": 1}) == 1.0


def test_single_relevant_at_rank_3():
    rel = {"x": 1}
    ranked = ["p", "q", "x"]
    assert math.isclose(ndcg_at_k(ranked, rel), 1 / math.log2(4))
    assert math.isclose(mrr_at_k(ranked, rel), 1 / 3)
    assert recall_at_k(ranked, rel) == 1.0


def test_two_relevant_one_found():
    rel = {"a": 1, "b": 1}
    expected = 1.0 / (1.0 + 1 / math.log2(3))
    assert math.isclose(ndcg_at_k(["a", "z"], rel), expected)
    assert recall_at_k(["a", "z"], rel) == 0.5


def test_missing_query_scores_zero():
    s = evaluate({}, {"q1": {"a": 1}})
    assert s["ndcg@10"] == 0 and s["recall@100"] == 0 and s["mrr@10"] == 0


def test_overlap():
    a = {"q": [("a", 3), ("b", 2), ("c", 1)]}
    b = {"q": [("b", 3), ("c", 2), ("d", 1)]}
    assert math.isclose(topk_overlap(a, b, k=3), 2 / 3)
