"""Verify candidate preservation, restart handling, and separate smoke outputs offline."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import run_reranker as reranker


class FakeReranker:
    def __init__(self, batch_size=8):
        self.calls = 0

    def score(self, query, documents):
        self.calls += 1
        return [10.0 if "relevant" in text else 0.0 for text in documents]


@pytest.fixture
def example():
    return (
        {"q": "claim"},
        {"a": {"title": "", "text": "unrelated"},
         "b": {"title": "", "text": "relevant evidence"}},
        {"q": [["a", 2.0], ["b", 1.0]]},
    )


def test_reranking_preserves_candidates_and_recall(tmp_path, example):
    queries, corpus, before = example
    after = reranker.rerank_queries(queries, corpus, before, FakeReranker(), tmp_path / "state.json")
    assert after["q"][0][0] == "b"
    assert {doc for doc, _ in after["q"]} == {"a", "b"}
    meta = {"q": {"qid": "q", "type": "clean"}}
    row = reranker.comparison_rows("clean", "hybrid", before, after, meta, {"q": {"b": 1}})[0]
    assert row["before_recall@100"] == row["after_recall@100"] == 1.0
    assert row["after_ndcg@10"] > row["before_ndcg@10"]


def test_resume_skips_completed_queries_and_rejects_changed_inputs(tmp_path, example):
    queries, corpus, candidates = example
    state = tmp_path / "state.json"
    first = reranker.rerank_queries(queries, corpus, candidates, FakeReranker(), state)
    model = FakeReranker()
    second = reranker.rerank_queries(queries, corpus, candidates, model, state)
    assert model.calls == 0
    assert [doc for doc, _ in first["q"]] == [doc for doc, _ in second["q"]]
    with pytest.raises(ValueError, match="inputs changed"):
        reranker.rerank_queries({"q": "different claim"}, corpus, candidates, model, state)
    reranker.rerank_queries({"q": "different claim"}, corpus, candidates, model, state, recompute=True)
    assert model.calls == 1


def test_tied_scores_preserve_original_order(tmp_path, example):
    queries, corpus, candidates = example
    corpus["b"]["text"] = "also unrelated"
    after = reranker.rerank_queries(queries, corpus, candidates, FakeReranker(), tmp_path / "state.json")
    assert [doc for doc, _ in after["q"]] == ["a", "b"]


def test_candidate_validation(example):
    queries, corpus, candidates = example
    assert reranker.select_candidates(queries, corpus, candidates) == candidates
    with pytest.raises(ValueError, match="missing query"):
        reranker.select_candidates(queries, corpus, {})
    with pytest.raises(ValueError, match="distinct candidates"):
        reranker.select_candidates(queries, corpus, {"q": [["a", 2], ["a", 1]]})


def test_topic_swaps_have_overlap_but_no_relevance_metrics(example):
    _, _, candidates = example
    row = reranker.comparison_rows("attack2", "hybrid", candidates, candidates,
                                  {"q": {"qid": "original", "type": "topic_swap"}},
                                  {"original": {"b": 1}})[0]
    assert row["n_labeled"] == 0
    assert row["after_ndcg@10"] == ""
    assert row["claim_mean_ndcg_gain"] == ""


def test_cli_smoke_outputs_are_separate(tmp_path, monkeypatch, example):
    queries, corpus, candidates = example
    run_dir = tmp_path / "runs"
    run_dir.mkdir()
    (run_dir / "hybrid_clean.json").write_text(json.dumps(candidates))
    monkeypatch.setattr(reranker, "RUNS", run_dir)
    monkeypatch.setattr(reranker, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(reranker, "load_scifact", lambda: (corpus, queries, {"test": {"q": {"b": 1}}}))
    monkeypatch.setattr(reranker, "set_seed", lambda: None)
    monkeypatch.setattr(reranker, "BGEReranker", FakeReranker)
    monkeypatch.setattr(sys, "argv", ["run_reranker.py", "--conditions", "clean", "--limit", "1"])
    reranker.main()
    assert (run_dir / "reranker_smoke" / "hybrid_reranked_clean.json").exists()
    assert (tmp_path / "results" / "reranker_smoke" / "reranker_hybrid_clean.csv").exists()
    assert not (run_dir / "hybrid_reranked_clean.json").exists()
    assert json.loads((run_dir / "hybrid_clean.json").read_text()) == candidates
