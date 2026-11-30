"""Check fusion math, factory integration, and train-only tuning without downloading models."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import hybrid
from src.hybrid import fuse_rrf, fuse_weighted, normalize_scores
from src.systems import get_system


def test_constant_score_rows_and_weight_endpoints():
    assert np.array_equal(normalize_scores([[4, 4]]), [[0, 0]])
    lexical = np.array([[9, 3, 0]])
    dense = np.array([[-2, 5, 1]])
    args = (["q"], ["a", "b", "c"], lexical, dense)
    assert fuse_weighted(*args, alpha=1)["q"][0][0] == "a"
    assert fuse_weighted(*args, alpha=0)["q"][0][0] == "b"
    assert len(fuse_weighted(*args, alpha=0.5, k=2)["q"]) == 2
    assert fuse_weighted(*args, alpha=0.5, k=0)["q"] == []
    with pytest.raises(ValueError):
        fuse_weighted(*args, alpha=1.1)


def test_rrf_uses_one_based_ranks_and_top_100_only():
    ids = [f"d{i:03d}" for i in range(101)]
    scores = np.array([list(range(101, 0, -1))])
    run = fuse_rrf(["q"], ids, scores, scores, k=101)["q"]
    assert len(run) == 100
    assert run[0][0] == "d000"
    assert run[0][1] == pytest.approx(2 / 61)
    assert "d100" not in dict(run)


def test_ties_are_deterministic():
    scores = np.ones((1, 3))
    run = fuse_weighted(["q"], ["a", "b", "c"], scores, scores, 0.5)
    assert [doc for doc, _ in run["q"]] == ["a", "b", "c"]


def test_factory_loads_config_and_aligns_bm25_scores(tmp_path, monkeypatch):
    config = tmp_path / "hybrid_config.json"
    config.write_text(json.dumps({"alpha": 0.8, "dense_system": "bge-base",
                                  "bm25_backend": "bm25s"}))
    monkeypatch.setattr(hybrid, "CONFIG_PATH", config)
    corpus = {
        "c": {"title": "", "text": "river water flows"},
        "a": {"title": "", "text": "statins lower cholesterol"},
        "b": {"title": "", "text": "apple fruit orchard"},
    }
    def fake_dense(self, queries):
        return list(queries), np.tile([[0.9, 0.1, 0.0]], (len(queries), 1))
    monkeypatch.setattr(hybrid.DenseSystem, "score_matrix", fake_dense)
    for name in ("hybrid", "rrf"):
        system = get_system(name, corpus)
        qids, lexical, dense = system.component_scores({"q": "statins cholesterol"})
        assert qids == ["q"]
        assert lexical[0, 0] > lexical[0, 1]
        assert dense.shape == lexical.shape == (1, 3)
        assert system.search({"q": "statins cholesterol"})["q"][0][0] == "a"
        assert system.search({}) == {}
        assert system.search({"q": "statins"}, k=0) == {"q": []}


def test_tuning_selects_train_alpha_before_test(tmp_path, monkeypatch):
    from scripts import run_hybrid

    train = {"train_q": {"a": 1}}
    test = {"test_q": {"b": 1}}
    monkeypatch.setattr(run_hybrid, "load_scifact", lambda: (
        {"a": {}, "b": {}}, {"train_q": "train", "test_q": "test"},
        {"train": train, "test": test},
    ))
    class FakeSystem:
        doc_ids = ["a", "b"]
        backend = "fake"

        def __init__(self, *args, **kwargs):
            pass

        def component_scores(self, queries):
            return list(queries), np.array([[10, 0]]), np.array([[0, 10]])

    monkeypatch.setattr(run_hybrid, "HybridSystem", FakeSystem)
    monkeypatch.setattr(sys, "argv", ["run_hybrid.py"])
    monkeypatch.setattr(run_hybrid, "set_seed", lambda: None)
    monkeypatch.setattr(run_hybrid, "RESULTS", tmp_path)
    monkeypatch.setattr(run_hybrid, "RUNS", tmp_path)
    monkeypatch.setattr(run_hybrid, "CONFIG_PATH", tmp_path / "hybrid_config.json")
    run_hybrid.main()
    config = json.loads((tmp_path / "hybrid_config.json").read_text())
    # Train labels favor BM25; test labels favor dense. Test must not select alpha.
    assert config["alpha"] == 0.5
    assert len((tmp_path / "hybrid_tuning.csv").read_text().splitlines()) == 12
    assert (tmp_path / "hybrid_baseline.csv").exists()
    assert json.loads((tmp_path / "hybrid_clean.json").read_text())["test_q"][0][0] == "a"


def test_baseline_honors_separate_output(tmp_path, monkeypatch):
    from scripts import run_baseline

    class FakeSystem:
        def search(self, queries, k=100):
            return {qid: [("d", 1.0)] for qid in queries}

    shared = tmp_path / "baseline.csv"
    shared.write_text("existing team results")
    output = tmp_path / "custom" / "mine.csv"
    monkeypatch.setattr(run_baseline, "load_scifact", lambda: (
        {"d": {}}, {"q": "query"}, {"test": {"q": {"d": 1}}},
    ))
    monkeypatch.setattr(run_baseline, "get_system", lambda *args: FakeSystem())
    monkeypatch.setattr(run_baseline, "set_seed", lambda: None)
    monkeypatch.setattr(run_baseline, "RESULTS", tmp_path)
    monkeypatch.setattr(run_baseline, "RUNS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_baseline.py", "--systems", "hybrid",
                                      "--output", str(output)])
    run_baseline.main()
    assert shared.read_text() == "existing team results"
    assert "hybrid" in output.read_text()

