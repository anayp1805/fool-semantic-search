import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.systems import BM25System  # noqa: E402


def test_bm25s_finds_the_right_doc():
    corpus = {
        "d1": {"title": "Statins", "text": "Statins lower cholesterol and reduce heart disease risk."},
        "d2": {"title": "Apples", "text": "Apples are a fruit grown in orchards."},
        "d3": {"title": "Rivers", "text": "Rivers flow to the sea."},
    }
    run = BM25System(corpus, backend="bm25s").search({"q1": "do statins reduce cholesterol"}, k=3)
    assert run["q1"][0][0] == "d1"
    assert len(run["q1"]) == 3
