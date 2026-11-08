import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import attacks  # noqa: E402


def test_summarize_and_overlap(tmp_path):
    f = tmp_path / "a.jsonl"
    f.write_text("\n".join(json.dumps(d) for d in [
        {"qid": "q1", "query": "edited one", "type": "lexical"},
        {"qid": "q1", "query": "edited two", "type": "syntactic"},
    ]))
    queries, meta = attacks.load_attack(f)
    assert list(queries) == ["q1__0", "q1__1"]
    qrels = {"q1": {"d1": 1}}
    clean = {"q1": [("d1", 2.0), ("d2", 1.0)]}
    run = {"q1__0": [("d1", 2.0), ("d2", 1.0)], "q1__1": [("d2", 2.0), ("d1", 1.0)]}
    s = attacks.summarize(run, meta, qrels, clean)
    assert s["lexical"]["ndcg@10_drop"] == 0
    assert math.isclose(s["syntactic"]["ndcg@10_drop"], 1 - 1 / math.log2(3))
    assert s["all"]["n"] == 2
    assert attacks.overlap_only(run, meta, clean)["all"] == 0.2
