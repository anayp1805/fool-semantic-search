"""Clean baseline: original SciFact test claims through every system.
Saves rankings to runs/<system>_clean.json and a table to results/baseline.csv."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import RESULTS, RUNS, load_scifact, set_seed  # noqa: E402
from src.evaluate import evaluate  # noqa: E402
from src.systems import ALL_SYSTEMS, get_system  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=ALL_SYSTEMS)
    ap.add_argument("--bm25-backend", default="auto", choices=["auto", "pyserini", "bm25s"])
    ap.add_argument("--limit", type=int, default=0, help="debug: use only the first N test claims")
    ap.add_argument("--output", type=Path, default=RESULTS / "baseline.csv")
    args = ap.parse_args()

    set_seed()
    corpus, queries, qrels = load_scifact()
    test_ids = [q for q in qrels["test"] if q in queries]
    if args.limit:
        test_ids = test_ids[: args.limit]
    test_queries = {q: queries[q] for q in test_ids}
    test_qrels = {q: qrels["test"][q] for q in test_ids}
    print(f"{len(corpus)} docs, {len(test_queries)} test claims", flush=True)

    RUNS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.systems:
        t = time.time()
        system = get_system(name, corpus, args.bm25_backend)
        run = system.search(test_queries, k=100)
        with open(RUNS / f"{name}_clean.json", "w") as f:
            json.dump(run, f)
        s = evaluate(run, test_qrels)
        rows.append({"system": name, "backend": getattr(system, "backend", "sentence-transformers"),
                     "ndcg@10": round(s["ndcg@10"], 4), "recall@100": round(s["recall@100"], 4),
                     "mrr@10": round(s["mrr@10"], 4), "seconds": round(time.time() - t)})
        print(rows[-1], flush=True)
        with open(args.output, "w", newline="", encoding="utf-8") as f:  # rewritten each time: partial results survive
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
