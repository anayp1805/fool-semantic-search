"""Tune BM25 + BGE-base on SciFact train, then evaluate weighted and RRF fusion on test."""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import RESULTS, RUNS, SEED, load_scifact, set_seed
from src.evaluate import evaluate
from src.hybrid import CONFIG_PATH, HybridSystem, fuse_rrf, fuse_weighted


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    set_seed()
    corpus, queries, qrels = load_scifact()
    if set(qrels["train"]) & set(qrels["test"]):
        raise ValueError("Train and test query IDs overlap")
    RESULTS.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    train_queries = {qid: queries[qid] for qid in qrels["train"]}
    test_queries = {qid: queries[qid] for qid in qrels["test"]}
    # Explicit initial settings allow tuning before a config has been saved.
    system = HybridSystem(corpus, alpha=0.5, bm25_backend="bm25s")
    print(f"{len(corpus)} docs, {len(train_queries)} train claims, "
          f"{len(test_queries)} test claims", flush=True)
    print("Computing train component scores...", flush=True)
    qids, lexical, dense = system.component_scores(train_queries)
    tuning_rows = []
    for step in range(11):
        alpha = step / 10
        run = fuse_weighted(qids, system.doc_ids, lexical, dense, alpha)
        metrics = evaluate(run, qrels["train"])
        row = {"alpha": alpha, **metrics}
        tuning_rows.append(row)
        print(f"Train alpha={alpha:.1f}: nDCG@10={metrics['ndcg@10']:.4f}", flush=True)
    # On tied train nDCG, choose the smaller alpha (more dense weight).
    best = max(tuning_rows, key=lambda row: row["ndcg@10"])
    alpha = best["alpha"]
    write_csv(RESULTS / "hybrid_tuning.csv", tuning_rows)
    config = {
        "alpha": alpha,
        "alpha_definition": "BM25 weight; dense weight is 1-alpha",
        "dense_system": "bge-base",
        "bm25_backend": "bm25s",
        "normalization": "per-query min-max over full corpus",
        "tuning_split": "train",
        "selection_metric": "ndcg@10",
        "alpha_grid": [step / 10 for step in range(11)],
        "tie_break": "smallest alpha",
        "rrf_constant": 60,
        "rrf_component_depth": 100,
        "seed": SEED,
    }
    print(f"Selected alpha={alpha:.1f} using train only. Evaluating test...", flush=True)
    qids, lexical, dense = system.component_scores(test_queries)
    runs = {
        "hybrid": fuse_weighted(qids, system.doc_ids, lexical, dense, alpha),
        "rrf": fuse_rrf(qids, system.doc_ids, lexical, dense),
    }
    rows = []
    for name, run in runs.items():
        (RUNS / f"{name}_clean.json").write_text(json.dumps(run), encoding="utf-8")
        row = {"system": name, "backend": system.backend,
               "alpha": alpha if name == "hybrid" else "", **evaluate(run, qrels["test"])}
        rows.append(row)
        print(row, flush=True)
    write_csv(RESULTS / "hybrid_baseline.csv", rows)
    temporary_path = CONFIG_PATH.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    temporary_path.replace(CONFIG_PATH)
    print("Saved hybrid_tuning.csv, hybrid_baseline.csv, hybrid_config.json and clean runs.", flush=True)


if __name__ == "__main__":
    main()
