"""Rerank saved top-100 candidates with BAAI/bge-reranker-base.

No first-stage retrieval is performed. Output rankings, checkpoints, and
per-condition comparison tables use separate names. Repeating a command resumes
completed queries when the queries, corpus, candidates, and model settings match.
"""
import argparse
import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.attacks import by_type, load_attack
from src.common import DATA, RESULTS, RUNS, get_device, load_scifact, set_seed
from src.evaluate import bootstrap_ci, evaluate, per_query_scores
from src.systems import doc_text

CHECKPOINT = "BAAI/bge-reranker-base"
CONDITIONS = ["clean", "attack1", "attack2", "rewrite_clean", "rewrite_attack1", "rewrite_attack2"]


def save_json(path, value):
    """Replace a checkpoint only after its entire replacement is written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False) as file:
        temporary_path = Path(file.name)
        json.dump(value, file)
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


class BGEReranker:
    def __init__(self, batch_size):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.batch_size = batch_size
        self.device = get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
        self.model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT)
        self.model.to(self.device).eval()

    def score(self, query, documents):
        scores = []
        for start in range(0, len(documents), self.batch_size):
            pairs = [[query, text] for text in documents[start:start + self.batch_size]]
            inputs = self.tokenizer(pairs, padding=True, truncation=True,
                                    max_length=512, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with self.torch.inference_mode():
                logits = self.model(**inputs).logits.reshape(-1)
            scores.extend(logits.float().cpu().tolist())
        return scores


def load_condition(condition, queries, qrels):
    if condition == "clean":
        selected = {qid: queries[qid] for qid in qrels}
        meta = {qid: {"qid": qid, "type": "clean"} for qid in selected}
        return selected, meta
    edited, meta = load_attack(DATA / f"{condition}.jsonl")
    meta = {qid: row for qid, row in meta.items() if row["qid"] in qrels}
    return {qid: edited[qid] for qid in meta}, meta


def select_candidates(queries, corpus, saved):
    selected = {}
    for qid in queries:
        if qid not in saved:
            raise ValueError(f"Saved first-stage run is missing query {qid}")
        hits = saved[qid][:100]
        ids = [doc_id for doc_id, _ in hits]
        if len(ids) != min(100, len(corpus)) or len(set(ids)) != len(ids):
            raise ValueError(f"Expected 100 distinct candidates for query {qid}")
        if any(doc_id not in corpus for doc_id in ids):
            raise ValueError(f"Candidate document absent from corpus for query {qid}")
        selected[qid] = hits
    return selected


def rerank_queries(queries, corpus, candidates, model, checkpoint_path, recompute=False):
    from tqdm.auto import tqdm

    digest = hashlib.sha256()
    for value in (CHECKPOINT, 512, queries, candidates, corpus):
        digest.update(json.dumps(value, sort_keys=True, ensure_ascii=True).encode("utf-8"))
    fingerprint = digest.hexdigest()
    run = {}
    if checkpoint_path.exists() and not recompute:
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Reranker inputs changed. Use --recompute to replace its checkpoint.")
        run = saved["run"]
        print(f"Resuming {len(run)}/{len(queries)} completed queries.", flush=True)

    pending = [qid for qid in queries if qid not in run]
    for number, qid in enumerate(tqdm(pending, desc="Reranking queries"), start=1):
        ids = [doc_id for doc_id, _ in candidates[qid]]
        documents = [doc_text(corpus[doc_id]) for doc_id in ids]
        scores = np.asarray(model.score(queries[qid], documents), dtype=float)
        if scores.shape != (len(ids),) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid reranker scores for {qid}")
        # Stable sorting preserves the first-stage order when scores tie.
        order = np.argsort(-scores, kind="stable")
        run[qid] = [(ids[i], float(scores[i])) for i in order]
        if number % 10 == 0:
            save_json(checkpoint_path, {"fingerprint": fingerprint, "run": run})
    save_json(checkpoint_path, {"fingerprint": fingerprint, "run": run})
    return {qid: run[qid] for qid in queries}


def comparison_rows(condition, source, before, after, meta, qrels):
    groups = {"all": list(meta)}
    groups.update({name: ids for name, ids in by_type(meta).items() if name != "all"})
    rows = []
    for group, ids in groups.items():
        # Existing SciFact evidence labels apply to stance edits, but not topic swaps.
        labeled = [qid for qid in ids if not meta[qid]["type"].startswith("topic")]
        labels = {qid: qrels[meta[qid]["qid"]] for qid in labeled}
        row = {"condition": condition, "source": source, "group": group,
               "n_edits": len(ids), "n_claims": len({meta[qid]["qid"] for qid in ids}),
               "n_labeled": len(labeled)}
        metrics_before = evaluate(before, labels)
        metrics_after = evaluate(after, labels)
        for metric in ("ndcg@10", "recall@100", "mrr@10"):
            row[f"before_{metric}"] = metrics_before[metric] if labeled else ""
            row[f"after_{metric}"] = metrics_after[metric] if labeled else ""
        before_pq = per_query_scores(before, labels)["ndcg@10"]
        after_pq = per_query_scores(after, labels)["ndcg@10"]
        gains = {}
        for qid in before_pq:
            gains.setdefault(meta[qid]["qid"], []).append(after_pq[qid] - before_pq[qid])
        values = [float(np.mean(value)) for value in gains.values()]
        mean, low, high = "", "", ""
        if len(values) >= 2:
            mean, low, high = bootstrap_ci(values)
        elif values:
            mean = values[0]
        row.update({"claim_mean_ndcg_gain": mean, "gain_ci_low": low, "gain_ci_high": high})
        overlaps = []
        for qid in ids:
            top = {doc_id for doc_id, _ in before[qid][:10]}
            reordered = {doc_id for doc_id, _ in after[qid][:10]}
            overlaps.append(len(top & reordered) / 10)
        row["top10_overlap_before_after"] = float(np.mean(overlaps))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="hybrid", help="saved first-stage system name")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["clean"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="smoke test; outputs go in separate folders")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.limit < 0:
        parser.error("batch-size must be positive and limit must be nonnegative")
    set_seed()
    corpus, original_queries, qrels = load_scifact()
    run_dir = RUNS / "reranker_smoke" if args.limit else RUNS
    result_dir = RESULTS / "reranker_smoke" if args.limit else RESULTS
    run_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    model = None
    for condition in args.conditions:
        queries, meta = load_condition(condition, original_queries, qrels["test"])
        if args.limit:
            queries = dict(list(queries.items())[:args.limit])
            meta = {qid: meta[qid] for qid in queries}
        if not queries:
            raise ValueError(f"No test queries found for {condition}")
        source_path = RUNS / f"{args.source}_{condition}.json"
        if not source_path.exists():
            raise FileNotFoundError(f"Missing {source_path}; run first-stage retrieval for this condition first.")
        saved = json.loads(source_path.read_text(encoding="utf-8"))
        candidates = select_candidates(queries, corpus, saved)
        print(f"{condition}: {len(queries)} queries, "
              f"{sum(len(hits) for hits in candidates.values())} query-document pairs", flush=True)
        if model is None:
            model = BGEReranker(args.batch_size)
        stem = f"{args.source}_reranked_{condition}"
        after = rerank_queries(queries, corpus, candidates, model,
                               run_dir / f"{stem}.checkpoint.json", args.recompute)
        save_json(run_dir / f"{stem}.json", after)
        rows = comparison_rows(condition, args.source, candidates, after, meta, qrels["test"])
        output = result_dir / f"reranker_{args.source}_{condition}.csv"
        with output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(rows[0], flush=True)
        print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
