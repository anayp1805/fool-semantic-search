# How Easily Can You Fool Semantic Search Without Changing Meaning? (CS 7650)

## Run it (Mac terminal)
    cd ~/Documents/Fall2026/NLP/fool-semantic-search
    bash run_all.sh

This sets up `.venv`, downloads SciFact + NevIR, runs the tests, then runs the clean baseline for BM25,
Contriever, E5-base-v2, BGE small/base/large. Results: `results/baseline.csv`. Rankings: `runs/<system>_clean.json`.

## How teammates plug in
    from src.common import load_scifact
    from src.systems import get_system          # get_system("bge-base", corpus).search({qid: text}, k=100)
    from src.evaluate import evaluate, topk_overlap, bootstrap_ci, paired_bootstrap
- A "run" is `{query_id: [(doc_id, score), ...]}` best first. Save runs as JSON in `runs/` named `<system>_<condition>.json`.
- Attack files (Person 3 and 4): save as `data/attack1.jsonl` / `data/attack2.jsonl`, one line per query:
  `{"qid": <original SciFact query id>, "query": <new text>, "type": <edit type>}`
- SciFact test = 300 claims (`qrels["test"]`). Train claims (`qrels["train"]`) are for tuning hybrid alpha.

## Notes
- BM25 uses k1=0.9, b=0.4. It uses Pyserini if Java 21+ works, otherwise bm25s. The `backend` column in the results says which.
- Dense models use cosine similarity on normalized embeddings, except Contriever, which uses a dot product
  on unnormalized embeddings as in its paper. Max length 512.
- Seed is 42 (`src/common.py`).

## Final deliverable
`final_project.ipynb` is the single notebook for the final report. It loads saved rankings from `runs/`
(set `RUN_EXPENSIVE = True` to recompute). Sections have owners marked TODO. Edit types: Attack 1 types are free text
(e.g. `lexical`, `syntactic`, `both`); Attack 2 types must start with `stance` or `topic`.

## Push to GitHub
    bash push.sh https://github.com/<user>/<repo>.git

## Attack and rewrite results
    python scripts/run_attacks.py
Runs every system on whichever of `data/attack1.jsonl`, `data/attack2.jsonl`, `data/rewrite_clean.jsonl`,
`data/rewrite_attack1.jsonl`, `data/rewrite_attack2.jsonl` exist. Saves rankings to `runs/` and tables to
`results/attack_scores.csv`, `results/baseline_ci.csv`, `results/baseline_pairs.csv`.
Topic edits get only top-10 overlap (their relevance labels no longer hold). Confidence intervals are per claim.
