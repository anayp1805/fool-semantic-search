import random

from src.common import SEED, load_scifact, set_seed
from src.evaluate import evaluate
from src.systems import get_system

set_seed()
rng = random.Random(SEED)
corpus, queries, qrels = load_scifact()

query_ids = rng.sample(sorted(qrels["test"]), 30)
subset_queries = {qid: queries[qid] for qid in query_ids}
subset_qrels = {qid: qrels["test"][qid] for qid in query_ids}

judged_ids = {doc_id for labels in subset_qrels.values() for doc_id in labels}
other_ids = sorted(corpus.keys() - judged_ids)
sampled_ids = rng.sample(other_ids, max(0, 300 - len(judged_ids)))
subset_corpus = {
    doc_id: corpus[doc_id] for doc_id in sorted(judged_ids.union(sampled_ids))
}

print(f"SciFact subset: {len(subset_queries)} claims, {len(subset_corpus)} docs", flush=True)
run = get_system("splade++", subset_corpus).search(subset_queries, k=100)
metrics = evaluate(run, subset_qrels)

for metric in ("ndcg@10", "recall@100", "mrr@10"):
    print(f"{metric}: {metrics[metric]:.4f}")