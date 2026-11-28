"""Runs every system on the attack files and the query-rewrite files, then saves:

  runs/<system>_<condition>.json      rankings (top 100)
  results/attack_scores.csv           one row per condition x system x edit type
  results/baseline_ci.csv             clean nDCG@10 with 95% bootstrap confidence intervals
  results/baseline_pairs.csv          paired bootstrap tests between every two systems (clean)

Conditions (each is used only if its file exists in data/):
  attack1          data/attack1.jsonl          same meaning, different words
  attack1_pilot    data/attack1_pilot.jsonl    20-claim Attack 1 pilot (used until the full file exists)
  attack2          data/attack2.jsonl          same words, different meaning
  rewrite_clean    data/rewrite_clean.jsonl    clean claims after query rewriting
  rewrite_attack1  data/rewrite_attack1.jsonl  Attack 1 after query rewriting
  rewrite_attack2  data/rewrite_attack2.jsonl  Attack 2 after query rewriting

Relevance labels still hold for Attack 1, stance edits and rewritten clean claims, so those rows get
nDCG@10, Recall@100, MRR@10 and the nDCG@10 drop from the clean run.

"Same pipeline" columns compare an edited query with its original claim run through the same pipeline:
  attack1 / attack2                  edited query  vs  original claim          (no rewriting on either side)
  rewrite_attack1 / rewrite_attack2  rewritten edit vs rewritten original claim (rewriting on both sides)
This isolates the effect of the edit itself. Comparing a rewritten edit with the un-rewritten clean run
would mix the edit's effect with the reshuffling that rewriting causes on its own. Topic edits change which documents
are relevant, so they only get top-10 overlap with the clean run. Confidence intervals are computed per
original claim (edits of the same claim are averaged first), so several edits of one claim are not
counted as independent samples.
"""
import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import attacks  # noqa: E402
from src.common import DATA, RESULTS, RUNS, load_scifact, set_seed  # noqa: E402
from src.evaluate import bootstrap_ci, evaluate, paired_bootstrap, per_query_scores  # noqa: E402
from src.systems import ALL_SYSTEMS, get_system  # noqa: E402

CONDITIONS = ["attack1", "attack1_pilot", "attack2", "rewrite_clean", "rewrite_attack1", "rewrite_attack2"]


def labels_hold(edit_type):
    """True when the original SciFact labels still apply to the edited query."""
    return not edit_type.startswith("topic")


def load_run(path):
    return {q: [tuple(x) for x in v] for q, v in json.load(open(path)).items()}


def get_run(systems, name, corpus, condition, queries, recompute):
    path = RUNS / f"{name}_{condition}.json"
    if path.exists() and not recompute:
        return load_run(path)
    if name not in systems:
        systems[name] = get_system(name, corpus)
    run = systems[name].search(queries, k=100)
    with open(path, "w") as f:
        json.dump(run, f)
    return run


def claim_ci(values_by_aid, meta):
    """Average the per-edit values of each original claim, then bootstrap over claims."""
    by_claim = {}
    for aid, v in values_by_aid.items():
        by_claim.setdefault(meta[aid]["qid"], []).append(v)
    vals = [sum(v) / len(v) for v in by_claim.values()]
    if len(vals) < 2:
        return (vals[0] if vals else float("nan")), float("nan"), float("nan"), len(vals)
    mean, lo, hi = bootstrap_ci(vals)
    return mean, lo, hi, len(vals)


def top10_overlap_per_edit(run, meta, clean_run):
    out = {}
    for aid in meta:
        q = meta[aid]["qid"]
        if aid in run and q in clean_run:
            a = {d for d, _ in run[aid][:10]}
            b = {d for d, _ in clean_run[q][:10]}
            out[aid] = len(a & b) / 10
    return out


def r4(x):
    return "" if x is None or x != x else round(x, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=ALL_SYSTEMS)
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS)
    ap.add_argument("--recompute", action="store_true", help="ignore saved runs and search again")
    args = ap.parse_args()

    set_seed()
    corpus, queries, qrels = load_scifact()
    test_ids = [q for q in qrels["test"] if q in queries]
    test_queries = {q: queries[q] for q in test_ids}
    test_qrels = {q: qrels["test"][q] for q in test_ids}
    RUNS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    systems = {}

    # ---- clean runs, confidence intervals, paired tests ----
    clean, clean_pq = {}, {}
    ci_rows = []
    for name in args.systems:
        clean[name] = get_run(systems, name, corpus, "clean", test_queries, False)
        clean_pq[name] = per_query_scores(clean[name], test_qrels)
        s = evaluate(clean[name], test_qrels)
        mean, lo, hi = bootstrap_ci(clean_pq[name]["ndcg@10"].values())
        ci_rows.append({"system": name, "ndcg@10": r4(mean), "ci_low": r4(lo), "ci_high": r4(hi),
                        "recall@100": r4(s["recall@100"]), "mrr@10": r4(s["mrr@10"])})
    with open(RESULTS / "baseline_ci.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ci_rows[0]))
        w.writeheader()
        w.writerows(ci_rows)
    pair_rows = []
    for a, b in itertools.combinations(args.systems, 2):
        d, lo, hi, p = paired_bootstrap(clean_pq[a]["ndcg@10"], clean_pq[b]["ndcg@10"])
        pair_rows.append({"system_a": a, "system_b": b, "ndcg@10_diff_a_minus_b": r4(d),
                          "ci_low": r4(lo), "ci_high": r4(hi), "p_value": r4(p)})
    if pair_rows:
        with open(RESULTS / "baseline_pairs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pair_rows[0]))
            w.writeheader()
            w.writerows(pair_rows)
    print("saved results/baseline_ci.csv and results/baseline_pairs.csv", flush=True)

    # ---- attack and rewrite conditions ----
    rows = []
    rw_clean, rw_clean_ndcg = {}, {}  # system -> {claim id: ranking / nDCG@10} for rewritten clean claims
    for cond in args.conditions:
        path = DATA / f"{cond}.jsonl"
        if cond == "attack1_pilot" and (DATA / "attack1.jsonl").exists():
            print("skip attack1_pilot: the full attack1.jsonl is available", flush=True)
            continue
        if not path.exists():
            print(f"skip {cond}: {path.name} not found", flush=True)
            continue
        aq, meta = attacks.load_attack(path)
        meta = {a: m for a, m in meta.items() if m["qid"] in test_qrels}
        aq = {a: aq[a] for a in meta}
        print(f"{cond}: {len(aq)} queries from {len({m['qid'] for m in meta.values()})} claims", flush=True)
        groups = {"all": list(meta)}
        groups.update(attacks.by_type(meta))
        for name in args.systems:
            run = get_run(systems, name, corpus, cond, aq, args.recompute)
            ov = top10_overlap_per_edit(run, meta, clean[name])
            if cond == "rewrite_clean":
                rw_clean[name] = {meta[a]["qid"]: run[a] for a in meta}
                rw_clean_ndcg[name] = per_query_scores(rw_clean[name], test_qrels)["ndcg@10"]
            if cond.startswith("attack"):
                ref_run, ref_ndcg = clean[name], clean_pq[name]["ndcg@10"]
            elif cond.startswith("rewrite_attack") and name in rw_clean:
                ref_run, ref_ndcg = rw_clean[name], rw_clean_ndcg[name]
            else:
                ref_run, ref_ndcg = None, None
            ov_sp = top10_overlap_per_edit(run, meta, ref_run) if ref_run else {}
            for group, ids in groups.items():
                lab_ids = [a for a in ids if labels_hold(meta[a]["type"])]
                row = {"condition": cond, "system": name, "group": group, "n_edits": len(ids),
                       "n_claims": len({meta[a]["qid"] for a in ids})}
                if lab_ids:
                    sub_q = {a: test_qrels[meta[a]["qid"]] for a in lab_ids}
                    pq = per_query_scores({a: run[a] for a in lab_ids}, sub_q)
                    s = {m: sum(v.values()) / len(v) for m, v in pq.items()}
                    drop = {a: clean_pq[name]["ndcg@10"][meta[a]["qid"]] - pq["ndcg@10"][a] for a in lab_ids}
                    d_mean, d_lo, d_hi, _ = claim_ci(drop, meta)
                    if ref_ndcg is not None:
                        drop_sp = {a: ref_ndcg[meta[a]["qid"]] - pq["ndcg@10"][a] for a in lab_ids
                                   if meta[a]["qid"] in ref_ndcg}
                        sp = claim_ci(drop_sp, meta)[:3]
                    else:
                        sp = ("", "", "")
                    row.update({"n_labeled": len(lab_ids), "ndcg@10": r4(s["ndcg@10"]),
                                "recall@100": r4(s["recall@100"]), "mrr@10": r4(s["mrr@10"]),
                                "ndcg@10_drop": r4(d_mean), "drop_ci_low": r4(d_lo), "drop_ci_high": r4(d_hi),
                                "ndcg@10_drop_same_pipeline": r4(sp[0]) if sp[0] != "" else "",
                                "drop_sp_ci_low": r4(sp[1]) if sp[1] != "" else "",
                                "drop_sp_ci_high": r4(sp[2]) if sp[2] != "" else ""})
                else:
                    row.update({"n_labeled": 0, "ndcg@10": "", "recall@100": "", "mrr@10": "",
                                "ndcg@10_drop": "", "drop_ci_low": "", "drop_ci_high": "",
                                "ndcg@10_drop_same_pipeline": "", "drop_sp_ci_low": "", "drop_sp_ci_high": ""})
                o_mean, o_lo, o_hi, _ = claim_ci({a: ov[a] for a in ids if a in ov}, meta)
                row.update({"top10_overlap": r4(o_mean), "overlap_ci_low": r4(o_lo), "overlap_ci_high": r4(o_hi)})
                sp_vals = {a: ov_sp[a] for a in ids if a in ov_sp}
                if sp_vals:
                    m, lo, hi, _ = claim_ci(sp_vals, meta)
                    row.update({"top10_overlap_same_pipeline": r4(m), "overlap_sp_ci_low": r4(lo),
                                "overlap_sp_ci_high": r4(hi)})
                else:
                    row.update({"top10_overlap_same_pipeline": "", "overlap_sp_ci_low": "", "overlap_sp_ci_high": ""})
                rows.append(row)
            print(f"  {name}: done", flush=True)
        with open(RESULTS / "attack_scores.csv", "w", newline="") as f:  # rewritten each time
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("saved results/attack_scores.csv" if rows else "no attack files found", flush=True)


if __name__ == "__main__":
    main()
