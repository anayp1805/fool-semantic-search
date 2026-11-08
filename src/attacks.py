"""Helpers for running attack files through any system.

Attack file (JSONL), one line per edited query:
    {"qid": "<original SciFact query id>", "query": "<new text>", "type": "<edit type>"}
Attack 2 types must start with "stance" (relevant docs stay the same) or "topic" (relevant docs change).
Each line gets its own id: "<qid>__<line number>".
"""
import json

from .evaluate import evaluate, topk_overlap


def load_attack(path):
    queries, meta = {}, {}
    with open(path, encoding="utf-8") as f:
        n = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            aid = f"{d['qid']}__{n}"
            queries[aid] = d["query"]
            meta[aid] = {"qid": d["qid"], "type": d.get("type", "")}
            n += 1
    return queries, meta


def subset(d, ids):
    return {k: d[k] for k in ids if k in d}


def by_type(meta):
    out = {}
    for aid, m in meta.items():
        out.setdefault(m["type"], []).append(aid)
    return out


def summarize(run, meta, qrels, clean_run):
    """Scores of an attack run against the ORIGINAL claims' relevance labels (valid for Attack 1 and
    stance edits). Per edit type and overall. Includes the drop from the clean run on the same claims
    and how many of the top 10 documents stayed the same."""
    groups = {"all": list(meta)}
    groups.update(by_type(meta))
    rows = {}
    for name, ids in groups.items():
        orig = {meta[a]["qid"] for a in ids if meta[a]["qid"] in qrels}
        sub_q = {a: qrels[meta[a]["qid"]] for a in ids if meta[a]["qid"] in qrels}
        s = evaluate(subset(run, ids), sub_q)
        c = evaluate(subset(clean_run, orig), subset(qrels, orig))
        s["ndcg@10_drop"] = c["ndcg@10"] - s["ndcg@10"]
        s["recall@100_drop"] = c["recall@100"] - s["recall@100"]
        s["top10_overlap_with_clean"] = overlap_only(run, {a: meta[a] for a in ids}, clean_run)["all"]
        s["n"] = len(sub_q)
        rows[name] = s
    return rows


def overlap_only(run, meta, clean_run):
    """How many of the top 10 documents stay the same after the edit (needs no relevance labels).
    Use this for topic edits, where the old labels no longer apply."""
    groups = {"all": list(meta)}
    groups.update(by_type(meta))
    out = {}
    for name, ids in groups.items():
        a = {x: run[x] for x in ids if x in run}
        b = {x: clean_run[meta[x]["qid"]] for x in ids if x in run and meta[x]["qid"] in clean_run}
        out[name] = topk_overlap(a, b, 10)
    return out
