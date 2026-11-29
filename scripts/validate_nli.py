"""NLI meaning check for Attack 1 (Person 3, phase 2).

A paraphrase is kept only if the original claim and the paraphrase entail each other in both
directions and both or neither contain a negation word. Uses the same NLI model as the Attack 2 filter
and the query-rewriting check (MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli).

Input:   data/attack1_candidates.jsonl   (the edits that passed the Jaccard filter, pass_jaccard = true)
Outputs: data/attack1_nli.jsonl          every candidate with its NLI labels and pass/fail (cache)
         data/attack1.jsonl              only the edits that pass (the attack file everyone uses)
         results/attack1_drop_counts.csv fills the failed_nli and final columns

Attack 1 ids are "<qid>__<line number>", so dropping lines renumbers them. With --remap, saved
runs/<system>_attack1.json files are re-keyed to the new numbering (and dropped edits removed), and
data/rewrite_attack1.jsonl is filtered to the same edits, so nothing has to be searched again.

    python scripts/validate_nli.py --remap          # first run on the 661 Jaccard-filtered edits
    python scripts/validate_nli.py                  # later runs (NLI results are cached)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.common import DATA, RESULTS, RUNS, load_scifact, set_seed  # noqa: E402
from rewrite_queries import DEFAULT_NLI, negation_ok  # noqa: E402

CANDIDATES = DATA / "attack1_candidates.jsonl"
CACHE = DATA / "attack1_nli.jsonl"
ATTACK = DATA / "attack1.jsonl"
REWRITE = DATA / "rewrite_attack1.jsonl"
COUNTS = RESULTS / "attack1_drop_counts.csv"
OUT_FIELDS = ["qid", "query", "type", "jaccard"]


def key(r):
    return (str(r["qid"]), r["type"], r["query"])


def read_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


class NLI:
    def __init__(self, name, device):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        self.labels = {i: l.lower() for i, l in self.model.config.id2label.items()}
        self.ent = next(i for i, l in self.labels.items() if l.startswith("entail"))

    def predict(self, premises, hypotheses, bs=16):
        out = []
        for i in range(0, len(premises), bs):
            with self.torch.no_grad():
                enc = self.tok(premises[i:i + bs], hypotheses[i:i + bs], return_tensors="pt",
                               padding=True, truncation=True).to(self.device)
                probs = self.model(**enc).logits.softmax(-1).float().cpu()
            for p in probs:
                out.append((self.labels[int(p.argmax())], round(float(p[self.ent]), 4)))
        return out


def check(cands, claims, model_name, device):
    cached = {key(r): r for r in read_jsonl(CACHE) if r.get("nli_model") == model_name}
    todo = [c for c in cands if key(c) not in cached]
    if todo:
        print(f"NLI on {len(todo)} edits ({len(cands) - len(todo)} cached), device={device}", flush=True)
        nli = NLI(model_name, device)
        orig = [claims[str(c["qid"])] for c in todo]
        edit = [c["query"] for c in todo]
        fwd = nli.predict(orig, edit)
        bwd = nli.predict(edit, orig)
        for c, o, (fl, fp), (bl, bp) in zip(todo, orig, fwd, bwd):
            neg = negation_ok(o, c["query"])
            cached[key(c)] = {
                "qid": str(c["qid"]), "type": c["type"], "query": c["query"], "original": o,
                "jaccard": c["jaccard"], "nli_forward": fl, "nli_backward": bl,
                "p_entail_forward": fp, "p_entail_backward": bp, "negation_ok": neg,
                "pass_nli": fl.startswith("entail") and bl.startswith("entail") and neg,
                "nli_model": model_name}
    results = [cached[key(c)] for c in cands]
    write_jsonl(CACHE, results)
    return results


def update_counts(results):
    rows = list(csv.DictReader(open(COUNTS)))
    for row in rows:
        sub = [r for r in results if row["type"] == "all" or r["type"] == row["type"]]
        row["failed_nli"] = sum(not r["pass_nli"] for r in sub)
        row["final"] = sum(r["pass_nli"] for r in sub)
    with open(COUNTS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def remap(old_rows, new_rows):
    """Re-key saved Attack 1 runs and filter rewrite_attack1.jsonl to the new attack file."""
    new_id = {key(r): f"{r['qid']}__{i}" for i, r in enumerate(new_rows)}
    old_to_new = {f"{r['qid']}__{i}": new_id[key(r)] for i, r in enumerate(old_rows) if key(r) in new_id}
    for path in sorted(RUNS.glob("*_attack1.json")):
        if path.name.startswith("rewrite_") or "_rewrite_" in path.name:
            continue
        run = json.load(open(path))
        if set(run) != {f"{r['qid']}__{i}" for i, r in enumerate(old_rows)}:
            sys.exit(f"{path.name} does not match the current {ATTACK.name}; run without --remap "
                     "and recompute it with scripts/run_attacks.py --recompute")
        json.dump({old_to_new[a]: v for a, v in run.items() if a in old_to_new}, open(path, "w"))
        print(f"  re-keyed {path.name}: {len(run)} -> {len(old_to_new)} edits")
    rw = read_jsonl(REWRITE)
    if rw:
        if len(rw) != len(old_rows) or any(a.get("input_query") != b["query"] for a, b in zip(rw, old_rows)):
            sys.exit(f"{REWRITE.name} is not line-aligned with {ATTACK.name}; filter it by hand")
        keep = [a for a, b in zip(rw, old_rows) if key(b) in new_id]
        write_jsonl(REWRITE, keep)
        print(f"  filtered {REWRITE.name}: {len(rw)} -> {len(keep)} lines")
    stale = list(RUNS.glob("*_rewrite_attack1.json"))
    if stale:
        print("  NOTE: these rewrite_attack1 runs use the old numbering, delete and recompute them:",
              ", ".join(p.name for p in stale))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nli-model", default=DEFAULT_NLI)
    ap.add_argument("--device", default="cpu", help="cpu (default; MPS crashes on some Macs) or cuda")
    ap.add_argument("--remap", action="store_true",
                    help="re-key runs/*_attack1.json and filter data/rewrite_attack1.jsonl to the new file")
    args = ap.parse_args()
    set_seed()

    _, queries, _ = load_scifact()
    cands = [c for c in read_jsonl(CANDIDATES) if c.get("pass_jaccard")]
    results = check(cands, queries, args.nli_model, args.device)
    passed = {key(r) for r in results if r["pass_nli"]}
    new_rows = [{f: c[f] for f in OUT_FIELDS} for c in cands if key(c) in passed]
    old_rows = read_jsonl(ATTACK)

    if args.remap:
        remap(old_rows, new_rows)
    elif old_rows and [key(r) for r in old_rows] != [key(r) for r in new_rows]:
        print("NOTE: attack1.jsonl changed; saved runs/*_attack1.json are now stale. "
              "Use --remap, or recompute with scripts/run_attacks.py --recompute.")
    write_jsonl(ATTACK, new_rows)

    print(f"\nsaved {CACHE.relative_to(DATA.parent)}, {ATTACK.relative_to(DATA.parent)} ({len(new_rows)} edits)")
    print(f"{'type':<10}{'in':>6}{'fwd!=ent':>10}{'bwd!=ent':>10}{'negation':>10}{'failed':>8}{'kept':>6}")
    for t in ["lexical", "syntactic", "both", "all"]:
        sub = [r for r in results if t == "all" or r["type"] == t]
        print(f"{t:<10}{len(sub):>6}"
              f"{sum(not r['nli_forward'].startswith('entail') for r in sub):>10}"
              f"{sum(not r['nli_backward'].startswith('entail') for r in sub):>10}"
              f"{sum(not r['negation_ok'] for r in sub):>10}"
              f"{sum(not r['pass_nli'] for r in sub):>8}{sum(r['pass_nli'] for r in sub):>6}")
    update_counts(results)
    print(f"updated {COUNTS.relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
