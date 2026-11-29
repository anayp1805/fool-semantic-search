"""Human check of the NLI meaning filter (Person 3, phase 3).

    python scripts/human_check.py make     # writes the 100-item sheet + hidden key (seed 42)
    python scripts/human_check.py score    # after two people fill in the sheet

The sheet (data/human_check/sheet.csv) mixes Attack 1 and Attack 2 items in random order and does not
say which attack, edit type or NLI verdict each item has, so the labels are blind. Each annotator
answers one question per item: does the edited query mean the same as the original claim (yes / no)?
See data/human_check/labeling_guide.md. The verdicts live in data/human_check/key.csv.

The proposal asks for about 50 samples per attack, two annotators, agreement reported. The sample is
stratified so both NLI outcomes appear, which is needed to measure NLI vs. human agreement:
    Attack 1: 35 that passed NLI, 15 that failed
    Attack 2: 35 that passed NLI (kept), 15 that NLI dropped as "same meaning"

score writes results/human_check.csv with:
    Cohen's kappa between the two annotators (the main number for the report)
    each annotator's kappa and accuracy against the NLI verdict
    for items NLI kept: % both annotators judged valid (A1: same meaning; A2: changed meaning)
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import DATA, RESULTS, SEED  # noqa: E402

DIR = DATA / "human_check"
SHEET, KEY = DIR / "sheet.csv", DIR / "key.csv"
PLAN = [("attack1", True, 35), ("attack1", False, 15), ("attack2", True, 35), ("attack2", False, 15)]
YES, NO = {"y", "yes", "1", "same"}, {"n", "no", "0", "different"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pools():
    a1 = read_jsonl(DATA / "attack1_nli.jsonl")
    a2_kept = read_jsonl(DATA / "attack2.jsonl")
    a2_nli_drop = [r for r in read_jsonl(DATA / "attack2_dropped.jsonl") if r["reason"].startswith("NLI")]
    item = lambda r, attack, passed: {"attack": attack, "qid": str(r["qid"]), "type": r["type"],
                                      "original": r["original"], "edited": r["query"], "nli_pass": passed}
    return {("attack1", True): [item(r, "attack1", True) for r in a1 if r["pass_nli"]],
            ("attack1", False): [item(r, "attack1", False) for r in a1 if not r["pass_nli"]],
            ("attack2", True): [item(r, "attack2", True) for r in a2_kept],
            ("attack2", False): [item(r, "attack2", False) for r in a2_nli_drop]}


def make(force):
    if SHEET.exists() and not force:
        sys.exit(f"{SHEET} already exists (it may have labels in it). Use --force to overwrite.")
    rng = random.Random(SEED)
    p = pools()
    items = []
    for attack, passed, n in PLAN:
        items += rng.sample(p[(attack, passed)], n)
    rng.shuffle(items)
    DIR.mkdir(parents=True, exist_ok=True)
    with open(SHEET, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "original", "edited", "annotator_1", "annotator_2", "notes"])
        for i, it in enumerate(items, 1):
            w.writerow([i, it["original"], it["edited"], "", "", ""])
    with open(KEY, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item", "attack", "qid", "type", "nli_pass"])
        w.writeheader()
        for i, it in enumerate(items, 1):
            w.writerow({"item": i, **{k: it[k] for k in ["attack", "qid", "type", "nli_pass"]}})
    print(f"wrote {SHEET.relative_to(DATA.parent)} and {KEY.relative_to(DATA.parent)} ({len(items)} items)")


def kappa(a, b):
    """Cohen's kappa for two lists of booleans."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def parse(v, item, who):
    v = v.strip().lower()
    if v in YES:
        return True
    if v in NO:
        return False
    sys.exit(f"item {item}: {who} is {v!r}; use yes or no")


def score():
    sheet = {r["item"]: r for r in csv.DictReader(open(SHEET, encoding="utf-8"))}
    key = {r["item"]: r for r in csv.DictReader(open(KEY, encoding="utf-8"))}
    rows = []
    for i, k in key.items():
        s = sheet[i]
        if not s["annotator_1"].strip() or not s["annotator_2"].strip():
            sys.exit(f"item {i} is not labeled by both annotators yet")
        same1, same2 = parse(s["annotator_1"], i, "annotator_1"), parse(s["annotator_2"], i, "annotator_2")
        # NLI verdict as "same meaning": A1 passes when same; A2 passes when the meaning changed
        nli_same = (k["nli_pass"] == "True") == (k["attack"] == "attack1")
        rows.append({"attack": k["attack"], "nli_pass": k["nli_pass"] == "True",
                     "a1": same1, "a2": same2, "nli": nli_same})

    out = []

    def add(group, sub):
        valid = lambda r, x: x if r["attack"] == "attack1" else not x  # human says the edit does its job
        kept = [r for r in sub if r["nli_pass"]]
        out.append({
            "group": group, "n": len(sub),
            "raw_agreement": round(sum(r["a1"] == r["a2"] for r in sub) / len(sub), 4),
            "kappa_annotators": round(kappa([r["a1"] for r in sub], [r["a2"] for r in sub]), 4),
            "kappa_ann1_vs_nli": round(kappa([r["a1"] for r in sub], [r["nli"] for r in sub]), 4),
            "kappa_ann2_vs_nli": round(kappa([r["a2"] for r in sub], [r["nli"] for r in sub]), 4),
            "acc_ann1_vs_nli": round(sum(r["a1"] == r["nli"] for r in sub) / len(sub), 4),
            "acc_ann2_vs_nli": round(sum(r["a2"] == r["nli"] for r in sub) / len(sub), 4),
            "n_nli_kept": len(kept),
            "nli_kept_valid_both": round(sum(valid(r, r["a1"]) and valid(r, r["a2"]) for r in kept)
                                         / len(kept), 4) if kept else "",
        })

    add("all", rows)
    for a in ["attack1", "attack2"]:
        add(a, [r for r in rows if r["attack"] == a])
    with open(RESULTS / "human_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)
    print("saved results/human_check.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["make", "score"])
    ap.add_argument("--force", action="store_true", help="overwrite an existing sheet")
    args = ap.parse_args()
    make(args.force) if args.step == "make" else score()


if __name__ == "__main__":
    main()
