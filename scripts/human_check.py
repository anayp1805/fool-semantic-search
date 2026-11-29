"""Human check of the NLI meaning filter (Person 3, phase 3).

    python scripts/human_check.py make     # writes the 100-item sheet + hidden key (seed 42)
    python scripts/human_check.py score    # after the sheet is labeled

The sheet (data/human_check/sheet.csv) mixes Attack 1 and Attack 2 items in random order and does not
say which attack, edit type or NLI verdict each item has, so the labels are blind. One annotator
answers one question per item in the `label` column: does the edited query mean the same as the original claim (yes / no)?
See data/human_check/labeling_guide.md. The verdicts live in data/human_check/key.csv.

The proposal asked for about 50 samples per attack labeled by two annotators. We used one annotator, so
agreement is reported between the annotator and the NLI filter, not between two people. The sample is
stratified so both NLI outcomes appear, which is needed to measure NLI vs. human agreement:
    Attack 1: 35 that passed NLI, 15 that failed
    Attack 2: 35 that passed NLI (kept), 15 that NLI dropped as "same meaning"

score writes results/human_check.csv with:
    Cohen's kappa and accuracy between the annotator and the NLI verdict
    for items NLI kept: % the annotator judged valid (A1: same meaning; A2: changed meaning)
    for items NLI dropped: % the annotator agreed they should be dropped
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
        w.writerow(["item", "original", "edited", "label", "notes"])
        for i, it in enumerate(items, 1):
            w.writerow([i, it["original"], it["edited"], "", ""])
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


def parse(v, item):
    v = v.strip().lower()
    if v in YES:
        return True
    if v in NO:
        return False
    sys.exit(f"item {item}: label is {v!r}; use yes or no")


def score():
    sheet = {r["item"]: r for r in csv.DictReader(open(SHEET, encoding="utf-8"))}
    key = {r["item"]: r for r in csv.DictReader(open(KEY, encoding="utf-8"))}
    missing = [i for i in key if not sheet[i]["label"].strip()]
    if missing:
        sys.exit(f"{len(missing)} items are not labeled yet (first: item {missing[0]})")
    rows = []
    for i, k in key.items():
        same = parse(sheet[i]["label"], i)
        a1 = k["attack"] == "attack1"
        passed = k["nli_pass"] == "True"
        # NLI verdict as "same meaning": A1 passes when same; A2 passes when the meaning changed
        rows.append({"attack": k["attack"], "nli_pass": passed, "human": same, "nli": passed == a1,
                     # human says the edit does its job (A1: same meaning, A2: changed meaning)
                     "human_valid": same if a1 else not same})

    def pct(xs):
        return round(sum(xs) / len(xs), 4) if xs else ""

    out = []
    for group in ["all", "attack1", "attack2"]:
        sub = [r for r in rows if group == "all" or r["attack"] == group]
        kept = [r for r in sub if r["nli_pass"]]
        dropped = [r for r in sub if not r["nli_pass"]]
        out.append({
            "group": group, "n": len(sub),
            "kappa_human_vs_nli": round(kappa([r["human"] for r in sub], [r["nli"] for r in sub]), 4),
            "accuracy_human_vs_nli": pct([r["human"] == r["nli"] for r in sub]),
            "n_nli_kept": len(kept), "nli_kept_judged_valid": pct([r["human_valid"] for r in kept]),
            "n_nli_dropped": len(dropped),
            "nli_dropped_judged_invalid": pct([not r["human_valid"] for r in dropped]),
        })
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
