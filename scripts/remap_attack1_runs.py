"""Moves saved Attack 1 runs from the old 661-edit file to the final 591-edit file.

The NLI check (data/attack1_nli.jsonl) kept 591 of the 661 paraphrases in the same order, and
data/rewrite_attack1.jsonl keeps the matching 591 rewrites. Runs made before the check use ids
"<qid>__<old line>"; this script keeps only the passing edits and renumbers them "<qid>__<new line>",
so they line up with data/attack1.jsonl and data/rewrite_attack1.jsonl. No search is run again.

    python scripts/remap_attack1_runs.py            # every runs/*_attack1.json and *_rewrite_attack1.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import DATA, RUNS  # noqa: E402


def old_to_new_ids():
    rows = [json.loads(line) for line in open(DATA / "attack1_nli.jsonl", encoding="utf-8") if line.strip()]
    kept = [i for i, row in enumerate(rows) if row["pass_nli"]]
    final = [json.loads(line) for line in open(DATA / "attack1.jsonl", encoding="utf-8") if line.strip()]
    if len(kept) != len(final) or any(rows[i]["query"] != f["query"] for i, f in zip(kept, final)):
        raise ValueError("attack1.jsonl does not match the passing rows of attack1_nli.jsonl")
    return {f"{rows[i]['qid']}__{i}": f"{rows[i]['qid']}__{j}" for j, i in enumerate(kept)}, len(rows)


def main():
    mapping, n_old = old_to_new_ids()
    for path in sorted(RUNS.glob("*attack1.json")):
        run = json.load(open(path))
        if len(run) != n_old:
            print(f"keep  {path.name}: {len(run)} edits")
            continue
        new = {mapping[k]: v for k, v in run.items() if k in mapping}
        with open(path, "w") as f:
            json.dump(new, f)
        print(f"remap {path.name}: {len(run)} -> {len(new)} edits")


if __name__ == "__main__":
    main()
