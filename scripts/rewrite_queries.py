"""
LLM query rewriting with an NLI meaning check (Person 4).

Put this file in the repo's scripts/ folder and run it from the repo root:

    python scripts/rewrite_queries.py --condition clean --limit 10   # quick test
    python scripts/rewrite_queries.py --condition clean              # 300 SciFact test claims
    python scripts/rewrite_queries.py --condition attack2            # data/attack2.jsonl
    python scripts/rewrite_queries.py --condition attack1            # data/attack1.jsonl

What it does for each query:
  1. GPT-4o-mini (temperature 0) rewrites it, told to keep meaning, negation,
     direction words and entity roles.
  2. The rewrite is accepted only if the NLI model says the input and the rewrite
     entail each other in BOTH directions, and a negation word was not dropped or added.
  3. If that fails, it retries once with a stricter prompt. If it fails again,
     it keeps the input query unchanged (a "fallback") and records why.

Output: data/rewrite_<condition>.jsonl, in the team's attack-file format
    {"qid": ..., "query": <final query to search with>, "type": ..., ...extra fields}
so teammates can run their systems on it like any attack file. Each line is saved
right away, so you can stop and re-run and it skips what's already done.

The OpenAI key is read from the OPENAI_API_KEY environment variable or from a .env
file in the repo root (which .gitignore already ignores). Never put the key in this file.
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `src` imports work
from src.common import DATA, ROOT, get_device, load_scifact, set_seed  # noqa: E402

MODEL = "gpt-4o-mini"

# Placeholder: switch to the exact DeBERTa MNLI checkpoint Person 3 uses for validation,
# so the attacks and the rewrites are checked with the same model.
DEFAULT_NLI = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

SYSTEM_PROMPT = (
    "You help a scientific search engine. Each input is a search query written as a claim. "
    "Your job is to reword the query so the search engine can find documents about it.\n\n"
    "The claim may be true or false. Do NOT judge it, correct it, answer it, or argue "
    "against it. Your reworded query must state exactly the same claim, with the same "
    "polarity, the same direction of effect, and the same entities in the same roles. "
    "Only change wording: expand abbreviations, fix grammar, or use clearer phrasing.\n\n"
    "Output only the reworded query on a single line, with no quotes or explanation."
)

# Made-up examples (not SciFact test claims) showing claim-preserving rewording,
# including one claim that already contains a negation.
FEW_SHOT = [
    ("Aspirin use lowers risk of colorectal cancer.",
     "Regular aspirin use reduces the risk of developing colorectal cancer."),
    ("IL-6 knockout mice show reduced inflammation.",
     "Mice lacking the interleukin-6 gene show reduced inflammation."),
    ("Smoking does not affect telomere length in adults.",
     "Cigarette smoking does not change telomere length in adults."),
]

RETRY_NOTE = (
    "That rewording changed what the claim says. Reword it again so it states exactly "
    "the same claim as the original, only in different words. "
    "Original query: {query}"
)

NEG_RE = re.compile(
    r"\bnot\b|\bno\b|\bnever\b|\bnone\b|\bneither\b|\bnor\b|n't\b|\bwithout\b|"
    r"\bfails? to\b|\bfailed to\b|\bunable\b|\black(s|ed|ing)?\b|\babsen(ce|t)\b",
    re.IGNORECASE,
)


def has_negation(text: str) -> bool:
    return bool(NEG_RE.search(text))


def negation_ok(original: str, rewrite: str) -> bool:
    """True if the rewrite contains a negation word exactly when the original does."""
    return has_negation(original) == has_negation(rewrite)


# ------------------------------------------------------------------ inputs
def load_inputs(condition: str):
    """Return a list of {"qid", "query", "type"} dicts to rewrite."""
    if condition == "clean":
        _, queries, qrels = load_scifact()
        test_ids = sorted(qrels["test"], key=lambda q: int(q) if q.isdigit() else q)
        return [{"qid": qid, "query": queries[qid], "type": "clean"} for qid in test_ids]
    path = DATA / f"{condition}.jsonl"
    if not path.exists():
        sys.exit(f"Can't find {path}. Has that attack file been created and pulled yet?")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def key(rec) -> str:
    # Attack files have several edits per qid, so the key includes type and text.
    return f'{rec["qid"]}|{rec.get("type", "")}|{rec.get("input_query", rec["query"])}'


def load_done(path: Path) -> set:
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {key(json.loads(line)) for line in f if line.strip()}


# ------------------------------------------------------------------ models
class Rewriter:
    def __init__(self, model=MODEL):
        try:
            from dotenv import load_dotenv
            load_dotenv(ROOT / ".env")
        except ImportError:
            pass
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model

    def rewrite(self, query, bad=None, max_tries=5):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for orig, good in FEW_SHOT:
            messages += [{"role": "user", "content": f"Query: {orig}"},
                         {"role": "assistant", "content": good}]
        messages.append({"role": "user", "content": f"Query: {query}"})
        if bad is not None:
            messages += [{"role": "assistant", "content": bad},
                         {"role": "user", "content": RETRY_NOTE.format(query=query)}]
        for attempt in range(max_tries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=0, max_tokens=128)
                text = resp.choices[0].message.content.strip()
                return text.splitlines()[0].strip().strip('"')
            except Exception as e:  # rate limits, timeouts
                if "api_key" in str(e).lower() or "auth" in e.__class__.__name__.lower():
                    sys.exit("OpenAI key missing or wrong. Set OPENAI_API_KEY or add it to .env.")
                wait = 2 ** attempt
                print(f"  API error ({e.__class__.__name__}); retrying in {wait}s")
                time.sleep(wait)
        raise RuntimeError("OpenAI API kept failing; re-run later (finished queries are saved).")


class NLIChecker:
    def __init__(self, name=DEFAULT_NLI):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = get_device()
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.device).eval()
        self.labels = {i: l.lower() for i, l in self.model.config.id2label.items()}
        self.ent = next(i for i, l in self.labels.items() if l.startswith("entail"))

    def predict(self, premise, hypothesis):
        with self.torch.no_grad():
            enc = self.tok(premise, hypothesis, return_tensors="pt", truncation=True).to(self.device)
            probs = self.model(**enc).logits.softmax(-1)[0].float().cpu()
        return self.labels[int(probs.argmax())], round(float(probs[self.ent]), 4)

    def check(self, original, rewrite):
        fwd, p_fwd = self.predict(original, rewrite)
        bwd, p_bwd = self.predict(rewrite, original)
        neg = negation_ok(original, rewrite)
        ok = fwd.startswith("entail") and bwd.startswith("entail") and neg
        return ok, {"nli_forward": fwd, "nli_backward": bwd, "p_entail_forward": p_fwd,
                    "p_entail_backward": p_bwd, "negation_ok": neg}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True,
                    help="clean, attack1, attack2, or the name of any data/<name>.jsonl file")
    ap.add_argument("--limit", type=int, help="only do the first N new queries (for testing)")
    ap.add_argument("--nli-model", default=DEFAULT_NLI)
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()

    set_seed()
    out_path = DATA / f"rewrite_{args.condition}.jsonl"
    inputs = load_inputs(args.condition)
    done = load_done(out_path)
    todo = [r for r in inputs if key(r) not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(inputs)} queries in '{args.condition}', {len(done)} already done, {len(todo)} to rewrite")

    if todo:
        rewriter = Rewriter(args.model)
        print("Loading NLI model (the first time downloads ~1.7 GB)...")
        nli = NLIChecker(args.nli_model)
        with open(out_path, "a", encoding="utf-8") as out:
            for n, r in enumerate(todo, 1):
                src = r["query"]
                rec = {"qid": r["qid"], "query": None, "type": r.get("type", ""), "input_query": src}
                r1 = rewriter.rewrite(src)
                ok1, c1 = nli.check(src, r1)
                rec.update(rewrite_1=r1, check_1=c1)
                if ok1:
                    rec.update(query=r1, accepted=True, attempts=1, fallback=False)
                else:
                    r2 = rewriter.rewrite(src, bad=r1)
                    ok2, c2 = nli.check(src, r2)
                    rec.update(rewrite_2=r2, check_2=c2)
                    rec.update(query=r2 if ok2 else src, accepted=ok2, attempts=2, fallback=not ok2)
                rec.update(model=args.model, nli_model=args.nli_model,
                           timestamp=datetime.now(timezone.utc).isoformat())
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                print(f"[{n}/{len(todo)}] {'OK  ' if rec['accepted'] else 'KEEP'} {src}\n"
                      f"          -> {rec['query']}")

    summarize(out_path)


def summarize(path: Path):
    if not path.exists():
        return
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    n = len(recs) or 1
    first = sum(r["accepted"] and r["attempts"] == 1 for r in recs)
    retry = sum(r["accepted"] and r["attempts"] == 2 for r in recs)
    fb = sum(r["fallback"] for r in recs)
    neg = sum(not r["check_1"]["negation_ok"] for r in recs)
    print(f"\nSaved to {path.relative_to(ROOT)} ({len(recs)} queries)")
    print(f"  accepted on first try : {first} ({first / n:.1%})")
    print(f"  accepted on retry     : {retry} ({retry / n:.1%})")
    print(f"  kept original (fallback): {fb} ({fb / n:.1%})")
    print(f"  first rewrite dropped or added a negation: {neg}")


if __name__ == "__main__":
    main()
