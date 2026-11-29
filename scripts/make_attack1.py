"""Attack 1: paraphrase each SciFact test claim three ways (lexical, syntactic, both)

Generates with Llama-3.1-8B-Instruct, N_SAMPLES samples per claim, and caches raw outputs in
data/raw/attack1/ (use --force to regenerate). For lexical/both, the sample with the lowest Jaccard
is used and kept if Jaccard < JACCARD_MAX (0.5). Syntactic uses the first valid sample and is kept regardless,
since it reuses the original words by design. Rewrites identical to the claim, or a "both" identical to
the chosen "lexical", are skipped in favour of another sample, and dropped if no sample is left.

Colab (L4/A100), after uploading and unzipping a `git archive` zip of the branch:
    !pip install -q -U "transformers>=4.43" accelerate datasets
    !python scripts/setup_data.py
    import os; from google.colab import userdata; os.environ["HF_TOKEN"] = userdata.get("hf_proj_token")
    !python scripts/make_attack1.py --limit 20
    !zip -qr raw_attack1.zip data/raw/attack1

Then locally, after unzipping: python scripts/make_attack1.py --limit 20 --no-generate
--limit writes *_pilot files.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import DATA, RESULTS, SEED, load_scifact  # noqa: E402
from src.overlap import jaccard  # noqa: E402

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
TYPES = ("lexical", "syntactic", "both")
JACCARD_MAX = 0.5  # spec said 0.4; entity-heavy claims rarely get below it without changing meaning
JACCARD_TYPES = ("lexical", "both")
RAW = DATA / "raw" / "attack1"
GEN = dict(temperature=0.7, top_p=0.9, max_new_tokens=256)
N_SAMPLES = 3  # valid samples wanted per claim (best-of-N by Jaccard for lexical/both)
MAX_ATTEMPTS = 3  # generate() rounds per claim, each returning N_SAMPLES sequences

PROMPT_VERSION = "v2"
SYSTEM = (
    "You rewrite scientific claims. Every rewrite must mean exactly the same thing as the original. Rules:\n"
    "- Keep every negation and the direction of every effect (increases/decreases, higher/lower).\n"
    "- Copy numbers, units and quantity words exactly as written (all, some, only, most, a total of, "
    "at least, ...). Never turn an exact amount into an approximate one or the reverse.\n"
    "- Keep named entities (genes, proteins, drugs, diseases, cell types, populations). You may write "
    "out an abbreviation in full, but never swap an entity for a broader, narrower or related one.\n"
    "- Do not change what is claimed to happen: no new outcomes, mechanisms or causes.\n"
    "- Do not add, drop, hedge or strengthen any information.\n"
    "Reply with JSON only."
)
USER = """Rewrite the claim three ways:
1. "lexical": replace every word except named entities, numbers and quantity words with a synonym or equivalent phrase; keep the sentence structure.
2. "syntactic": restructure the sentence (active/passive voice, clause order, noun vs verb forms); keep the words where possible.
3. "both": change the structure AND replace every word except named entities, numbers and quantity words.
Changing only one or two words is not enough for "lexical" or "both".

Example
Claim: Aspirin use does not lower the risk of stroke in all women under 50.
{{"lexical": "Taking aspirin does not reduce the likelihood of stroke in all females younger than 50.", "syntactic": "In all women under 50, the risk of stroke is not lowered by the use of aspirin.", "both": "For all females younger than 50, the likelihood of having a stroke is not reduced by taking aspirin."}}

Claim: {claim}
Return only JSON with the keys "lexical", "syntactic" and "both"."""
PROMPT_HASH = hashlib.sha256((MODEL + SYSTEM + USER + json.dumps(GEN) + str(N_SAMPLES)).encode()).hexdigest()[:12]


def messages(claim):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER.format(claim=claim)}]


def parse(text):
    """The first {...} block as {type: paraphrase}, or None if it is missing, invalid or incomplete."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict):
        return None
    out = {t: d.get(t).strip() for t in TYPES if isinstance(d.get(t), str) and d.get(t).strip()}
    return out if len(out) == len(TYPES) else None


class Generator:
    def __init__(self, quant):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        token = os.environ.get("HF_TOKEN")
        kw = dict(device_map="auto", token=token)
        if quant:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=quant == "8bit",
                                                           load_in_4bit=quant == "4bit")
        else:
            kw["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.tok = AutoTokenizer.from_pretrained(MODEL, token=token)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, **kw)
        self.dtype = str(kw.get("torch_dtype", quant))

    def __call__(self, claim, seed, n):
        """n sampled outputs (decoded strings) for one claim."""
        from transformers import set_seed
        set_seed(seed)
        enc = self.tok.apply_chat_template(messages(claim), add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, do_sample=True, num_return_sequences=n,
                                      pad_token_id=self.tok.eos_token_id, **GEN)
        start = enc["input_ids"].shape[1]
        return [self.tok.decode(o[start:], skip_special_tokens=True) for o in out]


def generate(claims, quant, force):
    RAW.mkdir(parents=True, exist_ok=True)
    todo = []
    for qid in claims:
        path = RAW / f"{qid}.json"
        if path.exists() and not force:
            old = json.loads(path.read_text())
            if old.get("prompt_hash") != PROMPT_HASH:
                print(f"WARNING {qid}: cached with a different prompt/settings ({old.get('prompt_hash')}); "
                      f"kept as is. Use --force to regenerate.")
            continue
        todo.append(qid)
    print(f"generate: {len(claims) - len(todo)} cached, {len(todo)} to generate", flush=True)
    if not todo:
        return
    gen = Generator(quant)
    import torch
    import transformers
    for n, qid in enumerate(todo, 1):
        attempts, samples = [], []
        for i in range(MAX_ATTEMPTS):
            for text in gen(claims[qid], SEED + i, N_SAMPLES):
                p = parse(text)
                attempts.append({"seed": SEED + i, "output": text, "valid": p is not None})
                if p and len(samples) < N_SAMPLES:
                    samples.append(p)
            if len(samples) == N_SAMPLES:
                break
        parsed = samples[0] if samples else None
        rec = {"qid": qid, "claim": claims[qid], "model": MODEL, "prompt_version": PROMPT_VERSION,
               "prompt_hash": PROMPT_HASH, "system": SYSTEM, "user": USER.format(claim=claims[qid]),
               "params": {**GEN, "num_return_sequences": N_SAMPLES}, "dtype": gen.dtype,
               "attempts": attempts, "samples": samples, "parsed": parsed,
               "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
               "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (RAW / f"{qid}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        print(f"[{n}/{len(todo)}] {qid} {len(samples)}/{N_SAMPLES} valid samples "
              f"({len(attempts)} output(s)){'' if samples else ' PARSE FAILED'}", flush=True)


def norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def build(claims, suffix):
    counts = {t: dict(generated=0, failed_parse=0, failed_duplicate=0, failed_jaccard=0, failed_nli="", final=0)
              for t in TYPES}
    high_syntactic = 0
    candidates, missing, failures = [], [], []
    for qid in claims:
        path = RAW / f"{qid}.json"
        if not path.exists():
            missing.append(qid)
            continue
        rec = json.loads(path.read_text())
        samples = rec.get("samples") or ([rec["parsed"]] if rec.get("parsed") else [])  # v1 cache: 1 sample
        chosen = {}
        for t in TYPES:
            counts[t]["generated"] += 1
            if not samples:
                counts[t]["failed_parse"] += 1
                continue
            js = [jaccard(claims[qid], s[t]) for s in samples]
            same = {norm(claims[qid])} | ({norm(chosen["lexical"])} if t == "both" and "lexical" in chosen else set())
            usable = [i for i, s in enumerate(samples) if norm(s[t]) not in same]
            if not usable:
                counts[t]["failed_duplicate"] += 1
                failures.append((qid, t, js[0], claims[qid], samples[0][t] + "  (duplicate)"))
                continue
            pick = min(usable, key=js.__getitem__) if t in JACCARD_TYPES else usable[0]
            text, j = samples[pick][t], js[pick]
            chosen[t] = text
            ok = j < JACCARD_MAX or t not in JACCARD_TYPES
            counts[t]["final" if ok else "failed_jaccard"] += 1
            high_syntactic += t not in JACCARD_TYPES and j >= JACCARD_MAX
            candidates.append({"qid": qid, "query": text, "type": t, "jaccard": round(j, 4), "pass_jaccard": ok,
                               "sample": pick, "n_samples": len(samples),
                               "prompt_version": rec.get("prompt_version")})
            if not ok:
                failures.append((qid, t, j, claims[qid], text))

    cand_path = DATA / f"attack1_candidates{suffix}.jsonl"
    out_path = DATA / f"attack1{suffix}.jsonl"
    with open(cand_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in candidates)
    with open(out_path, "w", encoding="utf-8") as f:
        for c in candidates:
            if c["pass_jaccard"]:
                f.write(json.dumps({k: c[k] for k in ("qid", "query", "type", "jaccard")}, ensure_ascii=False) + "\n")
    RESULTS.mkdir(exist_ok=True)
    rows = [{"type": t, **counts[t]} for t in TYPES]
    rows.append({"type": "all", **{k: (sum(counts[t][k] for t in TYPES) if k != "failed_nli" else "")
                                   for k in counts["lexical"]}})
    with open(RESULTS / f"attack1_drop_counts{suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{len(claims)} claims, {len(missing)} not generated yet{': ' + ', '.join(missing[:10]) if missing else ''}")
    print(f"{'type':<10}{'generated':>10}{'bad JSON':>10}{'dup':>6}{f'J>={JACCARD_MAX}':>8}{'kept':>6}{'kept %':>8}")
    for r in rows:
        pct = 100 * r["final"] / r["generated"] if r["generated"] else 0
        print(f"{r['type']:<10}{r['generated']:>10}{r['failed_parse']:>10}{r['failed_duplicate']:>6}"
              f"{r['failed_jaccard']:>8}{r['final']:>6}{pct:>7.0f}%")
    print(f"(syntactic is not Jaccard-filtered; {high_syntactic} kept with J >= {JACCARD_MAX})")
    if failures:
        print(f"\nDropped ({len(failures)}):")
        for qid, t, j, claim, text in sorted(failures, key=lambda x: -x[2]):
            print(f"- {qid} [{t}] J={j:.2f}\n    claim: {claim}\n    para:  {text}")
    print(f"\nwrote {out_path.relative_to(DATA.parent)}, {cand_path.relative_to(DATA.parent)}, "
          f"results/attack1_drop_counts{suffix}.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=0, help="pilot: only the first N test claims (by numeric id)")
    ap.add_argument("--no-generate", action="store_true", help="only build from the cache (no model)")
    ap.add_argument("--force", action="store_true", help="regenerate claims that are already cached")
    ap.add_argument("--quant", choices=["8bit", "4bit"], help="load the model quantized (small GPUs)")
    ap.add_argument("--show-prompt", action="store_true", help="print the prompt for the first claim and exit")
    args = ap.parse_args()

    _, queries, qrels = load_scifact()
    test_ids = sorted((q for q in qrels["test"] if q in queries), key=int)
    if args.limit:
        test_ids = test_ids[: args.limit]
    claims = {q: queries[q] for q in test_ids}
    if args.show_prompt:
        print(json.dumps(messages(claims[test_ids[0]]), indent=1), f"\nprompt hash {PROMPT_HASH}")
        return
    if not args.no_generate:
        generate(claims, args.quant, args.force)
    build(claims, "_pilot" if args.limit else "")


if __name__ == "__main__":
    main()
