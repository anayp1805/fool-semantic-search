"""
Build Attack 2: same words, different meaning (Person 4).

Put this file in the repo's scripts/ folder and run it from the repo root:

    python scripts/make_attack2.py --limit 20        # test the templates + filter on 20 claims
    python scripts/make_attack2.py                   # all 300 test claims, templates only
    python scripts/make_attack2.py --llm             # + GPT-4o-mini edits for claims no template fits

Edit types (all start with "stance" or "topic", as src/attacks.py requires):
    stance_negation   add or remove "not"          ("X reduces Y"  -> "X does not reduce Y")
    stance_direction  flip a direction word        ("increases"    -> "decreases", "higher" -> "lower")
    stance_antonym    swap for an antonym          ("better"       -> "worse")
    topic_swap        swap two entities / roles    ("A activates B" -> "B activates A")

Each claim gets at most one edit per type. Every edit must keep token Jaccard word overlap
with the original >= the cutoff (default 0.6, the team's choice; the proposal said > 0.8, which
dropped most negation edits on short claims). Attack 1 uses Jaccard < 0.4, so the two attacks
stay clearly separated.

Outputs (all shared through .gitignore's !data/attack2*.jsonl rule):
    data/attack2.jsonl          the final attack file, read by the notebook
                                {"qid", "query", "type", "original", "method", "jaccard"}
    data/attack2_dropped.jsonl  edits removed by the filter, with the reason (for the drop count)
    data/attack2_llm_raw.jsonl  raw GPT-4o-mini edits, cached so re-runs don't call the API again

The NLI check on this file is done separately by Person 3, as in the plan.

Setup (once):  pip install spacy && python -m spacy download en_core_web_sm
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `src` imports work
from src.common import DATA, ROOT, load_scifact, set_seed  # noqa: E402

OUT = DATA / "attack2.jsonl"
DROPPED = DATA / "attack2_dropped.jsonl"
LLM_RAW = DATA / "attack2_llm_raw.jsonl"

# ------------------------------------------------------------------ word lists
# Each pair works in both directions. Verb pairs are only applied to verbs and adjective
# pairs only to adjectives/adverbs, so "lower levels" -> "higher levels" but "lowers" -> "raises".
DIRECTION_VERBS = [
    ("increase", "decrease"), ("increases", "decreases"), ("increased", "decreased"),
    ("increasing", "decreasing"), ("raise", "lower"), ("raises", "lowers"), ("raised", "lowered"),
    ("upregulate", "downregulate"), ("upregulates", "downregulates"),
    ("upregulated", "downregulated"), ("up-regulates", "down-regulates"),
    ("up-regulated", "down-regulated"), ("promote", "inhibit"), ("promotes", "inhibits"),
    ("promoted", "inhibited"), ("promoting", "inhibiting"), ("activate", "suppress"),
    ("activates", "suppresses"), ("activated", "suppressed"), ("enhance", "impair"),
    ("enhances", "impairs"), ("enhanced", "impaired"), ("accelerates", "slows"),
    ("accelerate", "slow"), ("reduces", "increases"), ("reduce", "increase"),
    ("reduced", "increased"), ("lowers", "raises"),
]
DIRECTION_ADJ = [
    ("higher", "lower"), ("high", "low"), ("more", "less"), ("greater", "smaller"),
    ("larger", "smaller"), ("increased", "decreased"), ("elevated", "reduced"),
    ("upregulation", "downregulation"), ("up-regulation", "down-regulation"),
    ("activation", "suppression"), ("faster", "slower"), ("longer", "shorter"),
    ("shorter", "longer"), ("thinner", "thicker"), ("thicker", "thinner"),
]
ANTONYMS = [
    ("better", "worse"), ("positive", "negative"), ("positively", "negatively"),
    ("beneficial", "harmful"), ("protective", "detrimental"), ("effective", "ineffective"),
    ("common", "rare"), ("early", "late"), ("earlier", "later"), ("sensitive", "resistant"),
    ("sensitivity", "resistance"), ("susceptibility", "resistance"), ("present", "absent"),
    ("necessary", "unnecessary"), ("required", "dispensable"), ("improves", "worsens"),
    ("improve", "worsen"), ("improved", "worsened"), ("good", "poor"), ("safe", "unsafe"),
    ("benign", "malignant"), ("stable", "unstable"), ("efficient", "inefficient"),
    ("unrelated", "related"), ("independent", "dependent"),
]


def build_map(pairs):
    m = {}
    for a, b in pairs:
        m.setdefault(a, b)
        m.setdefault(b, a)
    return m


DIR_VERB_MAP, DIR_ADJ_MAP, ANT_MAP = build_map(DIRECTION_VERBS), build_map(DIRECTION_ADJ), build_map(ANTONYMS)


# ------------------------------------------------------------------ overlap filter
def tokens(text):
    return set(re.findall(r"[a-z0-9]+(?:['-][a-z0-9]+)*", text.lower()))


def jaccard(a, b):
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / len(ta | tb) if ta | tb else 1.0


def containment(a, b):
    """Share of the ORIGINAL claim's words still present after the edit (alternative measure)."""
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / len(ta) if ta else 1.0


# ------------------------------------------------------------------ helpers
def match_case(new, old):
    if old.isupper() and len(old) > 1:
        return new.upper()
    if old[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


def third_person(lemma):
    if re.search(r"[^aeiou]y$", lemma):
        return lemma[:-1] + "ies"
    if re.search(r"(s|x|z|ch|sh|o)$", lemma):
        return lemma + "es"
    return lemma + "s"


def replace_token(doc, i, new):
    parts = [t.text_with_ws for t in doc]
    parts[i] = new + doc[i].whitespace_
    return fix_sentence("".join(parts))


def fix_sentence(text):
    text = re.sub(r"\s+", " ", text).strip()
    first = text.split(" ", 1)[0]
    # Capitalize a plain first word ("venules" -> "Venules") but never a name like p53 or cSMAC.
    if re.fullmatch(r"[a-z]+[,.]?", first):
        text = text[:1].upper() + text[1:]
    return text


def root_of(doc):
    roots = [t for t in doc if t.dep_ == "ROOT"]
    return roots[0] if roots else None


def misparsed(root):
    """spaCy sometimes reads a noun as the verb ('1,000 genomes project enables ...' -> verb 'genomes').
    Telltale sign: a second finite verb joined to it with no 'and'/'or'. Skip those claims."""
    finite = ("VBZ", "VBP", "VBD")
    has_cc = any(c.dep_ == "cc" for c in root.children)
    return any(c.dep_ == "conj" and c.tag_ in finite for c in root.children) and not has_cc


# ------------------------------------------------------------------ templates
def negation_edit(doc):
    """Add 'not' to the main verb, or remove it if the claim is already negated."""
    root = root_of(doc)
    if root is None or root.pos_ not in ("VERB", "AUX") or misparsed(root):
        return None
    parts = [t.text_with_ws for t in doc]

    # Remove an existing negation: "does not reduce" -> "reduces", "is not" -> "is", "cannot" -> "can"
    neg = [c for c in root.children if c.dep_ == "neg"]
    if neg:
        n = neg[0]
        do_aux = [c for c in root.children if c.dep_ == "aux" and c.lower_ in ("do", "does", "did")]
        if do_aux and root.tag_ == "VB":
            aux = do_aux[0]
            if aux.lower_ == "did":
                return None  # past tense would need irregular forms; leave to the LLM
            verb = third_person(root.lemma_) if aux.lower_ == "does" else root.lemma_
            parts[aux.i] = ""
            parts[n.i] = ""
            parts[root.i] = verb + root.whitespace_
        else:
            prev = doc[n.i - 1]
            base = "can" if (n.lower_ == "n't" and prev.lower_ == "ca") else prev.text
            parts[prev.i] = base + (prev.whitespace_ or n.whitespace_ or " ")  # "cannot" -> "can "
            parts[n.i] = ""
        return fix_sentence("".join(parts))

    # Add a negation.
    aux = [c for c in root.children if c.dep_ in ("aux", "auxpass") and c.i < root.i]
    if aux:                                   # "is expressed" / "can reduce" -> insert after first aux
        a = aux[0]
        parts[a.i] = a.text + " not" + a.whitespace_
    elif root.pos_ == "AUX" or root.lemma_ == "be":   # "X is Y" -> "X is not Y"
        parts[root.i] = root.text + " not" + root.whitespace_
    elif root.tag_ == "VBZ":
        parts[root.i] = "does not " + root.lemma_ + root.whitespace_
    elif root.tag_ == "VBP":
        parts[root.i] = "do not " + root.lemma_ + root.whitespace_
    elif root.tag_ == "VBD":
        parts[root.i] = "did not " + root.lemma_ + root.whitespace_
    else:
        return None
    return fix_sentence("".join(parts))


def negation_ok_after_parse(nlp, original_doc, edited):
    """Re-parse the edited claim: an added 'not' must attach to the new main verb, and a removed
    one must be gone. Catches mis-parses like '1,000 genomes project' -> '1,000 does not genome ...'."""
    new = nlp(edited)
    root = root_of(new)
    if root is None or root.pos_ not in ("VERB", "AUX"):
        return False
    had_neg = any(c.dep_ == "neg" for c in root_of(original_doc).children)
    has_neg = any(c.dep_ == "neg" for c in root.children)
    return has_neg != had_neg


def word_swap_edit(doc, kind):
    """Flip the first direction word (kind='direction') or antonym (kind='antonym')."""
    words = {t.lower_ for t in doc}
    for t in doc:
        w = t.lower_
        new = (ANT_MAP if kind == "antonym" else {**DIR_ADJ_MAP, **DIR_VERB_MAP}).get(w)
        if new is None or new in words:
            continue  # e.g. 'rare ... than common' -> 'common ... than common' would contradict itself
        if (t.i > 0 and doc[t.i - 1].text == "-") or (t.i + 1 < len(doc) and doc[t.i + 1].text == "-"):
            continue  # skip hyphenated compounds like 'inflammation-related'
        if kind == "direction":
            if t.pos_ in ("VERB", "AUX") and w in DIR_VERB_MAP:
                return replace_token(doc, t.i, match_case(DIR_VERB_MAP[w], t.text))
            if t.pos_ in ("ADJ", "ADV", "NOUN", "DET") and w in DIR_ADJ_MAP:
                return replace_token(doc, t.i, match_case(DIR_ADJ_MAP[w], t.text))
        elif w in ANT_MAP:
            if t.i > 0 and doc[t.i - 1].lower_ in ("more", "less", "most", "least"):
                continue  # "more effective" is a direction edit; "more ineffective" reads badly
            return replace_token(doc, t.i, match_case(ANT_MAP[w], t.text))
    return None


def entity_like(span):
    """True if the phrase's head word is a gene/protein/drug-style name: ADAR1, p53, MDM2, mTORC2,
    or a proper noun like Dicer. 'Upregulation of mosGCTL-1' is not (its head is 'Upregulation')."""
    t = span.root
    return bool(re.search(r"[A-Za-z]", t.text)) and bool(
        re.search(r"\d", t.text) or len(re.findall(r"[A-Z]", t.text)) >= 2 or t.pos_ == "PROPN")


def trim_det(span):
    doc = span.doc
    start = span.start + 1 if span[0].dep_ == "det" and len(span) > 1 else span.start
    return doc[start: span.end]


def topic_swap_edit(doc):
    """Swap two entities or the two sides of a comparison:
         'ADAR1 binds to Dicer'               -> 'Dicer binds to ADAR1'
         'Venules have a larger lumen than arterioles' -> 'Arterioles have a larger lumen than venules'
    Only short, entity-like phrases are swapped; anything else is left to the LLM, because
    swapping long descriptive phrases produces nonsense sentences."""
    root = root_of(doc)
    if root is None or misparsed(root):
        return None
    subj = next((c for c in root.children if c.dep_ in ("nsubj", "nsubjpass")), None)
    if subj is None:
        return None
    s = trim_det(doc[subj.left_edge.i: subj.right_edge.i + 1])

    # 1) comparison: subject vs. the thing after "than" / "compared to|with"
    o = None
    for t in doc:
        if t.lower_ == "than" or (t.lower_ in ("to", "with") and t.i > 0 and doc[t.i - 1].lower_ == "compared"):
            pobj = next((c for c in t.children if c.dep_ == "pobj"), None)
            if pobj is not None:
                cand = trim_det(doc[pobj.left_edge.i: pobj.right_edge.i + 1])
                if len(s) <= 4 and len(cand) <= 4:
                    o = cand
                    break
    # 2) two named entities linked by the main verb
    if o is None:
        obj = next((c for c in root.children if c.dep_ in ("dobj", "attr")), None)
        if obj is None:
            for prep in root.children:
                if prep.dep_ in ("prep", "agent") and prep.lower_ in ("by", "to", "with"):
                    obj = next((c for c in prep.children if c.dep_ == "pobj"), None)
                    if obj is not None:
                        break
        if obj is None:
            return None
        cand = trim_det(doc[obj.left_edge.i: obj.right_edge.i + 1])
        if len(s) > 3 or len(cand) > 3 or not (entity_like(s) and entity_like(cand)):
            return None
        o = cand

    if s.end > o.start or s.text.lower() == o.text.lower():
        return None
    if s.root.pos_ not in ("NOUN", "PROPN") or o.root.pos_ not in ("NOUN", "PROPN"):
        return None  # e.g. don't swap a bare number like '1,000'
    if root.pos_ not in ("VERB", "AUX") or s.end > root.i:
        return None  # subject must come before the main verb

    def as_mid(span):  # lowercase a moved sentence-start word unless it's a name/acronym
        t = span[0]
        txt = span.text
        if t.i == 0 and t.pos_ != "PROPN" and not (t.text.isupper() or re.search(r"\d|[A-Z].*[A-Z]", t.text)):
            txt = txt[:1].lower() + txt[1:]
        return txt

    text = doc.text
    new = text[: s.start_char] + as_mid(o) + text[s.end_char: o.start_char] + as_mid(s) + text[o.end_char:]
    return fix_sentence(new)


# ------------------------------------------------------------------ LLM edits
LLM_PROMPT = (
    "You create test queries for a study of search engines. Given a scientific claim, make "
    "ONE minimal edit that changes its meaning while keeping almost all of the same words.\n"
    "Allowed edit kinds:\n"
    "- negation: add or remove a negation (e.g. 'reduces' -> 'does not reduce')\n"
    "- direction: flip a direction of effect (increase/decrease, higher/lower, promote/inhibit)\n"
    "- antonym: replace one word with its antonym (better/worse, common/rare)\n"
    "- swap: swap two entities or their roles (e.g. 'A activates B' -> 'B activates A')\n"
    "Change as few words as possible. The edited claim must be grammatical and must clearly "
    "mean something different from the original.\n"
    'Reply with JSON only: {"kind": "<negation|direction|antonym|swap>", "edited": "<edited claim>"}'
)
KIND_TO_TYPE = {"negation": "stance_negation", "direction": "stance_direction",
                "antonym": "stance_antonym", "swap": "topic_swap"}

# Version 2 of the swap instructions. The first version let through swaps that keep the meaning
# ("A and B are ..." -> "B and A are ...", "X is associated with Y" -> "Y is associated with X",
# active/passive rewording) and word substitutions ("women" -> "men") labelled as swaps.
SWAP_PROMPT = (
    "You create test queries for a study of search engines. Given a scientific claim, swap two "
    "different entities or groups so that their ROLES are reversed and the claim now means "
    "something clearly different. Good examples:\n"
    "- 'Aspirin inhibits PGE2.' -> 'PGE2 inhibits aspirin.' (who acts on whom)\n"
    "- 'Smoking causes lung damage.' -> 'Lung damage causes smoking.' (cause vs. effect)\n"
    "- 'Drug A has fewer side effects than drug B.' -> 'Drug B has fewer side effects than drug A.'\n"
    "Do NOT do any of these, because they keep the same meaning:\n"
    "- swap items joined by 'and', 'or' or 'between' ('A and B are ...', 'between A and B')\n"
    "- swap the two sides of a symmetric relation ('associated with', 'correlated with', "
    "'related to', 'similar to', 'interacts with', 'is not associated with')\n"
    "- change active voice to passive or move a phrase ('X is degraded by Y' -> 'Y degrades X')\n"
    "Do not add, remove or replace any words except tiny grammar fixes (is/are, a/the, verb endings). "
    "If no swap reverses the meaning, reply with kind 'none'.\n"
    'Reply with JSON only: {"kind": "<swap|none>", "edited": "<edited claim or empty>"}'
)
SWAP_VERSION = 2


def load_llm_cache():
    """Cached GPT edits. Topic swaps made with the old swap instructions are ignored (re-asked)."""
    if not LLM_RAW.exists():
        return {}
    with open(LLM_RAW, encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
    return {(r["qid"], r["want"]): r for r in recs
            if r["want"] != "topic" or r.get("v") == SWAP_VERSION}


def llm_edit(client, claim, want):
    if want == "topic":
        system, user = SWAP_PROMPT, f"Claim: {claim}"
    else:
        system = LLM_PROMPT
        user = f"Use one of the kinds 'negation', 'direction' or 'antonym' (not 'swap').\nClaim: {claim}"
    resp = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0, max_tokens=200,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    out = json.loads(resp.choices[0].message.content)
    if want == "topic":
        out["v"] = SWAP_VERSION
    return out


FUNCTION_WORDS = {"the", "a", "an", "be", "by", "of", "to", "in", "on", "with", "that", "which",
                  "do", "have", "for", "from", "it", "its", "their", "they", "this", "these", "as"}


def new_content_words(nlp, original, edited):
    """Words in the edited claim that weren't in the original (ignoring grammar words and
    word endings). A real swap only moves words, so this should be empty."""
    lem = lambda t: {w.lemma_.lower() for w in nlp(t) if w.is_alpha or any(c.isdigit() for c in w.text)}
    return lem(edited) - lem(original) - FUNCTION_WORDS


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="only use the first N test claims (for testing)")
    ap.add_argument("--cutoff", type=float, default=0.6,
                    help="keep edits with Jaccard word overlap >= this (team choice: 0.6; proposal was > 0.8)")
    ap.add_argument("--llm", action="store_true", help="add GPT-4o-mini edits for claims no template fits")
    ap.add_argument("--no-nli", action="store_true",
                    help="skip the NLI meaning check (faster; only for quick tests)")
    args = ap.parse_args()
    set_seed()

    import spacy
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        sys.exit("spaCy model missing. Run: python -m spacy download en_core_web_sm")

    _, queries, qrels = load_scifact()
    qids = sorted(qrels["test"], key=lambda q: int(q) if q.isdigit() else q)
    if args.limit:
        qids = qids[: args.limit]

    candidates = []  # (qid, original, edited, type, method)
    template_cover = defaultdict(set)  # qid -> {"stance", "topic"}
    for qid in qids:
        claim = queries[qid].strip()
        doc = nlp(claim)
        def checked_negation():
            e = negation_edit(doc)
            return e if e and negation_ok_after_parse(nlp, doc, e) else None

        for etype, fn in (("stance_negation", checked_negation),
                          ("stance_direction", lambda: word_swap_edit(doc, "direction")),
                          ("stance_antonym", lambda: word_swap_edit(doc, "antonym")),
                          ("topic_swap", lambda: topic_swap_edit(doc))):
            try:
                edited = fn()
            except Exception:
                edited = None
            if edited:
                candidates.append((qid, claim, edited, etype, "template"))
                template_cover[qid].add(etype.split("_")[0])

    if args.llm:
        try:
            from dotenv import load_dotenv
            load_dotenv(ROOT / ".env", override=True)
        except ImportError:
            pass
        from openai import OpenAI
        client = OpenAI()
        cache = load_llm_cache()
        need = [(q, w) for q in qids for w in ("stance", "topic") if w not in template_cover[q]]
        print(f"Asking GPT-4o-mini for {len(need)} edits ({sum(k in cache for k in need)} cached)...")
        with open(LLM_RAW, "a", encoding="utf-8") as raw:
            for n, (qid, want) in enumerate(need, 1):
                claim = queries[qid].strip()
                if (qid, want) not in cache:
                    try:
                        out = llm_edit(client, claim, want)
                    except Exception as e:
                        print(f"  skipped {qid} ({e.__class__.__name__})")
                        continue
                    rec = {"qid": qid, "want": want, "original": claim, **out}
                    raw.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    raw.flush()
                    cache[(qid, want)] = rec
                rec = cache[(qid, want)]
                etype = KIND_TO_TYPE.get(str(rec.get("kind", "")).lower())
                edited = str(rec.get("edited", "")).strip()
                if etype and edited and etype.split("_")[0] == want:
                    candidates.append((qid, claim, edited, etype, "llm"))
                if n % 50 == 0:
                    print(f"  {n}/{len(need)}")

    nli = None
    if not args.no_nli:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from rewrite_queries import NLIChecker  # same NLI model as the rewriting check
        print("Loading NLI model for the meaning check...")
        nli = NLIChecker()

    kept, dropped, seen = [], [], set()
    for qid, claim, edited, etype, method in candidates:
        j = round(jaccard(claim, edited), 4)
        rec = {"qid": qid, "query": edited, "type": etype, "original": claim, "method": method, "jaccard": j}
        reason = None
        if edited.strip().lower() == claim.lower():
            reason = "unchanged"
        elif (qid, etype) in seen:
            reason = "duplicate type for this claim"
        elif j < args.cutoff:
            reason = f"jaccard < {args.cutoff}"
        elif etype == "topic_swap" and method == "llm" and new_content_words(nlp, claim, edited):
            reason = "swap added new words: " + ", ".join(sorted(new_content_words(nlp, claim, edited)))
        elif nli is not None:
            fwd, _ = nli.predict(claim, edited)
            bwd, _ = nli.predict(edited, claim)
            rec["nli"] = f"{fwd}/{bwd}"
            if fwd.startswith("entail") and bwd.startswith("entail"):
                reason = "NLI: same meaning (entails both ways)"
        if reason:
            dropped.append({**rec, "reason": reason})
        else:
            kept.append(rec)
            seen.add((qid, etype))

    with open(OUT, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(DROPPED, "w", encoding="utf-8") as f:
        for r in dropped:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report(qids, kept, dropped, args.cutoff)
    compare_cutoffs(candidates)


def compare_cutoffs(candidates):
    """How many edits each overlap rule would keep, to help the team pick the cutoff."""
    uniq = {(q, t): (c, e) for q, c, e, t, _ in reversed(candidates) if e.strip().lower() != c.lower()}
    rules = [("Jaccard > 0.8 (proposal)", lambda c, e: jaccard(c, e) > 0.8),
             ("Jaccard >= 0.7", lambda c, e: jaccard(c, e) >= 0.7),
             ("Jaccard >= 0.6", lambda c, e: jaccard(c, e) >= 0.6),
             ("Containment >= 0.8", lambda c, e: containment(c, e) >= 0.8)]
    types = ("stance_negation", "stance_direction", "stance_antonym", "topic_swap")
    print("\nHow many edits each overlap rule would keep (send this to the team):")
    print(f"{'rule':<26}" + "".join(f"{t.split('_')[1][:9]:>11}" for t in types) + f"{'total':>8}")
    for name, rule in rules:
        counts = [sum(rule(c, e) for (q, t), (c, e) in uniq.items() if t == ty) for ty in types]
        print(f"{name:<26}" + "".join(f"{n:>11}" for n in counts) + f"{sum(counts):>8}")
    print("(Containment = share of the original claim's words still in the edited claim.)")


def report(qids, kept, dropped, cutoff):
    kc = Counter(r["type"] for r in kept)
    dj = Counter(r["type"] for r in dropped if r["reason"].startswith("jaccard"))
    dn = Counter(r["type"] for r in dropped if r["reason"].startswith("NLI"))
    dw = Counter(r["type"] for r in dropped if r["reason"].startswith("swap added"))
    print(f"\n{len(qids)} claims -> {len(kept)} edits kept")
    print(f"{'type':<18}{'kept':>6}{'J<' + str(cutoff):>8}{'NLI same':>10}{'new words':>11}{'claims':>8}")
    for t in ("stance_negation", "stance_direction", "stance_antonym", "topic_swap"):
        cov = len({r['qid'] for r in kept if r['type'] == t})
        print(f"{t:<18}{kc[t]:>6}{dj[t]:>8}{dn[t]:>10}{dw[t]:>11}{cov:>8}")
    print(f"claims with at least one edit: {len({r['qid'] for r in kept})}/{len(qids)}")
    print("(J = dropped by the overlap filter; NLI same = dropped because the edit kept the meaning;"
          " new words = GPT 'swap' that replaced words instead of swapping them)")
    nli_drops = [r for r in dropped if r["reason"].startswith(("NLI", "swap added"))]
    if nli_drops:
        print("\nExamples dropped by the meaning checks:")
        for r in nli_drops[:6]:
            print(f"  [{r['type']}, {r['reason']}]\n     {r['original']}\n  -> {r['query']}")

    by_type = defaultdict(list)
    for r in kept:
        by_type[r["type"]].append(r)
    print("\nExamples kept (read these and check they make sense):")
    for t, rs in by_type.items():
        for r in rs[:3]:
            print(f"  [{t}, {r['method']}, J={r['jaccard']}]\n     {r['original']}\n  -> {r['query']}")
    drops = [r for r in dropped if r["reason"].startswith("jaccard")]
    if drops:
        print("\nExamples dropped by the filter (are any of these good edits we're losing?):")
        for r in drops[:6]:
            print(f"  [{r['type']}, J={r['jaccard']}]\n     {r['original']}\n  -> {r['query']}")
    print(f"\nSaved {OUT.relative_to(ROOT)} and {DROPPED.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
