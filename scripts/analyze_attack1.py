"""Attack 1 analysis on the full 300 claims (Person 3: notebook sections 3, 5 and part of 8).

Reads saved rankings only (runs/<system>_clean.json, runs/<system>_attack1.json), so it is fast.

Tables (results/):
  attack1_by_overlap.csv      nDCG@10 drop and top-10 overlap per system x Jaccard bin, CIs over claims
  attack1_size_tests.csv      paired bootstrap of the per-claim Attack 1 drop between system pairs
  validation_summary.csv      NLI pass rates per attack and type, number of queries dropped
Figures (results/figures/, PDF + PNG):
  a1_full_jaccard_by_type     Jaccard of each paraphrase per type, colored by NLI pass/fail
  a1_full_yield_threshold     % of lexical+both kept vs Jaccard cutoff: first sample vs best-of-3
  a1_full_overlap_floor       per claim: lowest J that keeps its entity words vs the best J we got
  a1_drop_by_overlap          nDCG@10 drop per system vs Jaccard bin

    python scripts/analyze_attack1.py
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import attacks  # noqa: E402
from src.common import DATA, RESULTS, RUNS, load_scifact  # noqa: E402
from src.evaluate import bootstrap_ci, paired_bootstrap, per_query_scores  # noqa: E402
from src.overlap import jaccard, tokenize  # noqa: E402
from src.systems import ALL_SYSTEMS  # noqa: E402

OUT = RESULTS / "figures"
TYPES = ("lexical", "syntactic", "both")
FILTERED = ("lexical", "both")
BINS = [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)]
BIN_LABELS = ["< 0.3", "0.3-0.5", "0.5-0.7", ">= 0.7"]
PAIRS = [("bge-small", "bge-base"), ("bge-base", "bge-large"), ("bge-small", "bge-large"),
         ("bm25", "bge-base"), ("bm25", "e5-base-v2"), ("contriever", "bge-base")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PASS, FAIL, ALT = "#2a78d6", "#eb6834", "#9a9893"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 200,
})


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_run(name, cond):
    return {q: [tuple(x) for x in v] for q, v in json.load(open(RUNS / f"{name}_{cond}.json")).items()}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote results/figures/{name}.pdf/.png")


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)}")


def r4(x):
    return round(float(x), 4) if x == x else ""


def claim_mean_ci(values, qid_of):
    by = {}
    for a, v in values.items():
        by.setdefault(qid_of[a], []).append(v)
    vals = [np.mean(v) for v in by.values()]
    if len(vals) < 2:
        return (vals[0] if vals else float("nan")), float("nan"), float("nan"), len(vals)
    return (*bootstrap_ci(vals), len(vals))


# ------------------------------------------------------------------ generation figures
def fig_jaccard_by_type(nli):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    rng = np.random.default_rng(0)
    for i, t in enumerate(TYPES):
        sub = [r for r in nli if r["type"] == t]
        for ok, color, label in ((True, PASS, "NLI pass"), (False, FAIL, "NLI fail")):
            j = np.array([r["jaccard"] for r in sub if r["pass_nli"] == ok])
            ax.scatter(i + rng.uniform(-0.25, 0.25, len(j)), j, s=6 if ok else 12, color=color,
                       alpha=0.45 if ok else 0.9, linewidths=0, label=label if i == 0 else None, zorder=3 + (not ok))
        ax.hlines(np.median([r["jaccard"] for r in sub]), i - 0.3, i + 0.3, color=INK, linewidth=1.5, zorder=5)
    ax.axhline(0.5, color=MUTED, linestyle=":", linewidth=1, label="J = 0.5 cutoff")
    ax.set_xticks(range(3), ["Lexical", "Syntactic", "Both"])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Jaccard overlap with claim")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.3, columnspacing=1.0,
              markerscale=1.8)
    save(fig, "a1_full_jaccard_by_type")


def raw_records():
    out = {}
    for f in sorted((DATA / "raw" / "attack1").glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("prompt_version") == "v2" and r.get("samples"):
            out[r["qid"]] = r
    return out


def fig_yield_threshold(raw):
    th = np.linspace(0.2, 0.8, 121)
    first = np.array([jaccard(r["claim"], r["samples"][0][t]) for r in raw.values() for t in FILTERED])
    best = np.array([min(jaccard(r["claim"], s[t]) for s in r["samples"]) for r in raw.values() for t in FILTERED])
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for j, color, label in ((first, ALT, "first sample"), (best, FAIL, "best of 3")):
        ax.plot(th, [100 * np.mean(j < x) for x in th], color=color, linewidth=2, label=label)
    ax.axvline(0.5, color=MUTED, linestyle=":", linewidth=1)
    ax.set_xlabel("Jaccard cutoff (keep if J < cutoff)")
    ax.set_ylabel("Lexical + both kept (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(th[0], th[-1])
    ax.legend(loc="upper left")
    save(fig, "a1_full_yield_threshold")


def fig_overlap_floor(raw):
    """Words kept in every lexical/both sample (mostly names and numbers) stay; if every other word
    were replaced, J = k / (2n - k) for n claim words and k kept words."""
    fl, best = [], []
    for r in raw.values():
        ct = set(tokenize(r["claim"]))
        kept = set(ct)
        for s in r["samples"]:
            for t in FILTERED:
                kept &= set(tokenize(s[t]))
        n, k = len(ct), len(kept)
        fl.append(k / (2 * n - k) if n else 0)
        best.append(min(jaccard(r["claim"], s[t]) for s in r["samples"] for t in FILTERED))
    fig, ax = plt.subplots(figsize=(3.0, 2.8))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1)
    ax.axhline(0.5, color=MUTED, linestyle=":", linewidth=1)
    ax.axvline(0.5, color=MUTED, linestyle=":", linewidth=1)
    ax.scatter(fl, best, s=10, color=FAIL, alpha=0.6, linewidths=0, zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Lowest J keeping entity words")
    ax.set_ylabel("Best J (lexical or both)")
    save(fig, "a1_full_overlap_floor")
    print(f"  overlap floor: {np.mean(np.array(fl) >= 0.5):.0%} of claims cannot get below J = 0.5 "
          f"without replacing words every sample kept")


# ------------------------------------------------------------------ retrieval analysis
def by_overlap(qrels, a1_meta, jac):
    rows, plot = [], {}
    qid_of = {a: m["qid"] for a, m in a1_meta.items()}
    for name in ALL_SYSTEMS:
        clean, run = load_run(name, "clean"), load_run(name, "attack1")
        clean_nd = per_query_scores(clean, qrels)["ndcg@10"]
        sub_q = {a: qrels[m["qid"]] for a, m in a1_meta.items()}
        nd = per_query_scores(run, sub_q)["ndcg@10"]
        for (lo, hi), label in zip(BINS, BIN_LABELS):
            ids = [a for a in nd if lo <= jac[a] < hi]
            drop = {a: clean_nd[qid_of[a]] - nd[a] for a in ids}
            ov = {a: len({d for d, _ in run[a][:10]} & {d for d, _ in clean[qid_of[a]][:10]}) / 10 for a in ids}
            m, l, h, nc = claim_mean_ci(drop, qid_of)
            om, ol, oh, _ = claim_mean_ci(ov, qid_of)
            rows.append({"system": name, "jaccard_bin": label, "n_edits": len(ids), "n_claims": nc,
                         "ndcg@10_drop": r4(m), "drop_ci_low": r4(l), "drop_ci_high": r4(h),
                         "top10_overlap": r4(om), "overlap_ci_low": r4(ol), "overlap_ci_high": r4(oh)})
            plot.setdefault(name, []).append((m, l, h))
    write_csv(RESULTS / "attack1_by_overlap.csv", rows)

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    width = 0.8 / len(ALL_SYSTEMS)
    cmap = plt.get_cmap("tab10")
    for i, name in enumerate(ALL_SYSTEMS):
        x = np.arange(len(BINS)) + (i - (len(ALL_SYSTEMS) - 1) / 2) * width
        m = np.array([p[0] for p in plot[name]])
        err = [m - np.array([p[1] for p in plot[name]]), np.array([p[2] for p in plot[name]]) - m]
        ax.bar(x, m, width, yerr=err, capsize=1.5, color=cmap(i), label=name, error_kw={"linewidth": 0.7})
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(range(len(BINS)), [f"J {b}" for b in BIN_LABELS])
    ax.set_xlabel("Word overlap of the paraphrase with the claim (Jaccard)")
    ax.set_ylabel("nDCG@10 drop from clean")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper right")
    save(fig, "a1_drop_by_overlap")


def size_tests(qrels, a1_meta):
    """Per-claim Attack 1 drop (edits of a claim averaged), paired bootstrap between systems."""
    drops = {}
    for name in ALL_SYSTEMS:
        clean_nd = per_query_scores(load_run(name, "clean"), qrels)["ndcg@10"]
        nd = per_query_scores(load_run(name, "attack1"), {a: qrels[m["qid"]] for a, m in a1_meta.items()})["ndcg@10"]
        by = {}
        for a, v in nd.items():
            q = a1_meta[a]["qid"]
            by.setdefault(q, []).append(clean_nd[q] - v)
        drops[name] = {q: float(np.mean(v)) for q, v in by.items()}
    rows = []
    for a, b in PAIRS:
        d, lo, hi, p = paired_bootstrap(drops[a], drops[b])
        rows.append({"system_a": a, "system_b": b, "drop_a": r4(np.mean(list(drops[a].values()))),
                     "drop_b": r4(np.mean(list(drops[b].values()))), "drop_diff_a_minus_b": r4(d),
                     "ci_low": r4(lo), "ci_high": r4(hi), "p_value": r4(p), "n_claims": len(drops[a])})
    write_csv(RESULTS / "attack1_size_tests.csv", rows)


def validation_summary(nli):
    rows = []
    for t in TYPES + ("all",):
        sub = [r for r in nli if t == "all" or r["type"] == t]
        rows.append({"attack": "attack1", "type": t, "checked": len(sub), "passed": sum(r["pass_nli"] for r in sub),
                     "pass_rate": r4(np.mean([r["pass_nli"] for r in sub])),
                     "dropped": sum(not r["pass_nli"] for r in sub),
                     "rule": "keep if entailment both ways and same negation"})
    kept = read_jsonl(DATA / "attack2.jsonl")
    nli_drop = [r for r in read_jsonl(DATA / "attack2_dropped.jsonl") if r["reason"].startswith("NLI")]
    k, d = Counter(r["type"] for r in kept), Counter(r["type"] for r in nli_drop)
    for t in sorted(set(k) | set(d)) + ["all"]:
        p = sum(k.values()) if t == "all" else k[t]
        f = sum(d.values()) if t == "all" else d[t]
        rows.append({"attack": "attack2", "type": t, "checked": p + f, "passed": p, "pass_rate": r4(p / (p + f)),
                     "dropped": f, "rule": "drop if entailment both ways (meaning did not change)"})
    write_csv(RESULTS / "validation_summary.csv", rows)


def main():
    _, _, qrels = load_scifact()
    test_qrels = qrels["test"]
    nli = read_jsonl(DATA / "attack1_nli.jsonl")
    raw = raw_records()
    print(f"{len(raw)} claims with v2 outputs, {len(nli)} NLI-checked edits")
    fig_jaccard_by_type(nli)
    fig_yield_threshold(raw)
    fig_overlap_floor(raw)

    _, a1_meta = attacks.load_attack(DATA / "attack1.jsonl")
    jac = {a: r["jaccard"] for a, r in zip(a1_meta, read_jsonl(DATA / "attack1.jsonl"))}  # same line order
    a1_meta = {a: m for a, m in a1_meta.items() if str(m["qid"]) in test_qrels}
    for m in a1_meta.values():
        m["qid"] = str(m["qid"])
    by_overlap(test_qrels, a1_meta, jac)
    size_tests(test_qrels, a1_meta)
    validation_summary(nli)


if __name__ == "__main__":
    main()
