"""Report figures for the Attack 1 pilot: prompt v1 vs prompt v2 (best-of-3), 20 claims.

v1 is read from git (commit V1_COMMIT); v2 from data/raw/attack1/ in the working tree.
Writes PDFs (for LaTeX) and PNGs to results/figures/:
  a1_jaccard_by_type   Jaccard of each kept-or-dropped paraphrase, per type, v1 vs v2
  a1_yield_threshold   % of lexical+both paraphrases kept as the Jaccard cutoff changes
  a1_overlap_floor     per claim: lowest overlap possible while keeping its entity words vs the best v2 result

    python scripts/plot_attack1_pilot.py
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.overlap import jaccard, tokenize  # noqa: E402

V1_COMMIT = "315c9fd"
OUT = ROOT / "results" / "figures"
TYPES = ("lexical", "syntactic", "both")
FILTERED = ("lexical", "both")
COLORS = {"v1": "#2a78d6", "v2": "#eb6834", "v2 sample 0": "#9a9893"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 200,
})


def git_json(path):
    out = subprocess.run(["git", "show", f"{V1_COMMIT}:{path}"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout
    return json.loads(out)


def load():
    """{version: {qid: {"claim", "samples": [ {type: text} ]}}} for v1 and v2."""
    v2 = {}
    for f in sorted((ROOT / "data" / "raw" / "attack1").glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("prompt_version") == "v2":
            v2[r["qid"]] = {"claim": r["claim"], "samples": r["samples"]}
    v1 = {}
    for qid in v2:
        r = git_json(f"data/raw/attack1/{qid}.json")
        v1[qid] = {"claim": r["claim"], "samples": [r["parsed"]] if r["parsed"] else []}
    return v1, v2


def picked_j(recs, t, best=True):
    """Jaccard per claim for type t: lowest over samples (best-of-N) or sample 0."""
    out = []
    for r in recs.values():
        if not r["samples"]:
            continue
        js = [jaccard(r["claim"], s[t]) for s in r["samples"]]
        out.append(min(js) if best and t in FILTERED else js[0])
    return np.array(out)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote results/figures/{name}.pdf/.png")


def fig_jaccard_by_type(v1, v2):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    rng = np.random.default_rng(0)
    for i, t in enumerate(TYPES):
        for k, (name, recs) in enumerate((("v1", v1), ("v2", v2))):
            j = picked_j(recs, t)
            x = i + (k - 0.5) * 0.36
            ax.scatter(x + rng.uniform(-0.07, 0.07, len(j)), j, s=14, color=COLORS[name],
                       alpha=0.75, linewidths=0, label=name if i == 0 else None, zorder=3)
            ax.hlines(np.median(j), x - 0.14, x + 0.14, color=INK, linewidth=1.5, zorder=4)
    for y, ls in ((0.4, "--"), (0.5, ":")):
        ax.axhline(y, color=MUTED, linestyle=ls, linewidth=1, label=f"J = {y}")
    ax.set_xticks(range(3), ["Lexical", "Syntactic", "Both"])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Jaccard overlap with claim")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, handletextpad=0.3, columnspacing=1.0)
    save(fig, "a1_jaccard_by_type")


def fig_yield_threshold(v1, v2):
    th = np.linspace(0.2, 0.8, 121)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    series = (("v1", np.concatenate([picked_j(v1, t) for t in FILTERED])),
              ("v2 sample 0", np.concatenate([picked_j(v2, t, best=False) for t in FILTERED])),
              ("v2", np.concatenate([picked_j(v2, t) for t in FILTERED])))
    for name, j in series:
        ax.plot(th, [100 * np.mean(j < x) for x in th], color=COLORS[name], linewidth=2,
                label="v2 best-of-3" if name == "v2" else name)
    for y, ls in ((0.4, "--"), (0.5, ":")):
        ax.axvline(y, color=MUTED, linestyle=ls, linewidth=1)
    ax.set_xlabel("Jaccard cutoff (keep if J < cutoff)")
    ax.set_ylabel("Lexical + both kept (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(th[0], th[-1])
    ax.legend(loc="upper left")
    save(fig, "a1_yield_threshold")


def fig_overlap_floor(v2):
    """Floor: words kept in every lexical/both sample (mostly entity names and numbers) stay; if every
    other word were replaced with a new one, J = k / (2n - k) for n claim words, k kept."""
    fl, best = [], []
    for r in v2.values():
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
    for y, ls in ((0.4, "--"), (0.5, ":")):
        ax.axhline(y, color=MUTED, linestyle=ls, linewidth=1)
        ax.axvline(y, color=MUTED, linestyle=ls, linewidth=1)
    ax.scatter(fl, best, s=22, color=COLORS["v2"], edgecolors="white", linewidths=0.8, zorder=3)
    ax.set_xlim(0.1, 0.85)
    ax.set_ylim(0.1, 0.85)
    ax.set_aspect("equal")
    ax.set_xlabel("Lowest J keeping entity words")
    ax.set_ylabel("Best v2 J (lexical or both)")
    save(fig, "a1_overlap_floor")


def main():
    v1, v2 = load()
    if not v2:
        sys.exit("no v2 outputs in data/raw/attack1/")
    print(f"{len(v2)} claims")
    fig_jaccard_by_type(v1, v2)
    fig_yield_threshold(v1, v2)
    fig_overlap_floor(v2)


if __name__ == "__main__":
    main()
