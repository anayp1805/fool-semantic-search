"""Figure: does query rewriting fix the attacks? Made from results/attack_scores.csv.

  results/fig_rewrite_effect.png
    left:  Attack 1 nDCG@10 drop, without rewriting vs. with rewriting (paraphrase and original both rewritten)
    right: Attack 2 topic-swap top-10 overlap, without vs. with rewriting
Error bars are 95% bootstrap confidence intervals over claims.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import RESULTS  # noqa: E402


def num(x):
    return float(x) if x not in ("", None) else None


def bars(ax, systems, series, title, ylabel):
    width = 0.38
    for k, (label, vals) in enumerate(series):
        xs = [i + (k - 0.5) * width for i in range(len(systems))]
        ys = [v[0] if v else 0 for v in vals]
        lo = [v[0] - v[1] if v else 0 for v in vals]
        hi = [v[2] - v[0] if v else 0 for v in vals]
        ax.bar(xs, ys, width, yerr=[lo, hi], capsize=2, label=label)
    ax.set_xticks(range(len(systems)))
    ax.set_xticklabels(systems, rotation=25, fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.legend(fontsize=8)


def main():
    rows = list(csv.DictReader(open(RESULTS / "attack_scores.csv")))
    idx = {(r["condition"], r["system"], r["group"]): r for r in rows}
    systems = list(dict.fromkeys(r["system"] for r in rows))

    def get(cond, s, group, col, lo, hi):
        r = idx.get((cond, s, group))
        if not r or num(r.get(col)) is None:
            return None
        return num(r[col]), num(r[lo]), num(r[hi])

    if not any(r["condition"] == "rewrite_attack1" for r in rows):
        print("skip: no rewrite_attack1 results")
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.4))
    bars(a, systems, [
        ("No rewriting", [get("attack1", s, "all", "ndcg@10_drop", "drop_ci_low", "drop_ci_high") for s in systems]),
        ("With rewriting", [get("rewrite_attack1", s, "all", "ndcg@10_drop_same_pipeline", "drop_sp_ci_low", "drop_sp_ci_high") for s in systems]),
    ], "Attack 1: nDCG@10 drop (lower is better)", "nDCG@10 drop")
    a.axhline(0, color="grey", lw=0.8)
    bars(b, systems, [
        ("No rewriting", [get("attack2", s, "topic_swap", "top10_overlap", "overlap_ci_low", "overlap_ci_high") for s in systems]),
        ("With rewriting", [get("rewrite_attack2", s, "topic_swap", "top10_overlap_same_pipeline", "overlap_sp_ci_low", "overlap_sp_ci_high") for s in systems]),
    ], "Attack 2 topic swaps: top-10 overlap (lower = reacts more)", "Top-10 overlap")
    b.set_ylim(0.5, 1.0)
    fig.suptitle("Query rewriting with GPT-4o-mini", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_rewrite_effect.png", dpi=200)
    print("saved results/fig_rewrite_effect.png")


if __name__ == "__main__":
    main()
