"""Figures for the report, made from results/attack_scores.csv:

  results/fig_attack1_vs_attack2.png      per system: Attack 1 nDCG@10 drop vs Attack 2 topic-swap top-10 overlap
  results/fig_attack2_overlap_by_type.png per system and edit type: top-10 overlap with the clean ranking
  results/fig_reranker_effect.png         Fix 1: hybrid search with vs. without the cross-encoder reranker

Uses the full Attack 1 file when its results exist, otherwise the 20-claim pilot (labeled as such).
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


# Colour by kind of system, so the scatter stays readable with many points.
FAMILY = {"bm25": "keyword", "splade++": "learned sparse", "colbertv2": "late interaction",
          "hybrid": "fusion", "rrf": "fusion", "hybrid_reranked": "reranked"}
COLORS = {"keyword": "#d62728", "dense": "#1f77b4", "learned sparse": "#2ca02c",
          "late interaction": "#9467bd", "fusion": "#ff7f0e", "reranked": "#8c564b"}
# Label positions (x, y in data units) for points in the crowded middle of the scatter; a thin line
# joins each label to its point. Systems not listed get a label right next to the point.
LABEL_AT = {"contriever": (0.020, 0.868), "splade++": (0.024, 0.846), "bge-small": (0.024, 0.824),
            "bge-base": (0.020, 0.792), "e5-base-v2": (-0.012, 0.862), "bge-large": (-0.012, 0.788),
            "hybrid": (-0.004, 0.882)}


def family(system):
    return FAMILY.get(system, "dense")


def main():
    rows = list(csv.DictReader(open(RESULTS / "attack_scores.csv")))
    idx = {(r["condition"], r["system"], r["group"]): r for r in rows}
    systems = list(dict.fromkeys(r["system"] for r in rows))
    conds = {r["condition"] for r in rows}

    # ---- Figure 1: paraphrase drop vs blindness to topic swaps ----
    a1 = "attack1" if "attack1" in conds else ("attack1_pilot" if "attack1_pilot" in conds else None)
    if a1 and "attack2" in conds:
        fig, ax = plt.subplots(figsize=(8, 5.2))
        seen = set()
        for s in systems:
            r1, r2 = idx.get((a1, s, "all")), idx.get(("attack2", s, "topic_swap"))
            if not r1 or not r2 or num(r1["ndcg@10_drop"]) is None:
                continue
            x, y = num(r1["ndcg@10_drop"]), num(r2["top10_overlap"])
            xerr = [[x - num(r1["drop_ci_low"])], [num(r1["drop_ci_high"]) - x]]
            yerr = [[y - num(r2["overlap_ci_low"])], [num(r2["overlap_ci_high"]) - y]]
            fam = family(s)
            ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=COLORS[fam], elinewidth=0.8,
                        capsize=2, alpha=0.35)
            ax.plot(x, y, "o", ms=8, color=COLORS[fam], label=None if fam in seen else fam, zorder=3)
            seen.add(fam)
            if s in LABEL_AT:
                ax.annotate(s, (x, y), xytext=LABEL_AT[s], fontsize=9, va="center",
                            arrowprops={"arrowstyle": "-", "color": "grey", "lw": 0.6})
            else:
                ax.annotate(s, (x, y), textcoords="offset points", xytext=(7, 5), fontsize=9)
        ax.legend(fontsize=8, loc="lower right", title="System type", title_fontsize=8)
        n_claims = idx.get((a1, systems[0], "all"), {}).get("n_claims", "?")
        label = "Attack 1" + (f" pilot ({n_claims} claims)" if a1 == "attack1_pilot" else "")
        ax.set_xlabel(f"{label}: nDCG@10 drop from clean (lower = more robust to paraphrase)")
        ax.set_ylabel("Attack 2 topic swaps: top-10 overlap with clean\n(higher = results ignore the meaning change)")
        ax.axvline(0, color="grey", lw=0.8, ls="--")
        ax.set_title("Robustness to paraphrase vs. sensitivity to meaning change")
        fig.tight_layout()
        fig.savefig(RESULTS / "fig_attack1_vs_attack2.png", dpi=200)
        print("saved results/fig_attack1_vs_attack2.png")
    else:
        print("skip figure 1: needs Attack 1 and Attack 2 results")

    # ---- Figure 2: Attack 2 overlap by edit type ----
    if "attack2" in conds:
        types = [g for g in dict.fromkeys(r["group"] for r in rows if r["condition"] == "attack2") if g != "all"]
        fig, ax = plt.subplots(figsize=(11, 4.4))
        width = 0.8 / len(types)
        for i, t in enumerate(types):
            xs, ys, lo, hi = [], [], [], []
            for j, s in enumerate(systems):
                r = idx.get(("attack2", s, t))
                if not r:
                    continue
                y = num(r["top10_overlap"])
                xs.append(j + (i - (len(types) - 1) / 2) * width)
                ys.append(y)
                lo.append(y - num(r["overlap_ci_low"]))
                hi.append(num(r["overlap_ci_high"]) - y)
            ax.bar(xs, ys, width, yerr=[lo, hi], capsize=2, label=t.replace("_", " "))
        ax.set_xticks(range(len(systems)))
        ax.set_xticklabels(systems, rotation=20)
        ax.set_ylim(0.5, 1.0)
        ax.set_ylabel("Top-10 overlap with clean ranking")
        ax.set_title("Attack 2: how much each edit type changes the top 10")
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(RESULTS / "fig_attack2_overlap_by_type.png", dpi=200)
        print("saved results/fig_attack2_overlap_by_type.png")

    # ---- Figure 3: Fix 1, hybrid search before vs after cross-encoder reranking ----
    if ("attack1", "hybrid_reranked", "all") in idx:
        ci = {r["system"]: r for r in csv.DictReader(open(RESULTS / "baseline_ci.csv"))}
        panels = [
            ("Clean nDCG@10\n(higher is better)",
             lambda s: (num(ci[s]["ndcg@10"]), num(ci[s]["ci_low"]), num(ci[s]["ci_high"]))),
            ("Attack 1: nDCG@10 drop\n(lower is better)",
             lambda s: tuple(num(idx[("attack1", s, "all")][k]) for k in ("ndcg@10_drop", "drop_ci_low", "drop_ci_high"))),
            ("Attack 2 topic swaps: top-10 overlap\n(lower = reacts more to meaning change)",
             lambda s: tuple(num(idx[("attack2", s, "topic_swap")][k]) for k in ("top10_overlap", "overlap_ci_low", "overlap_ci_high"))),
        ]
        names = [("hybrid", "Hybrid"), ("hybrid_reranked", "Hybrid + reranker")]
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
        for ax, (title, get) in zip(axes, panels):
            vals = [get(s) for s, _ in names]
            ax.bar(range(2), [v[0] for v in vals], 0.6, color=[COLORS["fusion"], COLORS["reranked"]],
                   yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], capsize=4)
            for i, v in enumerate(vals):
                ax.text(i, v[2], f"{v[0]:.3f}", ha="center", va="bottom", fontsize=9)
            ax.set_xticks(range(2))
            ax.set_xticklabels([n for _, n in names], fontsize=9)
            ax.set_title(title, fontsize=9)
        axes[0].set_ylim(0.6, 0.82)
        axes[2].set_ylim(0.6, 0.9)
        fig.suptitle("Fix 1: reranking the hybrid top 100 with BGE-reranker-base", fontsize=11)
        fig.tight_layout()
        fig.savefig(RESULTS / "fig_reranker_effect.png", dpi=200)
        print("saved results/fig_reranker_effect.png")


if __name__ == "__main__":
    main()
