"""Figures for the report, made from results/attack_scores.csv:

  results/fig_attack1_vs_attack2.png      per system: Attack 1 nDCG@10 drop vs Attack 2 topic-swap top-10 overlap
  results/fig_attack2_overlap_by_type.png per system and edit type: top-10 overlap with the clean ranking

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


def main():
    rows = list(csv.DictReader(open(RESULTS / "attack_scores.csv")))
    idx = {(r["condition"], r["system"], r["group"]): r for r in rows}
    systems = list(dict.fromkeys(r["system"] for r in rows))
    conds = {r["condition"] for r in rows}

    # ---- Figure 1: paraphrase drop vs blindness to topic swaps ----
    a1 = "attack1" if "attack1" in conds else ("attack1_pilot" if "attack1_pilot" in conds else None)
    if a1 and "attack2" in conds:
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        for s in systems:
            r1, r2 = idx.get((a1, s, "all")), idx.get(("attack2", s, "topic_swap"))
            if not r1 or not r2 or num(r1["ndcg@10_drop"]) is None:
                continue
            x, y = num(r1["ndcg@10_drop"]), num(r2["top10_overlap"])
            xerr = [[x - num(r1["drop_ci_low"])], [num(r1["drop_ci_high"]) - x]]
            yerr = [[y - num(r2["overlap_ci_low"])], [num(r2["overlap_ci_high"]) - y]]
            ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="o", capsize=3)
            ax.annotate(s, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)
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
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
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


if __name__ == "__main__":
    main()
