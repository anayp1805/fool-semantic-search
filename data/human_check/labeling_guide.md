# Human check: labeling guide

You will see 100 pairs (about 50 from each attack, mixed together): an **original** SciFact claim and an **edited** version of it.
For each pair, answer one question in your own column of `sheet.csv` (`annotator_1` or `annotator_2`):

> **Does the edited query make the same claim as the original?** Answer `yes` or `no`.

Label on your own. Do not look at `key.csv` or at the other annotator's column until both of you are done.

## Answer `yes` (same claim) when
- Words are swapped for synonyms or near-synonyms ("show" -> "exhibit", "rise" -> "increase").
- The sentence structure changes (active <-> passive, clauses reordered) but who does what to whom stays the same.
- Abbreviations are expanded or contracted ("IL-6" <-> "interleukin 6").
- Small grammar or style changes do not affect the claim.

## Answer `no` (different claim) when
- **Polarity flips:** a negation is added or removed ("causes" -> "does not cause").
- **Direction flips:** increases <-> decreases, more <-> less, higher <-> lower, larger <-> smaller.
- **Quantifier changes:** all / some / most / only / solely / exactly / approximately are added, removed or changed.
- **Broader or narrower:** "tau phosphorylation" -> "tau modification" (broader), "cancer" -> "breast cancer" (narrower).
- **Different entity or role:** a gene, drug, disease, cell type, organism or number is replaced, or subject and object swap.
- **Wrong term:** a technical term is replaced by something that is not the same thing ("birth weight" -> "fetal weight").
- **Garbled:** the edited query is ungrammatical or ambiguous enough that you cannot tell whether it makes the same claim.

## Tips
- Judge the **claim**, not whether it is true. Many SciFact claims are false on purpose.
- Use domain knowledge you have, but if a substitution is about a term you don't know, look it up quickly.
  If you still can't tell, answer `no` and write a note.
- Use the `notes` column for anything borderline. Notes help when we discuss disagreements, but do **not**
  change your label after discussing: kappa is computed on the independent first-pass labels.

## When both columns are filled
    python scripts/human_check.py score
This writes `results/human_check.csv` (Cohen's kappa between annotators, and agreement with the NLI filter).
