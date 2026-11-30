import argparse
import csv
import json

from src.common import DATA, RESULTS, set_seed
from src.systems import get_system


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="Run only the first N pairs")
    parser.add_argument(
    "--system",
    default="splade++",
    choices=["splade++", "colbertv2"],
    )
    args = parser.parse_args()

    set_seed()
    path = DATA / "nevir" / "test.jsonl"
    with path.open(encoding="utf-8") as file:
        examples = [json.loads(line) for line in file if line.strip()]

    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        examples = examples[:args.limit]

    if not examples:
        raise ValueError(f"No examples found in {path}")

    corpus = {}
    for i, example in enumerate(examples):
        corpus[f"{i}_doc1"] = {"title": "", "text": example["doc1"]}
        corpus[f"{i}_doc2"] = {"title": "", "text": example["doc2"]}

    print(f"NevIR: {len(examples)} pairs, {len(corpus)} documents", flush=True)
    system = get_system(args.system, corpus)
    correct = 0

    # Score a batch of pairs at a time and reuse the same encoded corpus.
    for start in range(0, len(examples), 16):
        end = min(start + 16, len(examples))
        queries = {}
        for i in range(start, end):
            queries[f"{i}_q1"] = examples[i]["q1"]
            queries[f"{i}_q2"] = examples[i]["q2"]

        # Keep all scores so both paired documents are available for comparison.
        run = system.search(queries, k=len(corpus))
        for i in range(start, end):
            q1_scores = dict(run[f"{i}_q1"])
            q2_scores = dict(run[f"{i}_q2"])
            doc1, doc2 = f"{i}_doc1", f"{i}_doc2"
            if q1_scores[doc1] > q1_scores[doc2] and q2_scores[doc2] > q2_scores[doc1]:
                correct += 1

    accuracy = correct / len(examples)
    print(f"{args.system} paired accuracy: {accuracy:.2%} ({correct}/{len(examples)})")

    if args.limit is None:
        RESULTS.mkdir(exist_ok=True)
        output = RESULTS / f"nevir_{args.system}.csv"
        with output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["system", "pairs", "correct_pairs", "paired_accuracy"])
            writer.writerow([args.system, len(examples), correct, accuracy])
        print(f"Saved {output}")


if __name__ == "__main__":
    main()