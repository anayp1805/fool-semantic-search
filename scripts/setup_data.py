"""Downloads SciFact (BEIR copy) and NevIR into data/ and prints the counts to check."""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import DATA, load_scifact  # noqa: E402

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"


def get_scifact():
    DATA.mkdir(parents=True, exist_ok=True)
    if not (DATA / "scifact" / "corpus.jsonl").exists():
        zpath = DATA / "scifact.zip"
        subprocess.run(["curl", "-L", "--fail", "-o", str(zpath), URL], check=True)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(DATA)
    corpus, queries, qrels = load_scifact()
    print(f"SciFact: {len(corpus)} abstracts (proposal says ~5.2K), "
          f"{len(qrels['test'])} test claims (expect 300), {len(qrels['train'])} train claims")


def get_nevir():
    from datasets import load_dataset
    ds = load_dataset("orionweller/NevIR")
    out = DATA / "nevir"
    out.mkdir(parents=True, exist_ok=True)
    for split in ds:
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for row in ds[split]:
                f.write(json.dumps(row) + "\n")
        print(f"NevIR {split}: {len(ds[split])} pairs")


if __name__ == "__main__":
    get_scifact()
    try:
        get_nevir()
    except Exception as e:  # do not block the SciFact baselines
        print("NevIR download failed (fix later):", e)
